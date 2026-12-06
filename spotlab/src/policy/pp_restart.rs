//! External repair controller for the vLLM restart baseline.

use spotlab_core::{
    Cutover, ExecutionKey, InstanceId, LaunchPurpose, LaunchRequest, PlanScope, PpFailure,
    PpPlan, PpReplicaView, ReplicaPlan, ReplicaTarget, RequestId, Role,
    SlotOccupancy, SlotTarget, Time,
};
use spotlab_core::legacy::{Ctx, RecoveryPolicy};

use super::{Drain, ReplaceAt};

pub struct VllmRestart {
    replace_at: ReplaceAt,
    legacy: Drain,
}

impl VllmRestart {
    pub fn new(replace_at: ReplaceAt) -> Self {
        Self {
            replace_at,
            legacy: Drain::new(replace_at),
        }
    }

    pub(super) fn plan(ctx: &mut dyn Ctx, view: PpReplicaView, preboot: bool) {
        let execution = ExecutionKey {
            replica: view.view.id,
            generation: view.view.generation,
        };
        let slots = view
            .slots
            .into_iter()
            .map(|slot| match slot {
                SlotOccupancy::PendingLaunch(id) => SlotTarget::KeepReservation(id),
                SlotOccupancy::Attached(member)
                    if ctx
                        .instance(member.instance)
                        .is_some_and(|i| i.notice_deadline.is_none()) =>
                {
                    SlotTarget::Use(member.instance)
                }
                SlotOccupancy::Vacant if preboot => SlotTarget::Vacant,
                _ => SlotTarget::Launch(LaunchRequest {
                    role: view.role,
                    instance_type: view.instance_type.clone(),
                    market: view.market,
                    standby: false,
                    weights_resident: false,
                    purpose: LaunchPurpose::Replacement,
                }),
            })
            .collect();
        let _ = ctx.reconfigure_pp(PpPlan {
            role: view.role,
            scope: PlanScope::Single,
            cutover: Cutover::WhenStopped,
            replicas: vec![ReplicaPlan {
                target: ReplicaTarget::Existing(execution),
                layout: view.layout,
                slots,
            }],
        });
    }

    fn repair(ctx: &mut dyn Ctx, execution: ExecutionKey) {
        if let Some(view) = ctx.pp_replica(execution.replica) {
            if view.view.generation == execution.generation {
                Self::plan(ctx, view, false);
            }
        }
    }
}

impl RecoveryPolicy for VllmRestart {
    fn name(&self) -> &'static str {
        "vllm_restart"
    }

    fn supports_pp(&self, _: Role) -> bool {
        true
    }

    fn on_notice(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, deadline: Time) {
        let Some(v) = ctx.instance(inst) else { return };
        let role = v.slot.key_ns.role();
        if ctx.pp_role_epoch(role).is_none() {
            self.legacy.on_notice(ctx, inst, deadline);
        } else if self.replace_at == ReplaceAt::Notice {
            for view in ctx.pp_role_replicas(role) {
                if view.view.state == spotlab_core::ReplicaState::Serving
                    && view
                        .slots
                        .iter()
                        .any(|s| matches!(s, SlotOccupancy::Attached(m) if m.instance == inst))
                {
                    Self::plan(ctx, view, true);
                }
            }
        }
    }

    fn on_kill(
        &mut self,
        ctx: &mut dyn Ctx,
        inst: InstanceId,
        failures: &[RequestId],
        lead_zero: bool,
    ) {
        if ctx
            .instance(inst)
            .is_some_and(|v| ctx.pp_role_epoch(v.slot.key_ns.role()).is_none())
        {
            self.legacy.on_kill(ctx, inst, failures, lead_zero);
        }
    }

    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        self.legacy.on_timer(ctx, tag);
    }

    fn on_ready(&mut self, _ctx: &mut dyn Ctx, _inst: InstanceId) {}

    fn on_pp_failure(&mut self, ctx: &mut dyn Ctx, failure: &PpFailure) {
        if let Some(key) = failure.expected_repair {
            Self::repair(ctx, key);
        }
    }

    fn on_replica_drained(&mut self, ctx: &mut dyn Ctx, execution: ExecutionKey) {
        Self::repair(ctx, execution);
    }
}
