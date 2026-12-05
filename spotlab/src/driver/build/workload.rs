//! Request- and session-form workload sources.

use super::*;

fn check_context(max_context: u64, model: &ModelSpec) -> Result<(), String> {
    if max_context != u64::from(model.max_seq_len) {
        return Err(format!(
            "workload max_context {max_context} != model max context {} (schemas §1.1)",
            model.max_seq_len
        ));
    }
    Ok(())
}

pub(crate) fn open_request_file(path: &Path, model: &ModelSpec) -> Result<RequestFile, String> {
    let file = RequestFile::open(path).map_err(|e| e.to_string())?;
    check_context(file.meta().max_context, model)?;
    Ok(file)
}

/// Open-loop request-form source (`replay` / `splice`).
pub(super) fn request_workload(
    cfg: &RunConfig,
    base: &Path,
    model: &ModelSpec,
    seed: u64,
    window: Window,
) -> Result<(Workload, Value), String> {
    let file = open_request_file(&resolve(base, &cfg.workload.file), model)?;
    let c = &cfg.workload.composition;
    let comp = match c.op.as_str() {
        "replay" => RequestComposition::Replay,
        "splice" => RequestComposition::Splice {
            copies: c.copies.ok_or("splice needs copies")?,
            random_offset: c.random_offset.unwrap_or(true),
            ns_mode: c
                .ns_mode
                .as_deref()
                .unwrap_or("per_copy")
                .parse::<NsMode>()
                .map_err(|e| e.to_string())?,
        },
        op => return Err(format!("composition op {op:?} not supported for the request form")),
    };
    let source = RequestSource::new(&file, &comp, seed, window).map_err(|e| e.to_string())?;
    let info = json!({ "file": cfg.workload.file, "form": "request",
        "source": file.meta().source, "composition": c.op, "offsets_s": source.offsets() });
    Ok((Workload::Open(Box::new(source)), info))
}

/// IL patch 8: the workload-level output-length survival a migration policy reads (§4): the
/// empirical distribution of output lengths of one draw of the request-form source at
/// `[policy] survival_seed_base` (default `seed_base`; the planner points it at the selection
/// split's seeds), never the run's own requests' hidden lengths. Empty for the session form
/// (the policy then takes requests to continue).
pub(super) fn output_survival(
    cfg: &RunConfig,
    base: &Path,
    model: &ModelSpec,
    window: Window,
) -> Result<crate::policy::OutputSurvival, String> {
    if cfg.workload.form == "session" {
        return Ok(Default::default());
    }
    let seed_base = cfg.policy.survival_seed_base.unwrap_or(cfg.seed_base);
    let seed = key_hash(seed_base, &[KeyPart::S("survival_fit"), KeyPart::U(0)]);
    let Workload::Open(mut src) = request_workload(cfg, base, model, seed, window)?.0 else {
        unreachable!("request form")
    };
    let mut lengths = Vec::new();
    while let Some(r) = src.next() {
        lengths.push(r.output_tokens);
    }
    Ok(crate::policy::OutputSurvival::from_lengths(lengths))
}

/// Closed-loop session-form source (`sessions` with a numeric rate or with
/// `[workload] fixed_concurrency`, or test-only `replay`).
pub(super) fn session_workload(
    cfg: &RunConfig,
    base: &Path,
    model: &ModelSpec,
    seed: u64,
    window: Window,
) -> Result<(Workload, Value), String> {
    let file = Arc::new(
        SessionFile::open(&resolve(base, &cfg.workload.file)).map_err(|e| e.to_string())?,
    );
    check_context(file.meta().max_context, model)?;
    let c = &cfg.workload.composition;
    let (comp, rate) = match c.op.as_str() {
        "replay" if cfg.workload.fixed_concurrency.is_some() => {
            return Err("workload.fixed_concurrency is mutually exclusive with replay starts".into())
        }
        "replay" => (SessionComposition::Replay, None),
        "sessions" if cfg.workload.fixed_concurrency.is_some() => {
            if c.rate.is_some() {
                return Err("workload.fixed_concurrency and composition.rate are mutually \
                            exclusive"
                    .into());
            }
            let n = cfg.workload.fixed_concurrency.unwrap_or_default();
            (
                SessionComposition::FixedConcurrency {
                    n,
                    horizon_s: c.horizon_s,
                },
                None,
            )
        }
        "sessions" => {
            let rate = match &c.rate {
                Some(toml::Value::Float(r)) => *r,
                Some(toml::Value::Integer(r)) => *r as f64,
                _ => {
                    return Err("sessions composition needs a numeric rate (the planner resolves \
                                \"calibrate\")"
                        .into())
                }
            };
            (
                SessionComposition::Sessions {
                    rate_per_s: rate,
                    horizon_s: c.horizon_s,
                },
                Some(rate),
            )
        }
        op => return Err(format!("composition op {op:?} not supported for the session form")),
    };
    let source = SessionFormSource::new(file.clone(), comp, seed, window).map_err(|e| e.to_string())?;
    let mut info = json!({ "file": cfg.workload.file, "form": "session",
        "source": file.meta().source, "composition": c.op, "rate_per_s": rate });
    // Only when set, so manifests without the key are unchanged.
    if let Some(n) = cfg.workload.fixed_concurrency {
        info["fixed_concurrency"] = json!(n);
    }
    Ok((Workload::Sessions(Box::new(source)), info))
}
