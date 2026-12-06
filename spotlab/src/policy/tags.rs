//! Timer tags shared by every policy: one allocator hands out unique tags and remembers what
//! each one is for. A fired timer whose tag was taken or cancelled is ignored (`take` returns
//! `None`), so a state transition fences its old timers by cancelling them.

use std::collections::BTreeMap;

use super::v3::api::{Ctx, Time};

pub struct TagAlloc<T> {
    next: u64,
    pending: BTreeMap<u64, T>,
}

impl<T> Default for TagAlloc<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> TagAlloc<T> {
    /// Tags from 1.
    pub fn new() -> Self {
        Self::with_base(1)
    }

    /// Tags from `base`: disjoint ranges for several allocators behind one policy.
    pub fn with_base(base: u64) -> Self {
        TagAlloc { next: base, pending: BTreeMap::new() }
    }

    /// Allocates a fresh tag for `payload` without arming a timer.
    pub fn alloc(&mut self, payload: T) -> u64 {
        let tag = self.next;
        self.next = self.next.checked_add(1).expect("timer tags exhausted");
        self.pending.insert(tag, payload);
        tag
    }

    /// `alloc` + `ctx.set_timer(t, tag)`.
    pub fn arm(&mut self, ctx: &mut dyn Ctx, t: Time, payload: T) -> u64 {
        let tag = self.alloc(payload);
        ctx.set_timer(t, tag);
        tag
    }

    pub fn take(&mut self, tag: u64) -> Option<T> {
        self.pending.remove(&tag)
    }

    pub fn cancel_where(&mut self, mut pred: impl FnMut(&T) -> bool) {
        self.pending.retain(|_, p| !pred(p));
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}
