//! Timer tags for policies (docs/design/convergence.md §2f).
//!
//! A policy's `on_timer` gets back only the `u64` tag it armed. [`TagAlloc`] hands out unique
//! tags and keeps the payload each one stands for, so a policy never packs meaning into tag
//! bits and a stale timer (its payload taken or cancelled) is simply ignored.

use std::collections::BTreeMap;

use spotlab_core::{Ctx, Time};

/// Allocates timer tags and holds the payload of each pending one.
#[derive(Clone, Debug)]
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

    /// Tags from `base`. A policy with several allocators gives each a disjoint range.
    pub fn with_base(base: u64) -> Self {
        Self { next: base, pending: BTreeMap::new() }
    }

    /// A fresh tag standing for `payload`, without arming a timer.
    pub fn alloc(&mut self, payload: T) -> u64 {
        let tag = self.next;
        self.next += 1;
        self.pending.insert(tag, payload);
        tag
    }

    /// A fresh tag standing for `payload`, with a timer armed for it at `t`.
    pub fn arm(&mut self, ctx: &mut dyn Ctx, t: Time, payload: T) -> u64 {
        let tag = self.alloc(payload);
        ctx.set_timer(t, tag);
        tag
    }

    /// The payload of `tag`, once: `None` for a tag already taken, cancelled or not ours.
    pub fn take(&mut self, tag: u64) -> Option<T> {
        self.pending.remove(&tag)
    }

    /// Forget every pending tag whose payload matches; their timers then fire as no-ops.
    pub fn cancel_where(&mut self, mut pred: impl FnMut(&T) -> bool) {
        self.pending.retain(|_, payload| !pred(payload));
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_are_unique_and_taken_once() {
        let mut tags = TagAlloc::new();
        let a = tags.alloc("a");
        let b = tags.alloc("b");
        assert_ne!(a, b);
        assert_eq!(tags.take(a), Some("a"));
        assert_eq!(tags.take(a), None, "a tag is taken once");
        // A taken tag is never handed out again.
        let c = tags.alloc("c");
        assert!(c != a && c != b);
        assert_eq!(tags.take(999), None, "not ours");
        assert!(!tags.is_empty());
    }

    #[test]
    fn cancel_where_drops_matching_payloads_only() {
        let mut tags = TagAlloc::with_base(100);
        let odd = tags.alloc(1);
        let even = tags.alloc(2);
        assert_eq!((odd, even), (100, 101));
        tags.cancel_where(|p| p % 2 == 1);
        assert_eq!(tags.take(odd), None);
        assert_eq!(tags.take(even), Some(2));
        assert!(tags.is_empty());
    }
}
