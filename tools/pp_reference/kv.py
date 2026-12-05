"""Block-level KV manager for the PP reference (one logical KV space, pp.md §2.3, §3.2).

Modelled on vLLM 0.32 V1 `BlockPool` / `KVCacheManager` for plain attention:

* one free-block queue; allocation pops from the head, evicting the block's
  prefix hash if it had one; freed hashed blocks join the LRU tail (a request's
  blocks in reverse order so its tail is evicted first), freed unhashed blocks go
  to the head and are reused first (pp.md §3.3 A4);
* a block is reusable as a prefix hit once its hash is *published*, which the
  scheduler does at schedule time for full blocks up to
  min(computed + scheduled, num_tokens) (§3.3 A4, `kv_cache_manager.py:604-616`);
* a hit on a free cached block removes it from the free queue (touch);
* `num_free` counts every block with no reference, cached or not;
* duplicate copies (vLLM `BlockHashToBlockMap`): a full block computed by a
  request whose hash is already cached is cached too, as another copy with its
  own reference count and free-queue position. A lookup returns the first copy
  inserted; evicting a copy removes only that block id from its hash.

There are no pins (§3.3 A3): a preempted or cancelled request's blocks are freed
immediately even with work in flight.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass
class Block:
    bid: int
    ref: int = 0
    hash: object | None = None


@dataclass
class KVManager:
    num_blocks: int
    block_size: int
    prefix_caching: bool = True
    blocks: list[Block] = field(init=False)
    # Free queue: bid -> None, ordered head (next evicted) to tail.
    free: "OrderedDict[int, None]" = field(init=False)
    cached: dict = field(init=False)  # hash -> [bid, ...] in insertion order

    def __post_init__(self) -> None:
        if self.num_blocks <= 0 or self.block_size <= 0:
            raise ValueError("kv.num_blocks and kv.block_size must be positive")
        self.blocks = [Block(i) for i in range(self.num_blocks)]
        self.free = OrderedDict((i, None) for i in range(self.num_blocks))
        self.cached = {}

    # ---- sizing -------------------------------------------------------
    def blocks_for(self, tokens: int) -> int:
        return -(-tokens // self.block_size)

    @property
    def num_free(self) -> int:
        return len(self.free)

    # ---- prefix lookup --------------------------------------------------
    def lookup(self, hashes: list) -> list[int]:
        """Longest run of published blocks matching `hashes` from block 0."""
        if not self.prefix_caching:
            return []
        out = []
        for h in hashes:
            copies = self.cached.get(h)
            if not copies:
                break
            out.append(copies[0])
        return out

    def hits_in_free_queue(self, bids: list[int]) -> int:
        return sum(1 for b in bids if b in self.free)

    # ---- allocation -------------------------------------------------------
    def touch(self, bids: list[int]) -> None:
        """Take a reference on hit blocks (removing free ones from the queue)."""
        for b in bids:
            blk = self.blocks[b]
            if blk.ref == 0:
                del self.free[b]
            blk.ref += 1

    def allocate(self, n: int) -> list[int]:
        if n > len(self.free):
            raise RuntimeError(f"allocate({n}) with {len(self.free)} free")
        out = []
        for _ in range(n):
            bid, _ = self.free.popitem(last=False)
            blk = self.blocks[bid]
            if blk.hash is not None:  # evict a reclaimable cached block (this copy only)
                copies = self.cached[blk.hash]
                copies.remove(bid)
                if not copies:
                    del self.cached[blk.hash]
                blk.hash = None
            blk.ref = 1
            out.append(bid)
        return out

    def release(self, bids: list[int]) -> None:
        """Drop one reference per block, visiting the request's blocks in reverse
        (vLLM `free_blocks(reversed(...))`). Blocks reaching zero: hashed ones join
        the LRU tail (reclaimable cache), unhashed ones go to the head so they are
        reused first (pp.md §3.3 A4)."""
        unhashed = []
        for b in reversed(bids):
            blk = self.blocks[b]
            assert blk.ref > 0, f"double release of block {b}"
            blk.ref -= 1
            if blk.ref == 0:
                if blk.hash is None:
                    unhashed.append(b)
                else:
                    self.free[b] = None
        for b in reversed(unhashed):  # head order == reversed-request order
            self.free[b] = None
            self.free.move_to_end(b, last=False)

    def publish(self, bid: int, h) -> bool:
        """Publish `h` for a full committed block. A hash already cached in another block
        gains this block as a further copy (vLLM keeps every copy). Returns True when the
        hash is newly cached (its first copy)."""
        if not self.prefix_caching:
            return False
        blk = self.blocks[bid]
        if blk.hash is not None:
            return False
        blk.hash = h
        copies = self.cached.setdefault(h, [])
        copies.append(bid)
        return len(copies) == 1

    # ---- audit ---------------------------------------------------------------
    def check(self) -> None:
        for blk in self.blocks:
            assert blk.ref >= 0
            assert (blk.ref == 0) == (blk.bid in self.free), blk
        for h, copies in self.cached.items():
            assert copies and len(set(copies)) == len(copies), (h, copies)
            for b in copies:
                assert self.blocks[b].hash == h
        for blk in self.blocks:
            if blk.hash is not None:
                assert blk.bid in self.cached.get(blk.hash, ()), blk
