"""Block-level KV manager for the PP reference (one logical KV space, pp.md §2.3, §3.2).

Modelled on vLLM 0.32 V1 `BlockPool` / `KVCacheManager` for plain attention:

* one free-block queue; freed blocks are appended (a request's blocks in reverse
  order so its tail is evicted first) and allocation pops from the head, evicting
  the block's prefix hash if it had one;
* a block is reusable as a prefix hit only once its hash is *published*, which the
  reference does only for committed positions (pp.md §3.2 "Publish reusable
  prefixes only for committed positions");
* a hit on a free cached block removes it from the free queue (touch);
* `num_free` counts every block with no reference, cached or not: reclaiming an
  unpinned cache block is just popping it.

Pins are tracked at request level by the scheduler (a request with an in-flight
entry cannot release blocks); see DECISIONS.md D9.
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
    cached: dict = field(init=False)  # hash -> bid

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
            bid = self.cached.get(h)
            if bid is None:
                break
            out.append(bid)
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
            if blk.hash is not None:  # evict a reclaimable cached block
                if self.cached.get(blk.hash) == bid:
                    del self.cached[blk.hash]
                blk.hash = None
            blk.ref = 1
            out.append(bid)
        return out

    def release(self, bids: list[int]) -> None:
        """Drop one reference per block; blocks reaching zero join the free tail
        in reverse request order (vLLM `free_blocks(reversed(...))`)."""
        for b in reversed(bids):
            blk = self.blocks[b]
            assert blk.ref > 0, f"double release of block {b}"
            blk.ref -= 1
            if blk.ref == 0:
                self.free[b] = None

    def publish(self, bid: int, h) -> bool:
        """Publish `h` for a full committed block. Returns True when newly cached."""
        if not self.prefix_caching:
            return False
        blk = self.blocks[bid]
        if blk.hash is not None:
            return False
        if h in self.cached:  # duplicate content in another block: keep the first
            return False
        blk.hash = h
        self.cached[h] = bid
        return True

    # ---- audit ---------------------------------------------------------------
    def check(self) -> None:
        for blk in self.blocks:
            assert blk.ref >= 0
            assert (blk.ref == 0) == (blk.bid in self.free), blk
        for h, b in self.cached.items():
            assert self.blocks[b].hash == h
