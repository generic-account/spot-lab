"""Keyed randomness, docs/schemas.md §0.5 (identical to the Rust implementation).

Parts are either unsigned integers (``U(n)``, pass a Python ``int``) or strings
(``"s"``, pass a Python ``str``).
"""
from __future__ import annotations

from typing import Iterable, Union

MASK = 0xFFFFFFFFFFFFFFFF
Part = Union[int, str]

_TAG_U = 0x55 << 56
_TAG_S = 0x53 << 56


def mix(z: int) -> int:
    z &= MASK
    z ^= z >> 30
    z = (z * 0xBF58476D1CE4E5B9) & MASK
    z ^= z >> 27
    z = (z * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & MASK
    return h


def _tag_val(p: Part) -> int:
    if isinstance(p, bool):
        raise TypeError("bool is not a key part")
    if isinstance(p, int):
        if not 0 <= p <= MASK:
            raise ValueError(f"U part out of u64 range: {p}")
        return _TAG_U ^ p
    if isinstance(p, str):
        return _TAG_S ^ fnv1a64(p.encode("utf-8"))
    raise TypeError(f"unsupported key part {p!r}")


def key_hash(seed: int, parts: Iterable[Part]) -> int:
    parts = list(parts)
    s = mix((seed & MASK) ^ 0x9E3779B97F4A7C15)
    for p in parts:
        s = mix(s ^ mix(_tag_val(p)))
    return mix(s ^ len(parts))


def keyed_uniform(seed: int, parts: Iterable[Part]) -> float:
    return (key_hash(seed, parts) >> 11) * 2.0**-53
