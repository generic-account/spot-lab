import pytest

from tools.common.keyhash import key_hash, keyed_uniform

# docs/schemas.md §0.5 test vectors.
VECTORS = [
    (0, [], 0x48218226FF3CD4BF, 0.28176129772258496),
    (1, [0], 0xC4D96576A90D8F88, 0.7689422049234534),
    (1, ["a"], 0xE62B39FAB7DB2838, 0.8990970837693167),
    (42, ["victim", "p5.48xlarge|use1-az1|spot", "active:aggregated", 3, 17],
     0x2C365B87ED28D73B, 0.1727044302798817),
    (7, ["ns", "agentx", 2, "sess-9"], 0xD0AA8D6AB7BBF194, 0.8151024232426918),
]


@pytest.mark.parametrize("seed,parts,h,u", VECTORS)
def test_vectors(seed, parts, h, u):
    assert key_hash(seed, parts) == h
    assert keyed_uniform(seed, parts) == u


def test_u_and_s_differ():
    assert key_hash(0, [0]) != key_hash(0, ["0"])
