import random
from fractions import Fraction

from app import retrieval


def check_fusion(fuse):
    rng = random.Random(215)
    for _ in range(120):
        legs = [rng.sample(range(20), rng.randrange(21)) for _ in range(2)]
        ids = list(dict.fromkeys(legs[0] + legs[1]))
        expected = {i: sum(Fraction(weight, 5 * (61 + leg.index(i)))
                           for weight, leg in zip((3, 2), legs) if i in leg) for i in ids}
        rows = [[dict(chunk_id=str(i), content=str(i)) for i in leg] for leg in legs]
        hits = fuse(*rows, top_k=5)
        assert len(set(h.chunk_id for h in hits)) == min(5, len(ids))
        assert [expected[int(h.chunk_id)] for h in hits] == sorted(expected.values(), reverse=True)[:5]
        for h in hits:
            assert abs(h.score - expected[int(h.chunk_id)]) <= 0.000000501


def test_weighted_fusion_matches_exact_fraction_scores():
    check_fusion(retrieval.compute_rrf_fusion)
