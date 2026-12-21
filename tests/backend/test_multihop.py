"""Title resolution, evidence pairing and bounded expansion."""
import random

from app.multihop import expansion, interleave, paired_order, title_graph


def test_reference_ambiguity_and_direction():
    links, mentions = title_graph(
        ["Iron Finch", "BLUE ORBIT", "duplicate", "Duplicate", "IO", "Saffron"],
        ["see blue-orbit and io", "", "", "", "", "duplicate and Blue orbital"],
    )
    assert mentions("IRON-FINCH, duplicate, io") == {0}
    assert links == [{1}, {0}, set(), set(), set(), set()]


def test_joint_generated_against_slot_rule():
    rng = random.Random(824)
    for n in range(1, 25):
        for pos in range(n):
            order = rng.sample(range(n), n)
            links = [set() for _ in order]
            if pos:
                links[order[0]].add(order[pos])
                links[order[pos]].add(order[0])
            expected = order.copy()
            if 6 <= pos + 1 <= 12:
                expected.insert(4, expected.pop(pos))
            assert paired_order(order.copy(), links) == expected
            if n >= 5:
                links[order[1]].add(order[4])
                assert paired_order(order, links) == order


def test_adaptive_budget():
    order = list(range(20))
    links = [set() for _ in range(24)]
    links[1] = {20, 21}
    candidates, pivot = expansion(order, set(), links)
    assert pivot == 20
    assert candidates[:4] == [0, 20, 1, 21]
    assert len(set(candidates)) == 20
    links[0].add(4)
    assert expansion(order, set(), links)[1] is None
    links[0].clear()
    links[1].clear()
    assert expansion(order, set(), links) == (order, None)
    links[22] = {23}
    seeded, pivot = expansion(order, {22}, links)
    assert seeded[:4] == [0, 22, 1, 23] and pivot == 23
    assert interleave([1, 2, 3], [1, 6, 7], 3) == [1, 2, 6]

def test_second_ranked_passage_can_supply_the_only_bridge():
    order = list(range(13))
    links = {0: set(), 1: {11, 12}}
    assert paired_order(order, links) == [0, 1, 2, 3, 11, 4, 5, 6, 7, 8, 9, 10, 12]
    assert order == list(range(13))


def test_existing_bridge_in_fifth_slot_prevents_an_extra_lookup():
    order = list(range(20))
    links = {0: {4, 20}, 1: set()}
    assert expansion(order, set(), links)[1] is None
    links[0].remove(4)
    assert expansion(order, set(), links)[1] == 20
