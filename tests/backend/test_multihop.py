"""Title resolution, evidence pairing and bounded expansion."""
import random

from app.multihop import reserve_bridges, title_evidence, expansion, interleave, paired_order, title_graph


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


def test_only_bridge_for_best_result_survives_a_distractor_pair():
    order = list(range(15))
    links = {n: set() for n in order}
    links[0] = {14}
    links[1] = {3}
    assert paired_order(order, links, candidates=[0, 14, *order[1:14]])[:5] == [0, 1, 2, 3, 14]
    assert paired_order(order, links, candidates=order) == order
    links[0].clear()
    assert paired_order(order, links, candidates=order) == order


def test_short_title_needs_unique_identity_and_whole_words():
    for titles in (["Nova Station (east)", "Transit guide"], ["Transit guide", "Nova Station (east)"]):
        links, mentions = title_graph(titles, ["Nova Station runs a shuttle." if t == "Transit guide" else "" for t in titles])
        assert links == [{1}, {0}]
        assert not mentions("Nova Stationary")
    _, mentions = title_graph(["Nova Station (east)", "Nova Station (west)"], ["", ""])
    assert not mentions("Nova Station")
    assert mentions("Nova Station (west)") == {1}


def test_expansion_keeps_a_unique_bridge_from_a_lower_ranked_parent():
    links = [set() for _ in range(22)]
    links[3] = {21}
    links[21] = {3}
    order = list(range(16))
    pool = reserve_bridges(order, links, 20)
    assert pool == order + [21]
    assert reserve_bridges(order, links, len(order)) == order


def test_late_bridge_cannot_displace_a_named_seed():
    links = [set() for _ in range(11)]
    links[2] = {7}
    seed = {8, 9, 10}
    pool, _ = expansion(list(range(6)), seed, links)
    assert seed.issubset(pool)


def test_explicit_qualifier_cannot_link_another_edition():
    links, mentions = title_graph(["Guide", "Nova Station (east)"], ["Nova Station (west)", ""])
    assert not any(links)
    assert not mentions("Nova Station (west)")
    assert mentions("Nova Station (east)") == {1}

    _, club = title_graph(["Nova Station F.C."], [""])
    assert not club("Nova Station A.C.")
    assert club("Nova Station F.C.") == {0}
    assert club("Nova Station") == {0}

def test_weak_links_never_remove_the_last_exact_match():
    links = [set() for _ in range(10)]
    links[2] = {9}
    order = list(range(8))
    assert expansion(order, set(), links) == (order, None)
    assert reserve_bridges(order, links, 8) == order


def test_near_miss_links_can_complete_an_independent_second_pair():
    order = list(range(8))
    links = {0: {2}, 1: {5}}
    assert paired_order(order, links, candidates=order)[:5] == [0, 1, 2, 3, 5]
    links[1].add(4)
    assert paired_order(order, links, candidates=order) == order

def test_abbreviations_do_not_create_search_seeds_or_change_the_exact_graph():
    exact, mentions, extended = title_evidence(
        ["Zinnia Lake (east)", "Atlas", "Guide"], ["", "Zinnia Lake", "Atlas"]
    )
    assert not mentions("Zinnia Lake")
    assert exact == [set(), {2}, {1}]
    assert extended == [{1}, {0, 2}, {1}]


def test_sole_bridge_added_to_spare_capacity_can_survive_reranking():
    order = list(range(16))
    assert paired_order(order, {0: {15}, 1: set()}, candidates=order)[:5] == [0, 1, 2, 3, 15]


def test_lead_rescue_preserves_an_existing_fifth_place_pair():
    links = {0: {5}, 1: {4}}
    order = list(range(6))
    assert paired_order(order, links, candidates=[0, 4, 1, 5, 2, 3]) == order


def test_secondary_link_requires_independent_retrieval_to_displace_a_direct_match():
    order = list(range(10))
    links = {0: set(), 1: {8}}
    assert paired_order(order, links, candidates=order[:8]) == order
    assert paired_order(order, links, candidates=order)[:5] == [0, 1, 2, 3, 8]
    assert paired_order(order, {0: {8}, 1: set()}, candidates=order[:8])[:5] == [0, 1, 2, 3, 8]
