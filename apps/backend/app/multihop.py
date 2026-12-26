"""Pure title linking and bounded evidence selection. Inputs are in descending similarity order."""
import re
from itertools import zip_longest


_SUFFIX = re.compile(r"\s+(?:\([^()]+\)|(?:[A-Z]\.){2,})\s*$")


def title_graph(titles, texts, *, include_aliases=True):
    names = {}
    for i, title in enumerate(titles):
        tokens = tuple(re.findall(r"\w+", title.casefold()))
        if 1 <= len(tokens) <= 10 and (len(tokens) > 1 or len(tokens[0]) >= 5):
            names[tokens] = i if tokens not in names else None
    # Resolve a shortened label only if it cannot collide with a full title or another edition.
    aliases = {}
    for i, title in enumerate(titles):
        short = _SUFFIX.sub("", title)
        tokens = tuple(re.findall(r"\w+", short.casefold()))
        if short != title and 2 <= len(tokens) <= 10 and tokens not in names:
            aliases[tokens] = i if tokens not in aliases else None
    if include_aliases:
        names.update(aliases)
    by_first = {}
    for key, target in names.items():
        if target is not None:
            by_first.setdefault(key[0], set()).add(len(key))
    qualifier = re.compile(r"\s*(?:\(|(?:[A-Z]\.){2,})")

    def mentions(text):
        matches = set()
        ends = None
        words = re.findall(r"\w+", text.casefold())
        for i, word in enumerate(words):
            for n in by_first.get(word, ()):
                if i+n > len(words):
                    continue
                key = tuple(words[i:i+n])
                target = names.get(key)
                if target is None:
                    continue
                if key in aliases:
                    # Only abbreviated references need an edition or organization suffix check.
                    if ends is None:
                        ends = [m.end() for m in re.finditer(r"\w+", text)]
                    if i+n > len(ends) or qualifier.match(text, ends[i+n-1]):
                        continue
                matches.add(target)
        return matches

    links = [set() for _ in titles]
    for i, text in enumerate(texts):
        for j in mentions(text) - {i}:
            links[i].add(j)
            links[j].add(i)
    return links, mentions


def title_evidence(titles, texts):
    """Only literal references may seed a search. Short names can supplement it."""
    exact, mentions = title_graph(titles, texts, include_aliases=False)
    extended = title_graph(titles, texts)[0] if any(map(_SUFFIX.search, titles)) else exact
    return exact, mentions, extended


def interleave(first, second, limit):
    combined = {}
    for pair in zip_longest(first, second):
        for item in pair:
            if item is not None:
                combined[item] = None
            if len(combined) == limit:
                return list(combined)
    return list(combined)


def expansion(order, seed, links):
    """Return the linked pool and at most one missing bridge for a second lookup."""
    near = set().union(*(links[x] for x in seed.union(order[:2])))
    titles = sorted(seed) + sorted(near - seed)[:12]
    pivot = None if near.intersection(order[:5]) else min(near.difference(order), default=None)
    return interleave(order, titles, len(order)), pivot


def reserve_bridges(order, links, limit):
    """Use spare capacity only. Never evict a direct match for an inferred link."""
    candidates = list(order)
    for parent in order[:5]:
        if len(candidates) >= limit:
            break
        peers = links[parent]
        if not peers.intersection(candidates) and len(peers) == 1:
            candidates.append(next(iter(peers)))
    return candidates


def paired_order(order, links, *, candidates=()):
    if len(order) <= 5:
        return order[:]
    # A reserve link from the runner-up alone cannot evict a direct result.
    secondary = links[order[1]]
    related = links[order[0]] | (secondary.intersection(candidates) if candidates else secondary)
    if candidates and order[4] not in related:
        # Preserve a pair already in the shortlist. Rescue a unique early bridge
        # or the next-ranked linked passage when the fifth slot is unconnected.
        lead = links[order[0]].intersection(order)
        unpaired = not related.intersection(order[:5])
        if len(lead) == 1 and (unpaired or lead.intersection(candidates[:5])) and not lead.intersection(order[:5]):
            i = order.index(next(iter(lead)))
            return order[:4] + [order[i]] + order[4:i] + order[i+1:]
        if order[5] in related:
            return order[:4] + [order[5], order[4]] + order[6:]
    if not related.intersection(order[:5]):
        for i in range(5, min(len(order), 12)):
            if order[i] in related:
                return order[:4] + [order[i]] + order[4:i] + order[i+1:]
    return order[:]
