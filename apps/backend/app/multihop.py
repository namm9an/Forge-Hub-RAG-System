"""Pure title linking and bounded evidence selection. Inputs are in descending similarity order."""
import re
from itertools import zip_longest


def title_graph(titles, texts):
    names = {}
    for i, title in enumerate(titles):
        tokens = tuple(re.findall(r"\w+", title.casefold()))
        if 1 <= len(tokens) <= 10 and (len(tokens) > 1 or len(tokens[0]) >= 5):
            names[tokens] = i if tokens not in names else None
    lengths = {len(key) for key, value in names.items() if value is not None}

    def mentions(text):
        words = re.findall(r"\w+", text.casefold())
        return {target for n in lengths for i in range(len(words) - n + 1)
                if (target := names.get(tuple(words[i:i+n]))) is not None}

    links = [set() for _ in titles]
    for i, text in enumerate(texts):
        for j in mentions(text) - {i}:
            links[i].add(j)
            links[j].add(i)
    return links, mentions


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


def paired_order(order, links):
    if len(order) <= 5:
        return order[:]
    related = links[order[0]] | links[order[1]]
    if not related.intersection(order[:5]):
        for i in range(5, min(len(order), 12)):
            if order[i] in related:
                return order[:4] + [order[i]] + order[4:i] + order[i+1:]
    return order[:]
