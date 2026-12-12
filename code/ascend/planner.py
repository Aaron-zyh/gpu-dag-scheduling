# Copyright (c) 2026 Yuanhai Zhang and contributors
# SPDX-License-Identifier: MIT

from dataclasses import dataclass, field
from fractions import Fraction
from math import lcm

BUDGET = 8
TICKS = lcm(*range(1, BUDGET + 1))


@dataclass
class Step:
    node: int
    first: int
    count: int
    blocks: int
    group: int
    waits: list = field(default_factory=list)


def ancestor_sets(graph):
    ancestors = {}
    for node, parents in graph.items():
        ancestors[node] = set(parents).union(*(ancestors[p] for p in parents))
    return ancestors


def ancestor_work(work, graph):
    return {n: work[n] + sum(work[p] for p in parents) for n, parents in ancestor_sets(graph).items()}


def allocation(group, remaining, caps, budget):
    total = sum(remaining[n] for n in group)
    quota = {n: Fraction(budget * remaining[n], total) for n in group}
    limit = {n: min(caps[n], remaining[n]) for n in group}
    blocks = {n: 1 for n in group}
    for _ in range(min(budget, sum(limit.values())) - len(group)):
        n = max((n for n in group if blocks[n] < limit[n]), key=lambda n: (quota[n] - blocks[n], -n))
        blocks[n] += 1
    return blocks


def proportional(group, remaining):
    total = sum(remaining[n] for n in group)
    quota = {n: Fraction(BUDGET * remaining[n], total) for n in group}
    blocks = {n: min(remaining[n], max(1, round(quota[n]))) for n in group}
    while sum(blocks.values()) > BUDGET:
        n = max((n for n in group if blocks[n] > 1), key=lambda n: blocks[n] - quota[n])
        blocks[n] -= 1
    return blocks


def place_group(group, ready, remaining, blocks, mode, recycle):
    chunks = [(n, remaining[n], blocks[n], ()) for n in group]
    lanes = []
    for i, (n, count, width, _) in enumerate(chunks):
        lanes.extend([(count * TICKS // width, i)] * width)
    deadline = max(t for t, _ in lanes)
    if not recycle:
        lanes = [(deadline, i) for _, i in lanes]
    lanes.extend([(0, -1)] * (BUDGET - len(lanes)))
    splits = 0
    for n in ready if mode != "allocated" else ():
        lanes.sort()
        choices = []
        for width in range(1, min(remaining[n], BUDGET) + 1):
            start = lanes[width - 1][0]
            count = min(remaining[n], (deadline - start) * width // TICKS)
            if count <= 0 or (count < remaining[n] and (mode == "filled" or splits)):
                continue
            stop = start + count * TICKS // width
            choices.append((count, -stop, -width))
        if choices:
            count, neg_stop, neg_width = max(choices)
            width = -neg_width
            waits = tuple(sorted({i for _, i in lanes[:width] if i >= 0}))
            lanes[:width] = [(-neg_stop, len(chunks))] * width
            chunks.append((n, count, width, waits))
            splits += count < remaining[n]
    return chunks, deadline


def group_chunks(primary, fillers, remaining, rule, mode):
    if rule == "rounded":
        blocks = proportional(primary, remaining)
        return place_group(primary, fillers, remaining, blocks, mode, False)[0]
    best_score = None
    best = None
    limit = min(len(fillers), BUDGET - len(primary)) if rule == "shared" else 0
    for size in range(limit + 1):
        cohort = primary + fillers[:size]
        shares = allocation(cohort, remaining, remaining, BUDGET)
        duration = max(Fraction(remaining[n], shares[n]) for n in primary)
        widths = {n: -(-remaining[n] // duration) for n in primary}
        chunks, ticks = place_group(primary, fillers, remaining, widths, mode, False)
        amount = sum(count for _, count, _, _ in chunks)
        splits = sum(count < remaining[n] for n, count, _, _ in chunks)
        score = (Fraction(ticks, amount), splits, ticks)
        if best_score is None or score < best_score:
            best, best_score = chunks, score
    return best


def local_plan(graph, work, rule="rounded", mode="segmented"):
    if mode not in ("filled", "segmented") or rule not in ("rounded", "compact", "shared"):
        raise ValueError(f"unknown local allocation rule: {rule}")
    ancestors = ancestor_sets(graph)
    weight = ancestor_work(work, graph)
    priority = sorted(graph, key=lambda n: (-weight[n], n))
    joins = sorted((n for n in graph if len(graph[n]) > 1), key=lambda n: (weight[n], n))
    remaining = work.copy()
    pending = {n: set() for n in graph}
    last = {}
    steps, ends, paths = [], [], []
    lanes = [(0, -1)] * BUDGET
    wave = 0
    for block in [ancestors[n] for n in joins] + [set(graph)]:
        while any(remaining[n] for n in block):
            ready = [n for n in priority if remaining[n] and all(not remaining[p] for p in graph[n])]
            primary = [n for n in ready if n in block][:BUDGET]
            heavy = [n for n in primary if remaining[n] >= BUDGET]
            if heavy:
                primary = [max(heavy, key=remaining.get)]
            fillers = [n for n in ready if n not in primary]
            chunks = group_chunks(primary, fillers, remaining, rule, mode)
            critical = max(chunks[:len(primary)], key=lambda part: Fraction(part[1], part[2]))[0]
            first = len(steps)
            for n, count, width, local in chunks:
                preds = pending[n] | {last[p] for p in graph[n]} | {first + j for j in local}
                if n in last:
                    preds.add(last[n])
                release = max((ends[p] for p in preds), default=0)
                start = max(release, sorted(lanes)[width - 1][0])
                implied = set().union(*(paths[p] for p in preds))
                ordered = preds | implied
                available = [i for i, (end, _) in enumerate(lanes) if end <= start]
                chosen = sorted(available, key=lambda i: (lanes[i][1] not in ordered
                                                           and lanes[i][1] >= 0, -lanes[i][0], i))[:width]
                preds.update(lanes[i][1] for i in chosen if lanes[i][1] >= 0)
                implied = set().union(*(paths[p] for p in preds))
                idx = len(steps)
                steps.append(Step(n, work[n] - remaining[n], count, width, wave, sorted(preds - implied)))
                paths.append(implied | preds)
                ends.append(start + count * TICKS // width)
                for i in chosen:
                    lanes[i] = (ends[-1], idx)
                last[n] = idx
                remaining[n] -= count
                pending[n].clear()
            for n in fillers:
                if remaining[n]:
                    pending[n].add(last[critical])
            for n, _, _, _ in chunks[len(primary):]:
                for child, parents in graph.items():
                    if critical in parents:
                        pending[child].add(last[n])
            wave += 1
    return steps

