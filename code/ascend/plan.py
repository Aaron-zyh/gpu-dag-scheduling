# Copyright (c) 2026 Yuanhai Zhang and contributors
# SPDX-License-Identifier: MIT
"""Validated, fixed-block plans for the Ascend DAG replay executor."""
from dataclasses import asdict
from fractions import Fraction
import networkx as nx

from .planner import BUDGET, Step, local_plan


def validate_graph(graph, work):
    if set(graph) != set(work) or list(graph) != list(range(1, len(graph) + 1)):
        raise ValueError('Expected contiguous, topologically ordered nodes 1..N')
    if not 1 <= len(graph) <= 66:
        raise ValueError('Ascend executor supports 1..66 nodes')
    for node, parents in graph.items():
        if type(work[node]) is not int or not 1 <= work[node] <= 4096:
            raise ValueError('Ascend executor requires integer workloads in 1..4096')
        if len(parents) > 8 or len(set(parents)) != len(parents) or any(p not in graph or p >= node for p in parents):
            raise ValueError('Expected at most 8 distinct, earlier parents per node')


def validate_plan(graph, work, steps, *, enforce_budget=True):
    """Check coverage, dependencies and maximum weighted antichain size.

    The weighted Dilworth reduction bounds every possible overlap allowed by
    the dependency graph, without assuming a particular block placement.
    Greedy deliberately has no global resource barrier.
    """
    validate_graph(graph, work)
    if not len(graph) <= len(steps) <= 66 * 7:
        raise ValueError('Invalid number of execution steps')
    ranges = {node: [] for node in graph}
    predecessors, node_steps, finish = [], {node: [] for node in graph}, []
    for index, step in enumerate(steps):
        if step.node not in graph or any(type(value) is not int for value in (step.first, step.count, step.blocks)):
            raise ValueError('Invalid execution segment')
        if not (0 <= step.first < work[step.node] and 1 <= step.count <= work[step.node] - step.first
                and 1 <= step.blocks <= min(BUDGET, work[step.node])):
            raise ValueError('Invalid segment range or parallelism')
        if len(set(step.waits)) != len(step.waits) or any(type(p) is not int or not 0 <= p < index for p in step.waits):
            raise ValueError('Dependencies must refer to distinct, earlier steps')
        before = set(step.waits)
        for parent in step.waits:
            before.update(predecessors[parent])
        for parent in graph[step.node]:
            if not node_steps[parent] or not set(node_steps[parent]) <= before:
                raise ValueError('Missing original DAG dependency')
        if node_steps[step.node] and not set(node_steps[step.node]) <= before:
            raise ValueError('Segments of one node must execute in order')
        ranges[step.node].append((step.first, step.count))
        node_steps[step.node].append(index)
        predecessors.append(before)
        finish.append(max((finish[p] for p in step.waits), default=Fraction()) + Fraction(step.count, step.blocks))
    for node, parts in ranges.items():
        end = 0
        for first, count in sorted(parts):
            if first != end:
                raise ValueError(f'Overlapping or missing workload at node {node}')
            end += count
        if end != work[node]:
            raise ValueError(f'Incomplete workload at node {node}')
        # All original parents must have been fully scheduled before any child.
        for parent in graph[node]:
            if not set(node_steps[parent]) <= predecessors[node_steps[node][0]]:
                raise ValueError('Child starts before every parent segment completes')
    total = sum(step.blocks for step in steps)
    flow = nx.DiGraph()
    for i, step in enumerate(steps):
        flow.add_edge('source', ('left', i), capacity=step.blocks)
        flow.add_edge(('right', i), 'sink', capacity=step.blocks)
        for pred in predecessors[i]:
            flow.add_edge(('left', pred), ('right', i), capacity=total + 1)
    peak = total - int(nx.maximum_flow_value(flow, 'source', 'sink'))
    if enforce_budget and peak > BUDGET:
        raise ValueError('Plan dependencies do not enforce the global core budget')
    return {'steps': len(steps), 'work_units': sum(work.values()), 'peak_concurrent_blocks': peak,
            'model_span': str(max(finish)), 'resource_dependencies_checked': enforce_budget}


def make_plans(graph, work):
    """Use the supplied Ascend group-local policy without global search/tuning."""
    validate_graph(graph, work)
    proposed = local_plan(graph, work, rule='rounded', mode='segmented')
    greedy, last = [], {}
    for node, parents in graph.items():
        last[node] = len(greedy)
        greedy.append(Step(node, 0, work[node], min(work[node], BUDGET), node,
                           sorted(last[parent] for parent in parents)))
    plans = {'Proposed': proposed, 'Greedy': greedy}
    diagnostics = {method: validate_plan(graph, work, plan, enforce_budget=method == 'Proposed')
                   for method, plan in plans.items()}
    return plans, diagnostics


def plan_text(graph, work, steps, *, warmup=3, repeats=100, updates=1_000_000):
    if not (type(warmup) is int and 0 <= warmup <= 100 and type(repeats) is int and 1 <= repeats <= 1000
            and type(updates) is int and 1 <= updates <= 1048576):
        raise ValueError('Invalid warmup/repeats/update count')
    lines = ['reference_graph', f'{BUDGET} 1 {warmup} {repeats} 0 {len(graph)} {len(steps)}']
    for node, parents in graph.items():
        lines.append(' '.join(map(str, [work[node], len(parents), *(p - 1 for p in parents)])))
    for step in steps:
        lines.append(' '.join(map(str, [step.node - 1, step.first, step.count, step.blocks,
                                       len(step.waits), *step.waits])))
    lines.append(f'balanced_updates {updates}')
    return '\n'.join(lines) + '\n'


def plan_json(graph, work, steps):
    return {'parents': graph, 'workloads': work, 'steps': [asdict(step) for step in steps]}
