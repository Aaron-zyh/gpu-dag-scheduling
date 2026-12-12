# Copyright (c) 2026 Yuanhai Zhang and contributors
# SPDX-License-Identifier: MIT
"""Ascend 310P case-study adapter for benchmark_case_study.py."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess

from get_DAG_tasks import get_DAG_tasks
from .plan import BUDGET, make_plans, plan_json, plan_text

METHODS = ('Proposed', 'Greedy')


def save(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf8')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode_replay(text, warmup, repeats, *, expected_cores=BUDGET):
    """Reject missing, duplicated, reordered, nonfinite or incorrect samples."""
    records = [json.loads(line) for line in text.splitlines() if line.strip()]
    configs = [record for record in records if record.get('kind') == 'configuration']
    if len(configs) != 2 or any(not record.get('soc', '').startswith('Ascend310P')
                              or type(record.get('cores')) is not int or record['cores'] < expected_cores
                              for record in configs):
        raise ValueError('Expected two configurations for an Ascend310P with at least eight AI cores')
    if configs[0]['soc'] != configs[1]['soc'] or configs[0]['cores'] != configs[1]['cores']:
        raise ValueError('Mismatched replay devices')
    if any(record.get('kind') not in ('configuration', 'replay') for record in records):
        raise ValueError('Unexpected executor output')
    samples = [record for record in records if record['kind'] == 'replay']
    expected = [(run, (run + position) % 2) for run in range(warmup + repeats) for position in range(2)]
    if [(s.get('run'), s.get('plan')) for s in samples] != expected:
        raise ValueError('Incomplete, duplicated or reordered replay samples')
    for sample in samples:
        value = sample.get('host_ms')
        if sample.get('correct') is not True or isinstance(value, bool) or not isinstance(value, (float, int)) \
                or not math.isfinite(value) or value <= 0:
            raise ValueError('Incorrect output or invalid timing')
    return configs, [sample for sample in samples if sample['run'] >= warmup]


def run_ascend(args, root, output, inputs):
    backend = Path(__file__).resolve().parent
    metadata = {'platform': 'ascend310p', 'core_budget': BUDGET, 'status': 'preparing',
                'planner': 'ascend-group-local-rounded-segmented',
                'repetitions': 100, 'warmup_runs': args.npu_warmup,
                'updates_per_work_unit': args.npu_updates, 'unit': 'ms',
                'host': platform.platform(), 'created_utc': datetime.now(timezone.utc).isoformat(),
                'timing': 'steady_clock around runtime-model ExecuteAsync and stream synchronization; excludes build, preparation and output verification',
                'sources_sha256': {p.relative_to(backend).as_posix(): digest(p) for p in sorted(backend.rglob('*'))
                                   if p.is_file() and p.suffix in ('.py', '.cpp', '.h', '.txt')},
                'cases': []}
    save(output / 'metadata.json', metadata)
    try:
        for average in args.averages:
            for name, (directory, source) in inputs.items():
                native, costs, _, _, _, _, _ = get_DAG_tasks(
                    args.task, directory.relative_to(root).as_posix() + '/', desired_avg_C=average)
                work = {node: int(costs[node]) for node in sorted(costs)}
                graph = {node: [] for node in work}
                for parent, children in native.items():
                    for child in children:
                        graph[child].append(parent)
                plans, checks = make_plans(graph, work)
                prefix = f'{name}_avg{average:g}'
                case = {'benchmark': name.title(), 'average_target': average,
                        'average_actual': statistics.mean(work.values()), 'dataset': directory.relative_to(root).as_posix(),
                        'task': args.task, 'input_sha256': digest(source), 'workloads': work,
                        'updates_per_node': {node: value * args.npu_updates for node, value in work.items()},
                        'plans': {}, 'checks': checks}
                for method, steps in plans.items():
                    path = output / (prefix + '_' + method.lower() + '.plan')
                    path.write_text(plan_text(graph, work, steps, warmup=args.npu_warmup,
                                              updates=args.npu_updates), encoding='ascii')
                    save(path.with_suffix('.json'), plan_json(graph, work, steps))
                    case['plans'][method] = {'file': path.name, 'sha256': digest(path)}
                metadata['cases'].append(case)
        metadata['status'] = 'prepared'
        save(output / 'metadata.json', metadata)
        if args.prepare_only:
            print(f'Prepared {2 * len(metadata["cases"])} validated Ascend plans: {output}')
            return
        binary = (args.npu_binary or root / 'build/ascend/dag_bench').resolve()
        if not binary.is_file():
            raise RuntimeError('Ascend executor not found. Build code/ascend with CMake, or supply --npu-binary.')
        metadata.update(executor=str(binary), executor_sha256=digest(binary), status='measuring')
        save(output / 'metadata.json', metadata)
        rows = []
        with (output / 'raw.csv').open('w', encoding='utf8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['benchmark', 'average_target', 'method', 'core_budget', 'iteration', 'time_ms'])
            writer.writeheader()
            for case in metadata['cases']:
                plans = [output / case['plans'][method]['file'] for method in METHODS]
                log = output / (plans[0].stem.removesuffix('_proposed') + '_replay.jsonl')
                command = [str(binary), '--replay-pair', *map(str, plans)]
                # Persist every output line even when the device process fails.
                with log.open('w', encoding='utf8') as handle, log.with_suffix('.stderr.log').open('w', encoding='utf8') as errors:
                    subprocess.run(command, cwd=root, stdout=handle, stderr=errors,
                                   check=True, timeout=3600)
                configs, samples = decode_replay(log.read_text(encoding='utf8'), args.npu_warmup, 100)
                case.update(device=configs[0], command=command, log=log.name)
                for sample in samples:
                    writer.writerow({'benchmark': case['benchmark'], 'average_target': case['average_target'],
                                     'method': METHODS[sample['plan']], 'core_budget': BUDGET,
                                     'iteration': sample['run'] - args.npu_warmup + 1, 'time_ms': sample['host_ms']})
                stream.flush()
                for index, method in enumerate(METHODS):
                    values = [sample['host_ms'] for sample in samples if sample['plan'] == index]
                    rows.append({'Method': method, 'Benchmark': case['benchmark'], 'platform': configs[0]['soc'],
                                 'core_budget': BUDGET, 'average_target': case['average_target'], 'count': len(values),
                                 'max_ms': max(values), 'avg_ms': statistics.mean(values), 'std_ms': statistics.pstdev(values)})
                save(output / 'summary.json', rows)
                save(output / 'metadata.json', metadata)
                print(f'Ascend {case["benchmark"]} avg={case["average_target"]}: 100 samples per method', flush=True)
        with (output / 'summary.csv').open('w', encoding='utf8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for average in args.averages:
            lines = [f'# Ascend 310P, core budget 8, average workload {average:g} (ms)', '',
                     '| Method | Benchmark | max | avg | std |', '|---|---|---:|---:|---:|']
            for row in rows:
                if row['average_target'] == average:
                    lines.append(f'| {row["Method"]} | {row["Benchmark"]} | {row["max_ms"]:.2f} | {row["avg_ms"]:.2f} | {row["std_ms"]:.2f} |')
            (output / f'table_avg{average:g}.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
        metadata['status'] = 'complete'
        save(output / 'metadata.json', metadata)
        print(f'Ascend measurements saved to {output}')
    except Exception as error:
        metadata.update(status='failed', error=str(error))
        save(output / 'metadata.json', metadata)
        raise
