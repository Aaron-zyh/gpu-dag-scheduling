# Copyright (c) 2026 Yuanhai Zhang and contributors
# SPDX-License-Identifier: MIT

"""Prepare or measure the single-DAG GPU and Ascend case studies."""
import argparse
import contextlib
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))
from get_DAG_tasks import get_DAG_tasks
from task import DAGTask
from dag_schedle_gpu import gpu_dag_analysis

PLATFORMS = {'rtx3060': (30, 86, 'RTX 3060'), 'orin-nano': (8, 87, 'Orin')}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf8')


def compile_cuda(source, target, cc, nvcc):
    command = [nvcc, f'-arch=sm_{cc}', '-std=c++17', '-O3',
               '--expt-relaxed-constexpr', str(source), '-o', str(target)]
    subprocess.run(command, check=True)
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--platform', required=True, choices=[*PLATFORMS, 'ascend310p'])
    for name in ('gaussian', 'laplace', 'stencil'):
        parser.add_argument('--' + name, default='data_' + name,
                            help='Directory name under data/ (default: data_%(dest)s)')
    parser.add_argument('--task', type=int, default=0)
    parser.add_argument('--averages', nargs='+', type=float, default=[4, 20])
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--nvcc', default='nvcc')
    parser.add_argument('--npu-binary', type=Path, help='Ascend dag_bench executable')
    parser.add_argument('--npu-warmup', type=int, default=3)
    parser.add_argument('--npu-updates', type=int, default=1_000_000)
    args = parser.parse_args()
    if args.task < 0 or any(not math.isfinite(v) or v <= 0 for v in args.averages):
        parser.error('Task ID must be nonnegative and average workloads finite and positive')
    if len(set(args.averages)) != len(args.averages):
        parser.error('--averages cannot contain duplicates')
    if not 0 <= args.npu_warmup <= 100 or not 1 <= args.npu_updates <= 1048576:
        parser.error('Invalid Ascend warmup or update count')
    sm, cc, gpu_name = (8, None, 'Ascend310P') if args.platform == 'ascend310p' else PLATFORMS[args.platform]
    if args.npu_binary is not None:
        args.npu_binary = args.npu_binary.resolve()
    # Resolve outputs before changing cwd so caller-relative paths remain valid.
    output = (args.output or ROOT / 'results' / ('case_study_' + args.platform + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    inputs = {}
    for name in ('gaussian', 'laplace', 'stencil'):
        directory = (ROOT / 'data' / getattr(args, name)).resolve()
        if not directory.is_relative_to(ROOT / 'data'):
            parser.error('Benchmark directories must be inside data/')
        source = directory / f'Tau_{args.task}.gpickle'
        if not source.is_file():
            parser.error(f'Missing input: {source}')
        inputs[name] = (directory, source)
    output.mkdir(parents=True, exist_ok=False)
    os.chdir(ROOT)
    if args.platform == 'ascend310p':
        from ascend.benchmark import run_ascend
        run_ascend(args, ROOT, output, inputs)
        return
    metadata = {'status': 'preparing', 'platform': args.platform, 'expected_sm': sm,
                'expected_cc': cc, 'repetitions': 100, 'warmup_runs': 0,
                'protocol': '100 fresh executor processes per case/method; host chrono around cudaGraphLaunch + stream synchronization; excludes parsing, compilation and graph construction',
                'unit': 'ms', 'std_definition': 'population', 'host': platform.platform(),
                'created_utc': datetime.now(timezone.utc).isoformat(), 'cases': []}
    write_json(output / 'metadata.json', metadata)
    try:
        for average in args.averages:
            for name, (directory, source) in inputs.items():
                prefix = directory.relative_to(ROOT).as_posix() + '/'
                g, c, array, _, _, length, work = get_DAG_tasks(args.task, prefix, desired_avg_C=average)
                analysis = gpu_dag_analysis(DAGTask(g, array), c, sm, length, work)
                schedule = output / f'{name}_avg{average:g}.json'
                # Preserve the original JSON exporter; redirect its default path.
                exporter = analysis.write_to_json
                analysis.write_to_json = lambda *a, **k: exporter(str(schedule))
                with contextlib.redirect_stdout(io.StringIO()):
                    analysis.run()
                metadata['cases'].append({'benchmark': name.title(), 'average_target': average,
                    'average_actual': statistics.mean(array), 'nodes': len(array),
                    'dataset': directory.relative_to(ROOT).as_posix(), 'task': args.task,
                    'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                    'schedule': schedule.name, 'schedule_sha256': hashlib.sha256(schedule.read_bytes()).hexdigest()})
        metadata['status'] = 'prepared'
        write_json(output / 'metadata.json', metadata)
        if args.prepare_only:
            print(f'Prepared {len(metadata["cases"])} schedules: {output}')
            return
        nvcc = shutil.which(args.nvcc)
        if nvcc is None:
            raise RuntimeError('CUDA compiler nvcc not found. Schedules are prepared; install/use the CUDA Toolkit on the target platform.')
        suffix = '.exe' if os.name == 'nt' else ''
        probe = output / ('device_info' + suffix)
        commands = [compile_cuda(ROOT / 'code/scheduler/device_info.cu', probe, cc, nvcc)]
        detected = json.loads(subprocess.check_output([str(probe)], text=True))
        metadata['device'] = detected
        wrong_variant = ('laptop' in detected['name'].lower() if args.platform == 'rtx3060'
                         else not detected.get('integrated'))
        if wrong_variant or gpu_name.lower() not in detected['name'].lower() or detected['sm'] != sm or detected['cc'] != cc:
            raise RuntimeError(f'Target {args.platform} does not match detected device: {detected}')
        metadata['nvcc_version'] = subprocess.check_output([nvcc, '--version'], text=True)
        executors = {}
        for method, source in [('Proposed', 'proposed_scheduler.cu'), ('Greedy', 'greedy_scheduler.cu')]:
            target = output / (method.lower() + suffix)
            commands.append(compile_cuda(ROOT / 'code/scheduler' / source, target, cc, nvcc))
            executors[method] = target
        metadata['compile_commands'] = commands
        metadata['status'] = 'measuring'
        write_json(output / 'metadata.json', metadata)
        summary = []
        with (output / 'raw.csv').open('w', newline='', encoding='utf8') as raw:
            fields = ['benchmark', 'average_target', 'method', 'sm', 'iteration', 'time_ms']
            writer = csv.DictWriter(raw, fieldnames=fields)
            writer.writeheader()
            for case in metadata['cases']:
                times = {method: [] for method in executors}
                # Alternate methods within each repetition to reduce order drift.
                for iteration in range(1, 101):
                    order = list(executors) if iteration % 2 else list(reversed(executors))
                    for method in order:
                        workdir = output / 'runs' / case['schedule'].removesuffix('.json') / method.lower() / str(iteration)
                        workdir.mkdir(parents=True)
                        with (workdir / 'executor.log').open('w', encoding='utf8') as log:
                            subprocess.run([str(executors[method]), str(output / case['schedule'])],
                                           cwd=workdir, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
                        result = json.loads((workdir / 'result.json').read_text(encoding='utf8'))
                        value = result['main_return_value']
                        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                            raise ValueError(f'Invalid measured time: {result}')
                        milliseconds = value / 1000.0
                        times[method].append(milliseconds)
                        writer.writerow({**{k: case[k] for k in ('benchmark', 'average_target')},
                                         'method': method, 'sm': sm, 'iteration': iteration, 'time_ms': milliseconds})
                        raw.flush()
                for method, values in times.items():
                    summary.append({'Method': method, 'Benchmark': case['benchmark'], 'M': sm,
                        'average_target': case['average_target'], 'count': len(values),
                        'max_ms': max(values), 'avg_ms': statistics.mean(values), 'std_ms': statistics.pstdev(values)})
                write_json(output / 'summary.json', summary)
                print(f'{case["benchmark"]} avg={case["average_target"]}: 100 runs per method complete', flush=True)
        with (output / 'summary.csv').open('w', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        for average in args.averages:
            lines = [f'# Average workload {average:g} — {args.platform} (milliseconds)', '',
                     '| Method | Benchmark | M | max | avg | std |', '|---|---|---:|---:|---:|---:|']
            for row in summary:
                if row['average_target'] == average:
                    lines.append(f'| {row["Method"]} | {row["Benchmark"]} | {sm} | {row["max_ms"]:.2f} | {row["avg_ms"]:.2f} | {row["std_ms"]:.2f} |')
            (output / f'table_avg{average:g}.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
        metadata['status'] = 'complete'
        write_json(output / 'metadata.json', metadata)
        print(f'Measurements saved to {output}')
    except Exception as error:
        metadata['status'] = 'failed'
        metadata['error'] = str(error)
        write_json(output / 'metadata.json', metadata)
        raise


if __name__ == '__main__':
    main()
