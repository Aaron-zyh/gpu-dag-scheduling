# Copyright (c) 2026 Yuanhai Zhang and contributors
# SPDX-License-Identifier: MIT

"""Run archived single-DAG analysis or regenerate paper plots (Python 3.10)."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))


def cases(sweep):
    if sweep == 'm':
        return [(f'results_m{m}_1000tasks.txt', 'data-generic', m) for m in (4, 8, 16, 32, 64, 128, 256)]
    values = range(4, 10) if sweep == 'p' else range(10, 71, 10)
    return [(f'results_{sweep.upper()}{v}_M32_1000tasks.txt', f'data-{sweep.upper() if sweep == "v" else sweep}{v}', 32) for v in values]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['analyze', 'plot'])
    parser.add_argument('--sweep', choices=['m', 'p', 'v', 'all'], default='all')
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--results', type=Path, help='Analysis output or plot input directory')
    args = parser.parse_args()
    if not 1 <= args.count <= 1000:
        parser.error('--count must be between 1 and 1000')
    os.chdir(ROOT)
    sweeps = ['m', 'p', 'v'] if args.sweep == 'all' else [args.sweep]
    if args.action == 'analyze':
        required = {dataset for sweep in sweeps for _, dataset, _ in cases(sweep)}
        missing = sorted(dataset for dataset in required if not (ROOT / 'data' / dataset).is_dir())
        if missing:
            parser.error('Synthetic datasets are missing: ' + ', '.join(missing) +
                         '. Download synthetic-data.zip from '
                         'https://github.com/Aaron-zyh/gpu-dag-scheduling/releases '
                         'and extract it into the project root.')
    if args.action == 'plot':
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.show = lambda: None
        source = (args.results or ROOT / 'results').resolve()
        (ROOT / 'Figures').mkdir(exist_ok=True)
        # Execute archived plot formatting with an explicit input directory.
        for sweep in sweeps:
            script = ROOT / 'code' / f'plot_fig_{sweep}.py'
            code = script.read_text(encoding='utf8').replace('./results/', source.as_posix() + '/')
            exec(compile(code, str(script), 'exec'), {'__name__': '__main__'})
        return
    from get_DAG_tasks import get_DAG_tasks
    from task import DAGTask
    from dag_schedle_gpu import gpu_dag_analysis
    output = (args.results or ROOT / 'results').resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = []
    for sweep in sweeps:
        for filename, dataset, sm in cases(sweep):
            rows = [[], [], [], []]
            for idx in range(args.count):
                g, c, array, _, _, length, work = get_DAG_tasks(idx, f'data/{dataset}/')
                analysis = gpu_dag_analysis(DAGTask(g, array), c, sm, length, work)
                # Batch analysis needs bounds only; avoid per-task JSON side effects.
                analysis.write_to_json = lambda *a, **k: None
                with contextlib.redirect_stdout(io.StringIO()):
                    result = analysis.run()
                for row, value in zip(rows, result):
                    row.append(value)
            target = output / (filename if args.count == 1000 else filename.replace('1000tasks', f'{args.count}tasks'))
            target.write_text('\n'.join(' '.join(map(str, row)) for row in rows) + '\n', encoding='utf8')
            reference = ROOT / 'reference_results' / filename
            if not reference.is_file():
                report.append({'file': target.name, 'values': 4 * args.count,
                               'reference_comparison': 'not performed: no reference archive'})
                print(f'{target.name}: generated {4 * args.count} values', flush=True)
                continue
            expected = [list(map(float, line.split())) for line in reference.read_text().splitlines()]
            # The archived V10 experiment omitted two chain DAGs that crashed
            # the old get_blocks(). Keep their new results, align references.
            omitted = [653, 765] if dataset == 'data-V10' else []
            indices = [i for i in range(args.count) if i not in omitted]
            required = 998 if omitted else 1000
            if len(expected) != 4 or any(len(row) != required for row in expected):
                raise ValueError(f'Unexpected reference shape: {reference}')
            mismatches = sum(rows[r][idx] != expected[r][j] for r in range(4) for j, idx in enumerate(indices))
            compared = 4 * len(indices)
            report.append({'file': target.name, 'values': 4 * args.count, 'compared_values': compared,
                           'reference_mismatches': mismatches,
                           'task_ids_missing_from_reference': [i for i in omitted if i < args.count]})
            print(f'{target.name}: {mismatches}/{compared} compared values differ; '
                  f'{args.count - len(indices)} tasks absent from reference', flush=True)
    (output / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
