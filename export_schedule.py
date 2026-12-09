# Copyright (c) 2026 Yuanhai Zhang and contributors
# SPDX-License-Identifier: MIT

"""Export one archived single-DAG schedule for the CUDA executors."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))
from get_DAG_tasks import get_DAG_tasks
from task import DAGTask
from dag_schedle_gpu import gpu_dag_analysis

if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='data_gaussian')
    parser.add_argument('--task', type=int, default=0)
    parser.add_argument('--sm', type=int, default=32)
    args = parser.parse_args()
    if args.sm <= 0 or args.task < 0:
        parser.error('--sm must be positive and --task nonnegative')
    os.chdir(ROOT)
    g, c, array, _, _, length, work = get_DAG_tasks(args.task, f'data/{args.dataset}/')
    analysis = gpu_dag_analysis(DAGTask(g, array), c, args.sm, length, work)
    print('Proposed, Greedy, Unaware, Graham:', analysis.run())
