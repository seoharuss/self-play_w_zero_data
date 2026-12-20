#!/usr/bin/env python
"""R-Quest: compare final candidates, actual mixed Solver inputs and self-play inputs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from dataset import COHORTS, extract

HERE = Path(__file__).resolve().parent
DEFAULT_RUN = HERE.parent / 'runs' / 'rquest4b_full_20261117T121730_284010'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('extract', help='Extract all three cohorts, iterations 1-10 by default')
    p.add_argument('--run', type=Path, default=DEFAULT_RUN)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--iterations', type=int, nargs='+', default=list(range(1, 11)))
    p.add_argument('--cohorts', choices=COHORTS, nargs='+', default=list(COHORTS))
    p = sub.add_parser('prepare-model', help='Pin and download the selected embedder on login')
    p.add_argument('--cache', type=Path, default=HERE / 'cache' / 'huggingface')
    p.add_argument('--lock', type=Path, default=HERE / 'model.lock.json')
    p.add_argument('--revision', default='5cf2132abc99cad020ac570b19d031efec650f2b')
    p.add_argument('--token-file', type=Path, help='Default: QD_HF_TOKEN_PATH or .hf-inki/token')
    p = sub.add_parser('embed', help='Embed every included question; never truncate')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--lock', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--max-tokens', type=int, default=8192)
    p.add_argument('--instruction', default='')
    p = sub.add_parser('metrics', help='Full-cohort metrics plus equal-size comparisons')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--embeddings', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--clusters', type=int, nargs='+', default=[25, 50, 100])
    p.add_argument('--temperatures', type=float, nargs='+', default=[1.0, .1, .05])
    p.add_argument('--density-k', type=int, default=10)
    p.add_argument('--density-power', type=float, default=.5)
    p.add_argument('--seed', type=int, default=20261122)
    p.add_argument('--matched-size', type=int, default=0, help='0 = smallest cohort/iteration size')
    p.add_argument('--matched-repeats', type=int, default=5, help='0 disables only the additional matched analysis')
    args = parser.parse_args()
    if args.command == 'extract':
        extract(args.run, args.out, args.iterations, cohorts=args.cohorts)
    elif args.command == 'prepare-model':
        from embedding import prepare_model
        prepare_model(args.cache, args.lock, args.revision, args.token_file)
    elif args.command == 'embed':
        from embedding import encode
        encode(args.data, args.out, args.lock, args.batch_size, args.max_tokens, args.instruction)
    else:
        if not os.environ.get('SLURM_JOB_ID'):
            parser.error('Run full metric computation through sbatch; use run_question_diversity.sh')
        from reporting import run_metrics
        run_metrics(args.data, args.embeddings, args.out, args.clusters, args.temperatures,
                    args.density_k, args.density_power, args.seed, args.matched_size, args.matched_repeats)


if __name__ == '__main__':
    main()
