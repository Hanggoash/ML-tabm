"""Run the official Task A pipeline using only self-generated trusted checkpoints."""

import argparse
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('evaluate', 'ensemble'))
    parser.add_argument('evaluation_dir', type=Path)
    parser.add_argument('--seeds', type=int, default=15)
    parser.add_argument('--paper-dir', type=Path,
                        default=Path(__file__).resolve().parents[3] / 'paper')
    args = parser.parse_args()
    paper = args.paper_dir.resolve()
    evaluation = args.evaluation_dir.resolve()
    if not evaluation.is_relative_to(paper / 'exp/course/A'):
        raise ValueError('Output must be under paper/exp/course/A')
    if not 1 <= args.seeds <= 15:
        raise ValueError('Seeds must be between 1 and 15')
    os.chdir(paper)
    sys.path.insert(0, str(paper))
    # The official pipeline stores complete training state, not just tensor weights.
    # This environment variable is scoped to the worker and its own checkpoints.
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    import lib
    lib.configure_libraries()
    if args.mode == 'evaluate':
        from bin.evaluate import main as evaluate
        evaluate(evaluation, n_seeds=args.seeds, function='bin.model.main')
    else:
        from bin.ensemble import main as ensemble
        if args.seeds < 5:
            raise ValueError('At least five completed seeds are needed for an ensemble')
        ensemble(evaluation, n_ensembles=args.seeds // 5, ensemble_size=5)


if __name__ == '__main__':
    main()
