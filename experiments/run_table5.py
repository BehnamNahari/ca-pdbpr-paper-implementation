"""Experiment 1 -- Table 5 (Sections 7.2 and 7.3): top-N accuracy on the five
FourSquare cities, including the PDBPR ablation.

    python -m experiments.run_table5                                  # CA-PDBPR + PDBPR, 5 cities
    python -m experiments.run_table5 --cities Solna --seeds 0 --set epochs=5  # smoke test
"""
from __future__ import annotations

from .common import (CITIES, base_parser, default_out, environment, mean_std, parse_overrides,
                     run_trials, save_json)


def main(argv=None):
    p = base_parser(__doc__)
    p.set_defaults(models=["CA-PDBPR", "PDBPR"])
    p.add_argument("--cities", nargs="+", default=CITIES, choices=CITIES)
    args = p.parse_args(argv)
    hp = parse_overrides(args.overrides)

    tasks = [dict(model_name=m, city=c, seed=s, hparams=hp, data_root=args.data_root)
             for c in args.cities for m in args.models for s in args.seeds]
    trials = run_trials(tasks, jobs=args.jobs, label="table5")

    summary = {}
    for c in args.cities:
        for m in args.models:
            sel = [t for t in trials if t["dataset"] == c and t["model"] == m]
            summary.setdefault(c, {})[m] = mean_std(sel)
    save_json(default_out("table5", args.out),
              dict(experiment="table5", environment=environment(), overrides=hp,
                   seeds=args.seeds, summary=summary, trials=trials))


if __name__ == "__main__":
    main()
