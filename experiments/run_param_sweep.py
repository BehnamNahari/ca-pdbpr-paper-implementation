"""Experiments 2 and 3 -- Fig. 4 and Fig. 5 (Section 7.4): effect of one
hyper-parameter on the accuracy.

    python -m experiments.run_param_sweep --preset fig4    # epsilon in 0.1 ... 0.9 on Solna
    python -m experiments.run_param_sweep --preset fig5    # l in {2, 5, 10, 20, 50} on Solna

The paper presets sweep the similarity threshold (Fig. 4) and preferred-category
count (Fig. 5) for CA-PDBPR.

    python -m experiments.run_param_sweep --preset fig4
"""
from __future__ import annotations

import ast

from .common import (CITIES, base_parser, default_out, environment, mean_std, parse_overrides,
                     run_trials, save_json)

PRESETS = {
    # name: (parameter, values, city)
    "fig4": ("epsilon", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], "Solna"),
    "fig5": ("n_pref", [2, 5, 10, 20, 50], "Solna"),
}


def main(argv=None):
    p = base_parser(__doc__)
    p.add_argument("--preset", choices=sorted(PRESETS), help="reproduce a figure of the paper")
    p.add_argument("--param", help="hyper-parameter to vary")
    p.add_argument("--values", nargs="+", help="values of the hyper-parameter")
    p.add_argument("--city", default=None, choices=CITIES)
    p.add_argument("--name", default=None, help="experiment name used for the output file")
    args = p.parse_args(argv)

    if args.preset:
        param, values, city = PRESETS[args.preset]
        name = args.name or f"{args.preset}_{param}"
        city = args.city or city
        if args.values:
            values = [ast.literal_eval(v) for v in args.values]
    else:
        if not (args.param and args.values):
            p.error("give --preset, or --param together with --values")
        param, values = args.param, [ast.literal_eval(v) for v in args.values]
        city = args.city or "Solna"
        name = args.name or f"sweep_{param}"
    hp = parse_overrides(args.overrides)

    tasks = [dict(model_name=m, city=city, seed=s, hparams={**hp, param: v},
                  data_root=args.data_root, tag={"value": v})
             for m in args.models for v in values for s in args.seeds]
    trials = run_trials(tasks, jobs=args.jobs, label=name)

    summary = {}
    for m in args.models:
        summary[m] = [dict(value=v, mean_neighbours=_mean_nbrs(trials, m, v),
                           metrics=mean_std([t for t in trials if t["model"] == m and t["value"] == v]))
                      for v in values]
    save_json(default_out(name, args.out),
              dict(experiment=name, param=param, values=values, city=city, environment=environment(),
                   overrides=hp, seeds=args.seeds, summary=summary, trials=trials))


def _mean_nbrs(trials, model, value):
    vals = [t["mean_neighbours"] for t in trials
            if t["model"] == model and t["value"] == value and "mean_neighbours" in t]
    return sum(vals) / len(vals) if vals else None


if __name__ == "__main__":
    main()
