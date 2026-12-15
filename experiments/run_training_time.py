"""Experiment 5 -- Fig. 7 (Section 7.4): training time against the training
data size.

    python -m experiments.run_training_time                    # CA-PDBPR, San Francisco
    python -m experiments.run_training_time --models PDBPR --sizes 5000 10000 20000

Random subsets of the training records of one city (default San Francisco,
the only city with ~100,000 records as on the paper's x-axis) are used; users,
POIs and the test set stay the same.  The measured quantity is the wall-clock
time of ``model.fit`` -- for CA-PDBPR that is neighbourhood creation
(Algorithm 2) plus T epochs of Algorithm 1 -- on one CPU core, without network
communication (as in the paper).
"""
from __future__ import annotations

import time

from capdbpr import load_city

from .common import CITIES, base_parser, default_out, environment, parse_overrides, save_json
from .models import build_model

DEFAULT_SIZES = [10000, 20000, 40000, 60000, 80000, 93393]


def main(argv=None):
    p = base_parser(__doc__)
    p.set_defaults(seeds=[0])
    p.add_argument("--city", default="SanFrancisco", choices=CITIES)
    p.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES,
                   help="numbers of training records")
    args = p.parse_args(argv)
    hp = parse_overrides(args.overrides)
    full = load_city(args.city, args.data_root)

    points = []
    for name in args.models:
        for size in sorted(set(min(s, full.n_train) for s in args.sizes)):
            for seed in args.seeds:
                data = full.subsample_train(size, seed=seed)
                model = build_model(name, seed=seed, **hp)
                t0 = time.perf_counter()
                model.fit(data)
                seconds = time.perf_counter() - t0
                point = dict(model=name, dataset=args.city, seed=seed, n_train=data.n_train,
                             fit_seconds=seconds, hparams=hp)
                if hasattr(model, "n_neighbours"):
                    point["mean_neighbours"] = float(model.n_neighbours.mean())
                    # neighbours of the *acting* user, averaged over training records
                    point["mean_neighbours_per_record"] = float(model.n_neighbours[data.train_users].mean())
                if hasattr(model, "close"):
                    model.close()
                del model
                points.append(point)
                print(f"[fig7] {name} {args.city} n_train={data.n_train:6d} seed={seed} "
                      f"fit {seconds:8.1f}s", flush=True)

    save_json(default_out("fig7_training_time", args.out),
              dict(experiment="fig7_training_time", city=args.city, environment=environment(),
                   overrides=hp, points=points))


if __name__ == "__main__":
    main()
