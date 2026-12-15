"""Experiment 4 -- Fig. 6 (Section 7.4): training and test loss against the
iteration number T.

    python -m experiments.run_convergence                      # CA-PDBPR on San Francisco
    python -m experiments.run_convergence --models PDBPR --city Solna

After every epoch the harness records

* the selected paper model's objective loss on training and test pairs;
* every ``--eval-every`` epochs, the top-N metrics on the test set.

The paper does not say which city Fig. 6 shows. Its loss values (about 73,000
on train vs 10,000 on test at the start, a 7:1 ratio) fit San Francisco
(93,393 train / 13,536 test records), which is therefore the default.
"""
from __future__ import annotations

import time

from capdbpr import evaluate, load_city

from .common import CITIES, TOP_N, base_parser, default_out, environment, parse_overrides, save_json
from .models import build_model


def _loss(model, data, split):
    users = data.train_users if split == "train" else data.test_users
    items = data.train_items if split == "train" else data.test_items
    return float(model.loss(users, items))


def main(argv=None):
    p = base_parser(__doc__)
    p.set_defaults(seeds=[0])
    p.add_argument("--city", default="SanFrancisco", choices=CITIES)
    p.add_argument("--eval-every", type=int, default=10, help="epochs between metric evaluations (0 = never)")
    args = p.parse_args(argv)
    hp = parse_overrides(args.overrides)
    data = load_city(args.city, args.data_root)

    runs = []
    for name in args.models:
        for seed in args.seeds:
            curve = []
            t0 = time.perf_counter()

            def callback(epoch, model, info):
                train_loss = _loss(model, data, "train")
                test_loss = _loss(model, data, "test")
                point = dict(epoch=epoch, train_loss=train_loss, test_loss=test_loss,
                             running_train_loss=info.get("train_loss"),
                             seconds=time.perf_counter() - t0)
                if args.eval_every and epoch % args.eval_every == 0:
                    point["metrics"] = evaluate(model, data, ks=TOP_N)
                curve.append(point)
                print(f"[fig6] {name} {args.city} seed={seed} epoch {epoch:3d} "
                      f"train {train_loss:10.1f}  test {test_loss:9.1f}"
                      + (f"  F1@5 {point['metrics']['F1@5']:.4f}" if "metrics" in point else ""),
                      flush=True)

            model = build_model(name, seed=seed, **hp)
            model.fit(data, epoch_callback=callback)
            if hasattr(model, "close"):
                model.close()
            runs.append(dict(model=name, dataset=args.city, seed=seed, hparams=hp, curve=curve))

    save_json(default_out("fig6_convergence", args.out),
              dict(experiment="fig6_convergence", city=args.city, n_train=data.n_train,
                   n_test=data.n_test, environment=environment(), runs=runs))


if __name__ == "__main__":
    main()
