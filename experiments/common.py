"""Shared data loading, training, and reporting helpers for paper experiments."""
from __future__ import annotations

import argparse
import ast
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np

from capdbpr import CITIES, POIDataset, evaluate, load_city

from .models import build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
TOP_N = (5, 10)


# ------------------------------------------------------------------ CLI helpers
def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--models", nargs="+", choices=("CA-PDBPR", "PDBPR"), default=["CA-PDBPR"],
                   help="paper model or the PDBPR ablation")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2],
                   help="one run per seed; results are averaged")
    p.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", dest="overrides",
                   help="hyper-parameter overrides passed to the model factory, e.g. epochs=5")
    p.add_argument("--data-root", default=None, help="folder with the city sub-folders")
    p.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    p.add_argument("--out", default=None, help="output JSON file (default: results/<experiment>.json)")
    return p


def parse_overrides(pairs: Iterable[str]) -> dict:
    out = {}
    for pair in pairs:
        name, _, value = pair.partition("=")
        try:
            out[name] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            out[name] = value
    return out


# ------------------------------------------------------------------- one trial
def run_trial(model_name: str, city: str, seed: int, hparams: Optional[dict] = None,
              data_root: Optional[str] = None, data: Optional[POIDataset] = None,
              epoch_callback: Optional[Callable] = None, tag: Optional[dict] = None) -> dict:
    """Build -> fit -> evaluate one model on one dataset with one seed."""
    data = data if data is not None else load_city(city, data_root)
    hparams = dict(hparams or {})
    model = build_model(model_name, seed=seed, **hparams)
    t0 = time.perf_counter()
    model.fit(data, epoch_callback=epoch_callback)
    fit_seconds = time.perf_counter() - t0
    metrics = evaluate(model, data, ks=TOP_N)
    extra = {}
    if hasattr(model, "n_neighbours"):
        extra["mean_neighbours"] = float(np.mean(model.n_neighbours))
    if hasattr(model, "close"):
        model.close()
    return dict(model=model_name, dataset=data.name, seed=seed, hparams=hparams,
                fit_seconds=fit_seconds, metrics=metrics, **extra, **(tag or {}))


def _trial_from_task(task: dict) -> dict:
    return run_trial(**task)


def run_trials(tasks: List[dict], jobs: int = 1, label: str = "") -> List[dict]:
    """Run ``run_trial(**task)`` for every task, optionally in parallel."""
    results = []
    t0 = time.perf_counter()

    def report(res):
        m = res["metrics"]
        print(f"[{label} {len(results)}/{len(tasks)} {time.perf_counter() - t0:6.0f}s] "
              f"{res['model']:10s} {res['dataset']:13s} seed={res['seed']} "
              + " ".join(f"{k}={v}" for k, v in res["hparams"].items()) +
              f" | P@5={m['P@5']:.4f} R@5={m['R@5']:.4f} P@10={m['P@10']:.4f} R@10={m['R@10']:.4f}"
              f" MAP={m['MAP']:.4f} MRR={m['MRR']:.4f} fit={res['fit_seconds']:.0f}s", flush=True)

    if jobs <= 1:
        for task in tasks:
            results.append(run_trial(**task))
            report(results[-1])
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for res in pool.map(_trial_from_task, tasks):
                results.append(res)
                report(res)
    return results


# ------------------------------------------------------------------ aggregation
def mean_std(trials: List[dict]) -> Dict[str, Dict[str, float]]:
    """Mean and (population) std of every metric over a list of trials."""
    keys = trials[0]["metrics"].keys()
    out = {}
    for k in keys:
        vals = np.array([t["metrics"][k] for t in trials], dtype=float)
        out[k] = dict(mean=float(vals.mean()), std=float(vals.std()), n=int(len(vals)))
    return out


def environment() -> dict:
    return dict(python=platform.python_version(), numpy=np.__version__,
                machine=platform.processor() or platform.machine(), cpus=os.cpu_count(),
                time=time.strftime("%Y-%m-%d %H:%M:%S"))


def save_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    print(f"saved {path}")


def default_out(name: str, out: Optional[str]) -> str:
    return out or os.path.join(RESULTS_DIR, f"{name}.json")


__all__ = ["CITIES", "RESULTS_DIR", "TOP_N", "base_parser", "parse_overrides", "run_trial",
           "run_trials", "mean_std", "environment", "save_json", "default_out"]
