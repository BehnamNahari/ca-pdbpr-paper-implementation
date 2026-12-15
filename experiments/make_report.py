"""Build ``results/REPORT.md`` and figures from paper experiment outputs.

    python -m experiments.make_report

Sections whose result file does not exist yet are skipped. Only CA-PDBPR and
the PDBPR ablation are included in the report.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from capdbpr import CITIES, load_city  # noqa: E402

from . import paper_results as paper  # noqa: E402
from .common import RESULTS_DIR  # noqa: E402

METRICS = paper.METRICS
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

# chart tokens (light surface): text in ink colours, series colour only on marks
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C_OURS, C_PAPER, C_THIRD = "#2a78d6", "#eb6834", "#1baf7a"


# ------------------------------------------------------------------ small utils
def _load(name: str) -> Optional[dict]:
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def _fmt(mean: float, std: Optional[float] = None) -> str:
    return f"{mean:.4f}" if std is None else f"{mean:.4f} ± {std:.4f}"


def _pct(ours: float, ref: float) -> str:
    return f"{100 * (ours - ref) / ref:+.0f}%" if ref else "n/a"


def _table(header: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def _style(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=10, color=INK, loc="left", pad=6)
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)


def _line(ax, x, y, color, label, marker="o", band=None, markers=True):
    if band is not None:
        ax.fill_between(x, np.asarray(y) - band, np.asarray(y) + band, color=color, alpha=0.12, linewidth=0)
    ax.plot(x, y, color=color, linewidth=2, label=label, solid_capstyle="round",
            marker=marker if markers else None, markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=1.5)


def _save(fig, name: str) -> str:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.patch.set_facecolor(SURFACE)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return f"figures/{name}"


def _legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9,
               labelcolor=INK, bbox_to_anchor=(0.5, 1.0))


# --------------------------------------------------------------------- sections
def section_datasets() -> str:
    rows = []
    for city in CITIES:
        s = load_city(city).summary()
        t = paper.TABLE4[city]
        rows.append([city, f"{s['n_users']} / {t['n']}", f"{s['n_items']} / {t['m']}",
                     f"{s['n_categories']} / {t['c']}", f"{s['visits']} / {t['visits']}",
                     f"{s['density']:.5f} / {t['density']:.5f}", f"{s['n_train']} / {s['n_test']}"])
    return ("## 1. Datasets (loaded / paper Table 4)\n\n" +
            _table(["City", "users n", "POIs m", "categories c", "visit records", "density",
                    "train / test records"], rows) + "\n")


def _paper_row(city: str, model: str):
    """Return the matching paper Table 5 row for a reproduced model."""
    return paper.TABLE5.get(city, {}).get(model)


def _merged_table5() -> Dict[str, Dict[str, dict]]:
    merged: Dict[str, Dict[str, dict]] = {}
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, "table5*.json"))):
        with open(path) as fh:
            for city, models in json.load(fh)["summary"].items():
                merged.setdefault(city, {}).update(models)
    paper_models = ("CA-PDBPR", "PDBPR")
    return {city: {m: models[m] for m in paper_models if m in models} for city, models in merged.items()}


def section_summary() -> str:
    """One compact table comparing paper results with this implementation."""
    res = _merged_table5()
    if not res:
        return ""
    keys = ["P@5", "R@5", "P@10", "R@10", "F1@5", "F1@10"]
    rows, ratios = [], {}
    for city in CITIES:
        for base in ("CA-PDBPR", "PDBPR"):
            ref = paper.TABLE5[city][base]
            rows.append([city, base, "paper"] + [f"{ref[METRICS.index(k)]:.4f}" for k in keys])
            mets = res.get(city, {}).get(base)
            if not mets:
                continue
            cells = []
            for k in keys:
                r = ref[METRICS.index(k)]
                cells.append(f"{mets[k]['mean']:.4f} ({_pct(mets[k]['mean'], r)})")
                ratios.setdefault(base, []).append(mets[k]["mean"] / r)
            rows.append(["", "", "reproduced"] + cells)
    out = ["## 0. Summary -- paper vs reproduction\n",
           "Mean over seeds; in brackets the relative difference to the paper's value.\n",
           _table(["City", "Model", "Source"] + keys, rows)]
    agg = [[name, str(len(v)), f"{np.median(v):.2f}", f"{min(v):.2f} - {max(v):.2f}",
            f"{100 * np.mean(np.abs(np.array(v) - 1)):.0f}%"] for name, v in ratios.items()]
    out.append("Agreement over all cities and the six metrics above (ratio = ours / paper):\n\n" +
               _table(["Model", "values", "median ratio", "range of the ratio", "mean absolute difference"], agg))
    return "\n".join(out) + "\n"


def section_table5() -> str:
    res = _merged_table5()
    if not res:
        return ""
    out = ["## 2. Table 5 -- top-N accuracy (Sections 7.2 and 7.3)\n",
           "`ours` = mean ± standard deviation over the seeds; `Δ` = relative difference of our mean "
           "to the paper's value.  MAP and MRR are MAP@10 and MRR@10 here (see the variants below).\n"]
    for city in CITIES:
        if city not in res:
            continue
        rows = []
        for model, mets in res[city].items():
            ref = _paper_row(city, model)
            n = mets["P@5"]["n"]
            if ref and model in paper.TABLE5.get(city, {}):
                rows.append([f"**{model}**", "paper"] + [f"{v:.4f}" for v in ref])
                label = ""
            else:
                label = f"**{model}**"
            rows.append([label, f"ours ({n} seed{'s' if n > 1 else ''})"] +
                        [_fmt(mets[m]["mean"], mets[m]["std"] if n > 1 else None) for m in METRICS])
            if ref:
                rows.append(["", "Δ vs paper"] + [_pct(mets[m]["mean"], r) for m, r in zip(METRICS, ref)])
        out.append(f"### {city}\n\n" + _table(["Model", "Source"] + METRICS, rows))

    # MAP / MRR cut-offs are not specified in the paper.
    rows = []
    for city in CITIES:
        for model in ("CA-PDBPR", "PDBPR"):
            mets = res.get(city, {}).get(model)
            ref = _paper_row(city, model)
            if not mets or not ref:
                continue
            rows.append([city, model, f"{ref[6]:.4f}"] +
                        [f"{mets[k]['mean']:.4f}" for k in ("MAP@5", "MAP@10", "MAP@all")] +
                        [f"{ref[7]:.4f}"] + [f"{mets[k]['mean']:.4f}" for k in ("MRR@5", "MRR@10", "MRR@all")])
    if rows:
        out.append("### MAP / MRR variants\n\nThe paper does not state the cut-off of its MAP and MRR "
                   "columns, so all standard variants are listed.\n\n" +
                   _table(["City", "Model", "paper MAP", "MAP@5", "MAP@10", "MAP@all",
                           "paper MRR", "MRR@5", "MRR@10", "MRR@all"], rows))

    # Ablation: gain of CA-PDBPR over PDBPR.
    rows = []
    for city in CITIES:
        ref_ca, ref_pd = paper.TABLE5[city]["CA-PDBPR"], paper.TABLE5[city]["PDBPR"]
        ca = res.get(city, {}).get("CA-PDBPR")
        pdbpr = res.get(city, {}).get("PDBPR")
        if not ca or not pdbpr:
            continue
        row = [city]
        for m in ("P@5", "R@5", "F1@5", "P@10", "R@10", "F1@10"):
            i = METRICS.index(m)
            cell = f"{_pct(ref_ca[i], ref_pd[i])} / {_pct(ca[m]['mean'], pdbpr[m]['mean'])}"
            row.append(cell)
        rows.append(row)
    if rows:
        out.append("### Ablation (Section 7.3): gain of CA-PDBPR over PDBPR -- paper / reproduced\n\n" +
                   _table(["City", "P@5", "R@5", "F1@5", "P@10", "R@10", "F1@10"], rows))

    out.append(f"![paper vs reproduced]({_fig_scatter(res)})\n")
    return "\n".join(out) + "\n"


def _fig_scatter(res) -> str:
    fig, ax = plt.subplots(1, 1, figsize=(5.0, 4.8))
    lo, hi = 0.008, 0.4
    for model, color, marker in (("CA-PDBPR", C_OURS, "o"), ("PDBPR", C_PAPER, "s")):
        xs, ys = [], []
        for city in CITIES:
            mets, ref = res.get(city, {}).get(model), paper.TABLE5.get(city, {}).get(model)
            if mets and ref:
                xs += ref[:6]
                ys += [mets[m]["mean"] for m in METRICS[:6]]
        if xs:
            ax.scatter(xs, ys, s=42, color=color, marker=marker, edgecolors=SURFACE, linewidths=1.2,
                       label=model, zorder=3)
    ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=1)
    ax.text(hi * 0.93, hi * 0.72, "equal", color=INK2, fontsize=8, ha="right")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    _style(ax, "CA-PDBPR paper results vs reproduction", "reported in the paper", "reproduced (mean over seeds)")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    fig.suptitle("Reproduced vs reported: P, R and F1 at 5 and 10 on the five cities", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, "table5_scatter.png")


def _sweep_section(fname: str, ref: dict, number: str, title: str, xlabel: str, figname: str) -> str:
    data = _load(fname)
    if not data:
        return ""
    out = [f"## {number} {title}\n"]
    x = data["values"]
    model_names = [name for name in data["summary"] if name in ("CA-PDBPR", "PDBPR")]
    if not model_names:
        return ""
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True)
    main = "CA-PDBPR"
    for ax, metric in zip(axes.ravel(), METRICS):
        for model in model_names:
            rows = data["summary"][model]
            mean = np.array([r["metrics"][metric]["mean"] for r in rows])
            std = np.array([r["metrics"][metric]["std"] for r in rows])
            _line(ax, x, mean, C_OURS if model == main else C_THIRD, f"{model} (ours, mean ± sd)", band=std)
        if ref.get("values") == x:
            _line(ax, x, ref[metric], C_PAPER, "CA-PDBPR (paper, read off the figure)", marker="s")
        _style(ax, metric, xlabel if ax in axes[1] else "")
        ax.set_xticks(x)
    _legend(fig, axes[0, 0])
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out.append(f"![{title}]({_save(fig, figname)})\n")
    for model in model_names:
        rows = data["summary"][model]
        table = []
        for i, r in enumerate(rows):
            line = [str(r["value"])]
            if r.get("mean_neighbours") is not None:
                line.append(f"{r['mean_neighbours']:.0f}")
            for metric in METRICS:
                cell = _fmt(r["metrics"][metric]["mean"])
                if ref.get("values") == x:
                    cell += f" ({ref[metric][i]:.4f})"
                line.append(cell)
            table.append(line)
        header = [data["param"]] + (["mean neighbours"] if rows[0].get("mean_neighbours") is not None else [])
        out.append(f"{model} on {data['city']}, {len(data['seeds'])} seeds; paper value in brackets.\n\n" +
                   _table(header + METRICS, table))
    return "\n".join(out) + "\n"


def section_convergence(fname: str, number: str, figname: str) -> str:
    data = _load(fname)
    if not data:
        return ""
    models = sorted({r["model"] for r in data["runs"] if r["model"] in ("CA-PDBPR", "PDBPR")})
    if not models:
        return ""
    out = [f"## {number} Fig. 6 -- loss against the iteration number ({data['city']}, "
           f"{data['n_train']} train / {data['n_test']} test records)\n"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    rows = []
    for model, color in zip(models, (C_OURS, C_THIRD, C_PAPER)):
        runs = [r for r in data["runs"] if r["model"] == model]
        epochs = [p["epoch"] for p in runs[0]["curve"]]
        train = np.mean([[p["train_loss"] for p in r["curve"]] for r in runs], axis=0)
        test = np.mean([[p["test_loss"] for p in r["curve"]] for r in runs], axis=0)
        _line(axes[0], epochs, train, color, model, markers=False)
        _line(axes[1], epochs, test, color, model, markers=False)
        ev = [p["epoch"] for p in runs[0]["curve"] if "metrics" in p]
        if ev:
            f1 = np.mean([[p["metrics"]["F1@5"] for p in r["curve"] if "metrics" in p] for r in runs], axis=0)
            _line(axes[2], ev, f1, color, model, markers=len(ev) <= 20)
            best = int(np.argmax(f1))
            f1_txt = f"{f1[best]:.4f} (epoch {ev[best]}) / {f1[-1]:.4f}"
        else:
            f1_txt = "n/a"
        num = lambda v: f"{v:.0f}" if v < 1e7 else f"{v:.1e}"
        rows.append([model, str(len(runs)), num(train[0]), num(train[-1]), num(test[0]),
                     f"{num(test.min())} (epoch {epochs[int(test.argmin())]})", num(test[-1]), f1_txt])
    _style(axes[0], "Training loss", "iteration number T")
    _style(axes[1], "Test loss", "iteration number T")
    for ax in axes[:2]:                      # a diverging run needs a log axis to stay readable
        ys = np.concatenate([line.get_ydata() for line in ax.get_lines()])
        if ys.max() > 20 * ys.min() > 0:
            ax.set_yscale("log")
            ax.set_title(ax.get_title(loc="left") + " (log scale)", fontsize=10, color=INK, loc="left", pad=6)
    _style(axes[2], "F1@5 on the test set", "iteration number T")
    if len(models) > 1:
        _legend(fig, axes[0])
    fig.tight_layout(rect=(0, 0, 1, 0.93 if len(models) > 1 else 1))
    out.append(f"![convergence]({_save(fig, figname)})\n")
    out.append(_table(["Model", "runs", "train loss, epoch 1", "train loss, last", "test loss, epoch 1",
                       "test loss, minimum", "test loss, last", "F1@5 best / last"], rows))
    p = paper.FIG6
    out.append(f"Paper (Fig. 6, read off the plot): training loss about {p['train_start']} -> {p['train_end']}, "
               f"test loss about {p['test_start']} -> minimum {p['test_min']} -> {p['test_end']} at T = 100.\n")
    return "\n".join(out) + "\n"


def section_training_time() -> str:
    data = _load("fig7_training_time.json")
    if not data:
        return ""
    out = [f"## 6. Fig. 7 -- training time against the training data size ({data['city']})\n"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    rows = []
    models = sorted({p["model"] for p in data["points"] if p["model"] in ("CA-PDBPR", "PDBPR")})
    for model, color in zip(models, (C_OURS, C_THIRD)):
        pts = sorted((p for p in data["points"] if p["model"] == model), key=lambda p: p["n_train"])
        x = np.array([p["n_train"] for p in pts], dtype=float)
        y = np.array([p["fit_seconds"] for p in pts])
        _line(axes[0], x, y, color, model)
        if len(x) >= 3:
            slope, icpt = np.polyfit(x, y, 1)
            r2 = 1 - ((y - (slope * x + icpt)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            fit_txt = f"{1000 * slope:.2f} s per 1,000 records, R² = {r2:.4f}"
        else:
            fit_txt = "n/a"
        for p in pts:
            rows.append([model, str(p["n_train"]), f"{p['fit_seconds']:.1f}",
                         f"{p.get('mean_neighbours_per_record', float('nan')):.0f}", fit_txt])
    _style(axes[0], "Reproduced (this machine, one core)", "training data size (records)", "fit time (s)")
    if len(models) > 1:
        axes[0].legend(frameon=False, fontsize=9, labelcolor=INK)
    _line(axes[1], paper.FIG7["n_train"], paper.FIG7["seconds"], C_PAPER, "paper", markers=False)
    _style(axes[1], "Paper, Fig. 7 (read off the plot)", "training data size (records)", "training time (s)")
    for ax in axes:
        ax.set_xlim(left=0); ax.set_ylim(bottom=0)
        ax.ticklabel_format(style="plain")
    fig.tight_layout()
    out.append(f"![training time]({_save(fig, 'fig7_training_time.png')})\n")
    out.append(_table(["Model", "training records", "fit time (s)",
                       "neighbours of the acting user (mean per record)", "linear fit"], rows))
    out.append(f"Environment: {data['environment']['machine']}, {data['environment']['cpus']} logical CPUs; "
               "the kernel uses one core.\n")
    return "\n".join(out) + "\n"


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    parts = ["# CA-PDBPR reproduction -- results next to the paper's\n",
             "Generated by `python -m experiments.make_report` from the JSON files in this folder.  "
             "Interpretation and the list of implementation choices are in `../README.md`.\n",
             section_summary(), section_datasets(), section_table5(),
             _sweep_section("fig4_epsilon.json", paper.FIG4, "3.",
                            "Fig. 4 -- effect of the similarity threshold ε (Solna)",
                            "neighbour similarity threshold ε", "fig4_epsilon.png"),
             _sweep_section("fig5_n_pref.json", paper.FIG5, "4.",
                            "Fig. 5 -- effect of the number of preferred categories l (Solna)",
                            "number of preferred categories l", "fig5_n_pref.png"),
             section_convergence("fig6_convergence.json", "5.", "fig6_convergence.png"),
             section_training_time()]
    path = os.path.join(RESULTS_DIR, "REPORT.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(p for p in parts if p))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
