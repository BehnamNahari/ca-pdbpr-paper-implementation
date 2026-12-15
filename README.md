# CA-PDBPR: paper implementation

This repository implements the CA-PDBPR point-of-interest (POI) recommendation
method from:

> Qinyun Gao, Shenbao Yu, Bilian Chen, and Langcai Cao. “CA-PDBPR:
> category-aware privacy preserving POI recommendation using decentralized
> Bayesian personalized ranking.” *Applied Intelligence*, 54 (2024),
> 5216–5234. https://doi.org/10.1007/s10489-024-05426-w

The publisher-hosted PDF and the authors' dataset checkout are local reference
assets and are excluded from GitHub by `.gitignore`. The implementation uses
the released five-city train/test datasets and includes CA-PDBPR, its PDBPR
ablation, the reported evaluation metrics, and scripts for the paper's tables
and figures.

## Scope

This is a focused paper implementation. The project does **not** provide a
framework for adding arbitrary recommenders, writing new comparison models, or
testing custom decentralized methods. The executable model choices are
CA-PDBPR and the paper's PDBPR ablation only.

Here, PDBPR means the paper's single-pair decentralized ablation; it is not the
centralized BPR comparison model.

The comparison models BPR, DMF, PDMFRec, and USST discussed in Section 7 of the
paper are **not implemented here**. Their published Table 5 values are retained
as reference data; the project does not claim to reproduce their training
pipelines.

## What is implemented

| Paper component | Implementation |
|---|---|
| Five processed Foursquare city datasets and the per-user train/test split (Section 7.1.1) | Dataset loader and checks against Table 4 |
| User category vectors and cosine-based user neighbourhoods (Eq. 4) | Category visit matrix, cosine similarity, and thresholding |
| Preferred POI categories and category preference scores (Eq. 5) | TF-IDF category scores and top-`l` selection |
| Category-aware two-pair ranking objective and SGD (Eqs. 6–7) | CA-PDBPR training loop |
| Neighbour gradient sharing (Eqs. 8–9) and Algorithm 1 | Per-user item factors/biases and weighted gradient updates |
| Secret-sharing cosine procedure (Algorithm 2) | Numerical simulation; checked against plain cosine similarity |
| PDBPR ablation (Section 7.3) | Single-pair training option |
| Table 5 metrics and parameter/convergence/time experiments (Sections 7.1–7.4) | `experiments/` runners and report generator |

### Is this one-to-one with the paper?

**No—not in every detail.** The core model and its main experiments follow the
paper, but some details are underspecified or cannot be reproduced literally.
In particular:

* **Shared-gradient regularization:** The default `share_reg="receiver"`
  applies each receiving user's own L2 regularization to its item parameters.
  A literal reading of Eqs. (6) and (8) sends the sender's L2 term to
  neighbours. The implementation documents and tests this literal option as
  `share_reg="sender"`, but experiments found it unstable on thresholded
  neighbourhood matrices and inconsistent with the paper's reported
  convergence. The default therefore is a documented implementation choice,
  not an exact reproduction of that equation.
* **Privacy/deployment:** The code simulates the users and gradient exchanges
  in one Python process. Algorithm 2 is implemented and numerically tested, but
  the repository is not a deployed multi-device system and does not provide
  network transport or an end-to-end privacy guarantee.
* **Unspecified details:** The paper does not fully specify parameter
  initialization, tie handling, or several sampling edge cases. Current
  decisions are summarized below and in `capdbpr/model.py`.
* **Dataset count:** The released Atlanta split contains 25,166 records, while
  Table 4 reports 25,167. The implementation uses the released data.
* **Baseline coverage:** Published comparison values are available for
  reference, but only CA-PDBPR and PDBPR can be executed in this repository.
  Metric differences (especially MAP/MRR cutoffs) and these scope limits mean
  results should be described as a reproduction/implementation, not a
  bit-for-bit replication.

## Repository layout

```text
capdbpr/
  data.py                 Load the released city splits and build data structures
  similarity.py           Category similarity, preferred categories, Algorithm 2
  model.py                CA-PDBPR/PDBPR model and training loop
  metrics.py              Top-N evaluation and ranking losses
  base.py                 Internal model interface
experiments/
  models.py               Paper hyperparameters and CA-PDBPR/PDBPR factories
  paper_results.py        Transcribed Table 4/5 and approximate figure values
  run_table5.py           Table 5 and Section 7.3 ablation
  run_param_sweep.py      Figures 4 and 5
  run_convergence.py      Figure 6
  run_training_time.py    Figure 7
  make_report.py          Build results/REPORT.md and figures from JSON outputs
tests/
  test_sanity.py          Dataset, similarity, gradient, and metric checks
upstream/CA-PDBPR/data/   Released train/test files for the five cities
results/                  Experiment JSON files, logs, report, and plots
run_all.sh                Bash entry point for the paper experiments
requirements.txt          Python dependencies
.gitignore                Excludes local data, caches, and generated outputs
```

## Requirements and installation

Python 3.10 or later is recommended. Install the dependencies in a virtual
environment from the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The five dataset directories should be under
`upstream\CA-PDBPR\data\`. Download the authors' dataset repository:

```powershell
git clone --depth 1 https://github.com/gaoqinyun/CA-PDBPR.git upstream\CA-PDBPR
```

The loader expects the authors' `*-train` and `*-test` files without headers.
The source directory is spelled `San Franciso` in the released data; the loader
maps it to the canonical name `SanFrancisco`.

## Run

Run commands from the repository root. Start with the focused correctness
checks:

```powershell
.\.venv\Scripts\python.exe -m tests.test_sanity
```

Run individual paper experiments:

```powershell
# Table 5 on the five cities, including the PDBPR ablation
.\.venv\Scripts\python.exe -m experiments.run_table5

# Figure 4: neighbour similarity threshold epsilon
.\.venv\Scripts\python.exe -m experiments.run_param_sweep --preset fig4

# Figure 5: number of preferred categories l
.\.venv\Scripts\python.exe -m experiments.run_param_sweep --preset fig5

# Figure 6 (the city is not identified in the paper; San Francisco is used)
.\.venv\Scripts\python.exe -m experiments.run_convergence

# Figure 7: training time vs. number of training records
.\.venv\Scripts\python.exe -m experiments.run_training_time

# Generate the markdown report and plots from available result JSON files
.\.venv\Scripts\python.exe -m experiments.make_report
```

For a quick smoke test, restrict Table 5 to one city, one seed, and a short
training run:

```powershell
.\.venv\Scripts\python.exe -m experiments.run_table5 --cities Solna --seeds 0 --set epochs=5
```

The full batch script runs all paper experiments and requires Bash (for
example, Git Bash on Windows). From Git Bash:

```bash
bash run_all.sh
```

The San Francisco model stores per-user item factors and may require several
gigabytes of memory. Use the individual commands above to run only the
experiments needed.

## Data, training, and evaluation

The loader reads user, POI, category, and visit-count fields from the supplied
splits and converts user/POI identifiers to zero-based indices. It preserves
the released 90/10 per-user train/test split. Training uses the training split;
ranking metrics remove training POIs before scoring the held-out test POIs.

The default paper hyperparameters are `k=10`, `T=100`, learning rate `0.05`,
`alpha_u=alpha_v=beta_v=0.1`, similarity threshold `epsilon=0.5`, and `l=5`.
They are defined in `experiments/models.py`. `--set name=value` is available
for the paper experiments' parameter sweeps and short smoke tests.

`tests.test_sanity` checks the dataset statistics against Table 4, compares
Algorithm 2 with plain cosine similarity, validates the SGD update numerically
against the objective gradient, and tests metrics on known rankings.

## Reproduction notes

The paper does not specify every implementation detail. This project uses:

* Training visit counts to build category vectors and category preference
  scores.
* The top `l` categories among the categories a user has visited.
* No self-neighbour in the exchange neighbourhood.
* A single-pair fallback when a user has no eligible preferred or
  non-preferred unvisited POIs.
* A small tolerance when thresholding cosine similarities at `epsilon`.
* Normal initialization with standard deviation `0.01`; the paper does not
  report its initialization.
* San Francisco for Figures 6 and 7. Figure 6's city is not stated; San
  Francisco is inferred from the plotted loss/data sizes.
* Standard MAP/MRR calculations. The paper does not specify their cutoff and
  its reported MAP values are not directly comparable to the standard
  definition used here.

These are reproduction assumptions, not claims that the paper specifies these
choices. The generated report in `results\REPORT.md` compares the implemented models
against the paper values transcribed in `experiments/paper_results.py`.
Generated reports, plots, JSON results, downloaded data, and the local paper
PDF remain on disk but are excluded from GitHub; rerun the experiments to
recreate outputs.
