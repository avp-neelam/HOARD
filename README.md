# HOARD: Hold Off And Route Downstream

Code and results for **How to Pretrain Your GNN: Keep the Experts Ready, Let the Task Decide**.

![Teaser Image](teaser.png)

How should a graph neural network be pretrained when its downstream task is not known yet? What transfers is mainly the *kind of
problem* a model has learned, not the graphs it has seen. HOARD therefore pretrains one small expert per kind of problem and lets
the target's own labels decide which to use.

1. **Hold off.** Pretrain three GraphSAGE encoders on synthetic graphs whose labels depend on a node's features (F), on its
   neighborhood (N), or on the contrast between the two (C).
2. **Route downstream.** Given a target graph with a few labels, either
   - **Pick**: fine-tune each expert and keep the one with the best validation score (recommended), or
   - **Gate**: fine-tune all three together, with mixing weights fitted on the validation labels.

## Main results

Held-out differences in points at 10% labels: 400 synthetic tasks, and the mean of 8 real test datasets.
Intervals are 97.5% for the generalist and rule rows, and 95% for scratch.

| Pick minus | Synthetic | Real mean |
|---|---|---|
| Generalist, same total pretraining steps | +1.88 [1.67, 2.11] | +1.03 [0.76, 1.35] |
| Generalist, one expert's steps | +1.30 [1.09, 1.52] | +0.96 [0.67, 1.30] |
| Fixed selection rule | +0.39 [0.20, 0.59] | +0.47 [0.21, 0.80] |
| Training from scratch | +1.96 [1.68, 2.24] | +0.55 [0.37, 0.74] |

The hypotheses were pre-registered ([docs/PREREG.md](docs/PREREG.md)), and two predictions failed:

- **H3**: Gate does not beat Pick at 1% labels on real data (−0.15 [−0.40, 0.10]).
- **A4c**: we predicted that synthetic teacher labels would still transfer better than real labels once both are equally difficult. The test came out the other
  way (−0.40 [−0.62, −0.17]). That test compares one fixed expert with the best of eight checkpoints on test data. With the same choice on both sides (post hoc),
  teacher labels lead by 0.3 to 0.7 points after matching, against 2.1 to 2.6 before, and mostly on one dataset (actor). Most of the gap is difficulty.

**Cheaper ways to choose (exploratory).** Transferability scores rank the frozen experts, so only one is fine-tuned. LogME beats Pick on synthetic tasks (+0.40 [0.29, 0.51])
but trails it on real data (−0.22 [−0.33, −0.12]); a linear probe scored on validation is ahead by +0.18 [0.08, 0.27] and level (−0.06 [−0.15, 0.03]). Both beat the fixed rule and
both generalists in both domains.

**Eight new real datasets.** A later test, frozen before any model was run on these datasets ([amendment 7](docs/PREREG.md)): cora, dblp, amazon-computers, coauthor-physics, github, squirrel,
chameleon and artnet-exp. Mean differences at 10% labels, with 98.75% intervals:

| Question | Difference | Outcome |
|---|---|---|
| F1: Pick beats both generalists (same total steps; one expert's steps) | +0.82 [0.65, 0.99]; +0.59 [0.45, 0.74] | holds |
| F2: Pick beats the fixed rule | +0.35 [0.15, 0.55] | holds; the lead comes from artnet-exp and squirrel and is not clear with fewer labels |
| F3: adding scratch to Pick's candidates beats Pick, and beats scratch | +0.09 [−0.06, 0.25]; +0.68 [0.48, 0.88] | **fails** (both were needed) |
| F4: the linear probe is within 0.25 points of Pick | −0.02 [−0.13, 0.07] | holds |

The probe is therefore a good choice where fine-tuning all three experts is too expensive.

**GraphPFN (A5).** Continuing GraphPFN on matched problems beats its own prior by +0.89 and mismatched problems by +0.23 in the pre-registered run (mean of two
targets). Over five training seeds (exploratory) the differences are +0.63 [0.21, 1.05] and +0.26 [0.10, 0.42]. Matching itself helps on amazon-photo only: on
lastfm-asia matched and mismatched problems tie (+0.09 [−0.25, 0.43]).

Gains over training from scratch on real graphs are uneven: Pick is below scratch on citeseer and amazon-photo, and among the new datasets on chameleon, github and coauthor-physics.

None of our models was trained or evaluated on the test datasets before the plan was frozen. One of them, tolokers, had been looked at earlier in the
project (simple label probes, and a loading check with the released GraphPFN). Leaving it out changes no verdict, but Pick's gain over scratch on real
data falls to +0.26 [0.09, 0.43].

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash scripts/smoke_test.sh    # the whole pipeline in miniature, on CPU, in a few minutes
bash scripts/04_analyze.sh    # the paper's tests, tables and figures from the released results, about a minute
```

`04_analyze.sh` needs no GPU, data or checkpoints. It writes the tests to `outputs/tests/` and the tables (LaTeX rows) and figures (PDF) to
`outputs/tables/` and `outputs/figures/`.

## Reproducing the experiments

Run the scripts from the repository root. Each one lists its options at the top.

| Step | Command | Gives |
|---|---|---|
| Data | `scripts/01_data.sh corpus`, then `releases` | 5,500 synthetic graphs; lastfm-asia and facebook |
| Pretraining | `scripts/02_pretrain.sh hoard` | 3 experts and 2 generalists, 3 seeds each |
| **Primary tests, H1–H3** | `scripts/03_evaluate.sh synth`, then `real` | Pick and Gate against all comparators |
| 5% labels, gate weights (exploratory) | `scripts/03_evaluate.sh budget5`, `curves`, `frozen` | |
| LogME, H-score, linear probe (exploratory) | `scripts/03_evaluate.sh scores` | CPU, minutes |
| Later test on eight new datasets | `scripts/01_data.sh fresh`, `scripts/03_evaluate.sh fresh` | a few GPU-hours |
| Problem against graph family, A1 | `scripts/02_pretrain.sh factorial`, `scripts/03_evaluate.sh factorial` | |
| Matched against mismatched experts, A2–A3 | `scripts/02_pretrain.sh controls`, `scripts/03_evaluate.sh experts` | |
| Relabeled real subgraphs, A4 | `scripts/01_data.sh relabel`, `scripts/03_evaluate.sh relabel` | |
| Four more kinds of labels (development) | `newlabels` in `scripts/01_data.sh`, `02_pretrain.sh`, `03_evaluate.sh` | |
| GraphPFN continuation, A5 | `scripts/05_graphpfn.sh setup`, `train`, `evaluate` | needs a large GPU and two environments; `SEED=1` to `4` for the other training seeds |

- **Parallel runs.** `SHARDS=8` splits an evaluation into 8 processes. Adding `SHARD=3` runs only that part, for one job per part on a cluster.
- **Restarting.** Finished work is skipped when a script is started again.
- **Outputs.** New evaluations go to `rerun/`, so they never mix with the released files in `results/`. Test them with
  `IN=rerun/transfer_eval bash scripts/04_analyze.sh`; the A5 test, the post hoc checks, the transferability scores and the tables and figures still use the released files.
- **Exactness.** The corpus is deterministic. Training on a GPU is not, so expect small differences in scores.
- **Test datasets.** The loaders refuse the 8 test datasets unless `FINAL_EVAL=1` is set, and the 8 new ones unless `FRESH_EVAL=1` is, which kept them out of development. The scripts set it where needed.

The paper's runs used Python 3.11, PyTorch 2.4.0 and CUDA 12.1 ([environment.yml](environment.yml), exact versions in
[env/lock-main.yml](env/lock-main.yml)). GraphPFN's training step uses [env/pretrain.yml](env/pretrain.yml).

## Repository

```
hoard/            data and splits, graph generators, teachers, encoders and gate, pretraining objectives
experiments/      build data, pretrain, evaluate, analyze (one program per step; see the docstrings)
scripts/          the exact commands behind the paper's results
docs/             the pre-registration with its amendments, and its earlier revisions
results/
  transfer_eval/      every evaluation run, one row per model, task, label budget and split (compressed CSV)
  transfer_analysis/  outcomes of the tests
  graphpfn_eval/      GraphPFN scores per split
  target_profiles*/   label profiles of the real datasets (the rule that chose the A5 targets)
third_party/      GraphPFN's training code, unmodified
```

Names in the code and result files:

| Paper | Code |
|---|---|
| Feature, neighborhood, contrast expert | `sup-F`, `sup-N`, `sup-C` |
| Pick | `val-select` |
| Gate | `mix-val` |
| Generalist, one expert's steps / same total steps | `sup-all` / `sup-all-x3` |
| Fixed rule, random-label control | `rule`, `random` |
| MLP teachers / tree teachers / mixed problems | `F0 N0 C0` / `Ft Nt Ct` / `FN NC` |
| Difficulty-matched labels, real labels | `Fd Nd Cd`, `R` |

## Data and licenses

This repository's code is released under the MIT license ([LICENSE](LICENSE)). `third_party/graphpfn_paper` keeps its own licenses
(Apache 2.0 and those of its components; see its `NOTICE` and `LICENSES/`). Real datasets are not redistributed. They are downloaded from
PyTorch Geometric's sources, [Stanford SNAP](https://snap.stanford.edu/data/) (lastfm-asia, github), the
[UCI repository](https://archive.ics.uci.edu/dataset/527) (facebook, CC BY 4.0), the [heterophilous graphs repository](https://github.com/yandex-research/heterophilous-graphs)
(squirrel, chameleon) and [GraphLand](https://zenodo.org/records/16895532) (artnet-exp).
