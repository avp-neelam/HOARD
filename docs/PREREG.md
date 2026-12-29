# Pre-registration: what makes synthetic graph pretraining transfer?

> **Note on this copy.** The project had a different name while this plan was written. In this repository's copies of the plan, the
> old name was removed and file paths were updated to the released code (`hoard/`). Nothing else was changed. Some development-only
> scripts, documents and result folders that the plan mentions are not part of the release.

**Status: FROZEN, revision 6 (2026-12-27). Approved by the advisor with changes, all included here. No held-out result existed at the freeze.**
After freezing, changes are allowed only as dated amendments at the bottom, each saying what changed, why, and what
results had been seen. Revision 5 (Dec 27): `docs/PREREG_r5_2026-12-27.md`; revision 4 (Dec 13): `docs/PREREG_r4_2026-12-13.md`; revision 3 (Dec 12): `docs/PREREG_r3_2026-12-12.md`; revision 2 (Dec 9): `docs/PREREG_r2_2026-12-09.md`; revision 1 (Dec 8): `docs/PREREG_r1_2026-12-08.md`.

**Why revision 3.** The paper draft was revised (Dec 12) around a decomposition of a node-classification task into a
graph distribution 𝒫, an information source V and a decision function T, y = T(V(G, X)) with (G, X) ∼ 𝒫. Revision 3
states one hypothesis per finding of that draft, adds the experiments it needs (factorial from random init,
difficulty-matched relabeling, targeted GraphPFN continuation on pre-registered targets), and moves checkpoint selection
(revision 2's P3) to secondary. Everything listed under "Seen before freezing" is dev-split only.

**Why revision 4 (advisor, Dec 13).** The two GraphPFN dev cases split 1 of 2: the target rule worked on wiki-cs and
failed on roman-empire, where every teacher set built on graph information helped, the "mismatched" one included. A rule
that fixes teachers in advance is therefore a baseline, not the method. Findings 1–3 become the motivation (transfer
depends on the learning problem, not the graphs, and the matched specialist beats the generalist), and the method is a
gate learned over the F/N/C specialists while fine-tuning on the target (H6). The H5 rule stays primary as written;
the variant without the feature-only teacher is a secondary analysis (S6), added after seeing the two dev cases.

**Why revision 5 (Dec 27).** The primary gate of H6 changes from `mix-learn` (gate trained on the training labels) to
`mix-val` (gate trained on the validation labels), and picking the specialist with the best validation score
(`val-select`) is added as a reported baseline. Both choices were made after seeing the dev results listed under "Seen
before freezing", where val-select beats mix-val on synthetic dev tasks at 10% labels. Tests (a) and (b) are unchanged.

**Why revision 6 (advisor sign-off, Dec 27).** (1) The paper's claim is now: pretrain one expert per kind of problem
(feature, neighborhood, contrast), keep them all, and let the target task decide which to use. "The gate beats the rule"
is dropped as a success test. The primary hypotheses are the new **H1–H3** below, on *task-driven choice*, which is
either best-validation picking or the gate. (2) All arms must see the same labeled nodes. (3) Real test datasets: the
average is tested, each is reported. (4) The GraphPFN continuation stays as written. (5) The paper falls back to an
analysis paper only if H1 fails. **Renaming:** the earlier hypotheses H1–H5 are now A1–A5, unchanged in content; H6 is
replaced by H1–H3. Files and code written before this revision, and the revision notes above, use the old names. The
details the advisor left open (two arms, two generalists, two domains, interval levels) were set after seeing the dev results
below, on which all three hypotheses hold.

## Question

**Primary:** when experts pretrained on different kinds of problem are all available, does letting the target task choose
among them beat a single generalist and a fixed rule? **Behind it:**

Which property of a synthetic node-classification task makes pretraining on it transfer: the graph distribution, the
information source the labels depend on, or the decision function that maps that information to labels? And where, in
those terms, is the gap between synthetic and real tasks?

## Data (frozen)

- **Corpus:** `data/corpus_v1` (5,500 graphs, 4,000 pretrain / 500 dev / 1,000 eval, split before labeling) and its
  label extensions built from the same graphs: `corpus_v2` (S/L/H/M teachers), `corpus_v4` (θ-interpolation, keys
  Z0–Z6; the eval split is extended with the same code and seeds after the freeze).
- **Real-subgraph relabeling:** `data/semireal_v1` (125 subgraphs of the 5 dev graphs, F0/N0/C0 + real labels R) and
  `data/semireal_v4` (the same subgraphs, difficulty-matched labels Fd/Nd/Cd + R; `experiments/build_semireal_matched.py`).
  The confirmatory versions are built after the freeze, with the same code, from the 8 test datasets (25 subgraphs each); the only edit is the list of allowed datasets, which the
  builders now restrict to the dev graphs.
- **Development real graphs** (used freely): amazon-ratings, pubmed, questions, wiki-cs, roman-empire.
- **Test real graphs** (untouched until the final evaluation; `load_real` refuses them without `FINAL_EVAL=1`):
  tolokers, minesweeper, facebook, lastfm-asia, amazon-photo, coauthor-cs, citeseer, actor.

## Fixed settings (no tuning on eval or test data)

- Encoder: residual GraphSAGE, 3 layers, 128 hidden; replication backbone GCN (closed-neighborhood mean, no root path).
- Pretraining: supervised cross-entropy, one head per pretraining graph, 5,000 steps × 32 graphs, AdamW lr 1e-3,
  3 seeds per checkpoint, end-of-pretraining checkpoint. Checkpoints: specialists sup-F, sup-N, sup-C; generalist
  sup-all; random-label control; contrastive; masked-feature; factorial checkpoints sup-{F,N,C} × {community (sbm, hsbm),
  hub/spatial (pa, geo)} from random initialization (run `expF`).
- Adaptation: new linear head, fine-tuned (AdamW lr 1e-3, weight decay 5e-4, ≤ 200 epochs, early stopping on
  validation, patience 40) — primary; frozen encoder + linear probe — reported.
- Budgets: 1%, 5%, 10%, 20% of nodes labeled and full supervision (50/25/25). **Primary budget: 10%.**
- Synthetic eval: 50 eval graphs per teacher key × 2 split seeds (factorial: 100 per key over the four families).
- GraphPFN: released GraphPFN-1.3 checkpoint; continuations of 200 steps × 160 graphs with GraphPFN's own recipe;
  arms generic (GraphPFN's prior), matched and mismatched (GraphPFN's prior mixed 50/50 with transfer-study teacher
  episodes, `hoard/graphpfn_bridge.py:mechanism_dataset`); evaluation with GraphPFN's in-context protocol, 10 splits.

## Metrics

- Gain over training from scratch: fine-tuned test accuracy (average precision for binary tasks) of a checkpoint minus
  the same encoder trained from scratch on the same split, in points, averaged over pretraining seeds.
- The three gains of the draft (Eq. 5), with m the specialist whose view matches the view that generated the task:
  Γ_trans = S(m) − S(scratch); Γ_align = S(m) − mean over mismatched specialists; Γ_spec = S(m) − S(sup-all).
- Uncertainty: 95% bootstrap intervals over graphs (synthetic and relabeled tasks; splits and seeds nested within
  graphs), over splits within dataset for real graphs.

## Hypotheses

### Primary: let the task decide (H1–H3)

**Arms.** val-select, mix-val and the rule use the same sup-F/N/C checkpoints. Comparisons are paired on split and pretraining seed
(scratch has no pretraining seed).
- `val-select`, best-validation picking: fine-tune sup-F, sup-N and sup-C separately, keep the one with the highest
  validation score (ties averaged).
- `mix-val`, the gate: the three encoders as experts, combined by one softmax weight per expert (initialized uniform).
  While fine-tuning, steps alternate: experts and linear head on the training labels, gate on the validation labels
  (`hoard/models.MixEncoder`, gate logits scaled ×30, otherwise the `ft` protocol).
- *Task-driven choice* means either of these two arms.
- Generalist: sup-all, in two versions: 15,000 steps (`sup-all-x3`, the experts' total pretraining compute) and 5,000
  steps (the stronger of the two on dev). An arm beats the generalist only if it beats both.
- Rule: the one of sup-F/N/C with the highest out-of-bag profile prof_F/N/C.

**Same labeled nodes for every arm.** For each task, budget and split seed, one call to `few_label_split` fixes the
training and validation nodes and every arm gets exactly those: as many validation as training nodes. Every arm
trains on the training labels and early-stops on the validation labels. val-select also uses the validation labels to pick, and
mix-val also uses them to fit its three gate logits. The rule's profile reads training labels only. No arm gets a node
another arm doesn't. The paper states this.

**Tasks.** Synthetic: held-out eval graphs, all eight teacher keys (F0 N0 C0 Ft Nt Ct FN NC), 50 graphs per key × 2
splits. Real: the 8 test datasets, 10 splits each; the *average* over datasets is tested and every dataset is reported.

- **H1, task-driven choice beats the generalist** (10% labels). At least one arm has intervals above 0 against both
  generalists, on the synthetic tasks and on the real average.
- **H2, task-driven choice beats the rule** (10% labels). At least one arm has intervals above 0 against the rule, on the
  synthetic tasks and on the real average.
- **H3, the gate beats best-validation picking with few labels** (1% labels). mix-val minus val-select has intervals above
  0 on the synthetic tasks and on the real average.

**Intervals.** Bootstrap with 10,000 resamples and a fixed seed per comparison (`experiments/analyze_confirm.py`, which also prints
the verdicts). Synthetic: over graphs. Real: over splits within each dataset, then averaged over datasets, so the result speaks
for these 8 datasets and not for a population of datasets. H1 and H2 give two arms a chance each, so they use 97.5% intervals per arm
(Bonferroni); H3 uses 95%. If a hypothesis holds in one domain only, it counts as not supported, and both
domains are reported.

**Reported, not tested:** both arms minus scratch, the uniform average (`mix-avg`), the gate trained on training labels
(`mix-learn`), the per-node gate and the oracle specialist (best of the three on test accuracy, an upper bound); each arm
separately at both budgets; the number of datasets ahead (difference above 0) and clearly ahead (95% interval above 0); and
the gate weights on every real dataset, as a readout of what each target needs.

### Analysis hypotheses (A1–A5, the findings behind the method; 10% labels, fine-tuned, on held-out data)

- **A1, information source over graph family (Finding 1).** With the factorial checkpoints on held-out F/N/C tasks
  (MLP teachers) of sbm/hsbm/pa/geo graphs: the view effect ΔV (matched minus mismatched view, averaged over graph
  families) exceeds the graph-family effect Δ𝒫 (matched minus mismatched family, averaged over views); supported if
  the interval of ΔV − Δ𝒫 lies above 0. Key comparison, reported with it: matched view on the other family minus
  mismatched view on the matching family. Secondary: Δ𝒫 equivalent to 0 within ±1 point; the interaction.
- **A2, alignment (Finding 2a).** Γ_align > 0 with interval above 0 for at least 2 of the 3 views, on held-out MLP-teacher
  tasks; and the matched specialist beats the random-label control on the same 2 views.
- **A3, decision-function shift (Finding 2b).** Γ_align under the held-out tree teachers is smaller than under MLP
  teachers: the interval of Γ_align(MLP) − Γ_align(tree), pooled over the 3 views, lies above 0. Reported with it, not
  tested: Γ_trans of every checkpoint under tree teachers at 1% and 10% (the draft's "all of them lose to scratch").
- **A4, the gap is in the labels (Finding 3).** On subgraphs of the test datasets: (a) under F/N/C teacher labels the
  matched specialist's Γ_trans has interval above 0; (b) under the subgraphs' real labels no checkpoint's gain over
  scratch has interval above +0.5; (c) **at matched difficulty**: under the difficulty-matched labels Fd/Nd/Cd, the
  matched specialist's gain minus the best checkpoint's gain on the same subgraphs' real labels has interval above 0.
  (c) is computed on subgraph–view pairs whose matching succeeded (`matched: true`); all pairs are also reported.
- **A5, targeted GraphPFN continuation (Finding 4).** On the pre-registered targets (rule below), in-context accuracy
  of the matched continuation minus the generic one, averaged over targets with 10 splits each, has interval above 0;
  and matched beats mismatched. Reported per target as well. On the dev split this rule held on 1 of 2 cases (below).

**Target rule for A5** (`experiments/target_profile.py`, frozen code). Using only training and validation labels of the
standard 10% splits (seeds 0–4), the profile s = (s_F, s_N, s_C, s_S) is the normalized gain of an ExtraTrees classifier
(100 trees, min_samples_leaf 2) fitted on training nodes and scored on validation nodes, on the views F = X,
N = [ÂX, Â²X], C = X − ÂX, S = structural descriptors; h is the class-adjusted homophily over training–training edges.
A test dataset is eligible if max(s) − min(s) ≥ 0.10 and max(s) ≥ 0.10. Matched teachers: the views with
s ≥ max(s) − 0.05, plus H if h < 0.1 or L if h > 0.4. Mismatched teachers: the views with s ≤ min(s) + 0.05 (excluding
matched ones), plus L if h < 0.1 or H if h > 0.4. Targets: the two eligible test datasets with the largest spread
(ties alphabetical). Profiles of the test datasets are computed once, after the freeze and before any model is run on
them; the decision is recorded as an amendment with its date. If fewer than two are eligible, A5 is tested on those
that are, and on none if none are. Development cases (not confirmatory): roman-empire (matched F:C:H, mismatched S:L)
and wiki-cs (matched N:L, mismatched C:H), from the same rule on the dev graphs.

Secondary (reported whatever the outcome):
- **S1, pretraining vs scratch** per checkpoint, budget and adaptation, and against the built baselines (MLP,
  gradient-boosted trees on graph signals, target-only SSL, tuned GraphSAGE).
- **S2, θ-interpolation.** Along Z_θ = cos θ X + sin θ ÂX (7 angles in [−π/4, π/2], one teacher per graph across θ,
  difficulty matched per θ): the gain of sup-C, sup-F and sup-N over scratch as functions of θ; we expect sup-C to lead at
  θ = −π/4, sup-F near 0 and sup-N at π/2, and report where they cross.
- **S3, GCN replication** of A2 and A3 with the GCN backbone.
- **S4, real-like teachers** (S, L, H, M) and selection of a checkpoint per real graph by validation from all
  checkpoints (revision 2's P3 and the dev result of +0.6 points at 10%): reported on the test datasets.
- **S5, label count.** Results against the absolute number of labeled nodes as well as the percentage.
- **S6, target rule without the feature-only teacher (added after seeing the two dev cases).** A5 repeated with the
  F teacher removed from both teacher sets (targets re-chosen by the same eligibility and spread rule on the remaining
  views). Motivated by roman-empire: the only teacher set that did not help it was the one containing F, whose labels
  ignore the graph. Even so, on roman-empire it gives C:H, which ties the mismatched set (−0.31 ± 0.22), so it is not
  expected to rescue matched > mismatched.
- **S7, per-node gate** (`mix-node`: softmax weights per node from the concatenated expert embeddings) against mix-val.
- **S8, the mixture at 1% labels** and on the 5 real dev graphs (engineering check, reported).

## Decision for the paper (once the held-out results are in)

- H1 holds → the method paper: keep the experts ready, let the task decide.
- H1 fails → the analysis paper (A1–A5) alone. This is the only trigger for the fallback.
- H2 or H3 fails → still the method paper, without that claim, and it says so.
- A2 fails → the paper doesn't claim that matched experts beat mismatched ones, whatever H1 shows.
- A1–A5 are reported as supported or not as they come out; the abstract states only what holds.

## Seen before freezing (dev split only)

- Alignment (A2): Γ_align at 10% fine-tuned, MLP teachers: F +3.1 [2.5, 3.8], N +6.4 [5.5, 7.3], C +4.1 [3.6, 4.7];
  beats the random-label control by +2.6 / +5.7 / +4.6. Mismatched specialists are 1.2–2.9 points below the generalist.
- Decision-function shift (A3): Γ_align under tree teachers at 10%: F +1.7, N +5.5, C +2.5. Under tree teachers at 1%,
  every checkpoint is below scratch (−1.2 to −3.0); at 10%, sup-N (+3.3) and sup-C (+1.5) are above it.
- Graph family (A1): earlier continuations of the generalist targeted at a graph family gained nothing, while those
  targeted at a mechanism gained 1–3 points. Factorial checkpoints from random init (sup-F/N/C × community or
  hub-spatial graphs, 3 seeds; 100 dev graphs per view; `experiments/analyze_factorial.py`): at 10%, MLP teachers,
  ΔV +4.47 [4.19, 4.76], Δ𝒫 +0.11 [0.00, 0.24], ΔV − Δ𝒫 +4.35 [4.06, 4.64]; per view ΔV F +3.4, N +6.1, C +3.9 with
  Δ𝒫 between 0.0 and +0.2. Same pattern at 1% (+1.92), 100% (+3.31) and under tree teachers (+3.32 at 10%). Note: the
  "key comparison" equals ΔV − Δ𝒫 algebraically per task, so it is not an independent test.
- Relabeling (A4): on 125 dev subgraphs, matched specialists gain +3.5 to +3.8 over scratch under teacher labels; under
  real labels every checkpoint is between −1.8 and +0.2. Difficulty-matched labels (`experiments/analyze_matched.py`;
  best real-label checkpoint chosen per subgraph on test, as pre-registered, which favors the real side): on the 211
  matched subgraph–view pairs, A4c's difference is +0.51 [0.23, 0.80] at 10%, but −2.14 [−2.66, −1.61] at 1% and
  +0.85 at 100%. At 10% it is driven by roman-empire (+2.70, 28 pairs); amazon-ratings +0.45 and pubmed +0.32 have
  intervals crossing 0, questions −0.23. So most of the dev gap between teacher and real labels (about 4 points) is
  difficulty: at matched difficulty about half a point remains. Building them showed amazon-ratings real labels are near-unlearnable from scratch (normalized gain 0.015)
  while pubmed real labels are easier than clean teacher labels (only 28–64% of pubmed labelings could be matched).
- GraphPFN (A5): the earlier pilot (GraphPFN prior mixed with our earlier generators, 1,000 steps) gained +3.55 on
  roman-empire and +0.16 on average on the other four dev graphs. Dev cases of the rule (200 steps per arm, 10 splits,
  accuracy %, paired difference ± SE): **wiki-cs holds** — matched N:L 82.14 vs mismatched C:H 81.32 (+0.82 ± 0.08,
  10/10 splits) and generic 81.61 (+0.53 ± 0.10); **roman-empire fails** — matched F:C:H 67.56 vs generic 67.64
  (−0.08 ± 0.17) and mismatched S:L 69.09. On roman-empire every teacher set without F helps (+1.1 to +1.6 over generic:
  C:H 68.79, N:L 69.23, S:L 69.09). **1 of 2 dev cases.**
- θ-interpolation (S2), 100 dev graphs, 10%: the best checkpoint follows θ — sup-C +2.82 [2.41, 3.25] at −π/4,
  sup-F +1.24 [0.80, 1.67] at 0, sup-N +3.03 [2.65, 3.43] at π/2; the random-label control is ≤ 0 at every θ.
- Difficulty matching (A4c) coverage: matching succeeds where real labels are no easier than teacher labels —
  amazon-ratings and questions 92–100%, pubmed 28–64%, roman-empire F 92% (N 4%, C 16%), wiki-cs 0–8%.
- Task-driven choice (H1–H3), dev rehearsal of the frozen test (`experiments/analyze_confirm.py` →
  `results/transfer_analysis/confirm_dev/`; 200 synthetic graphs, 5 real datasets × 10 splits; the numbers below replace
  those of earlier revisions, whose intervals changed slightly from run to run). Difference in points with 95% interval;
  "ahead" counts datasets with a difference above 0, "clearly" those with the interval above 0:

  | labels | arm minus comparator | synthetic | real average | ahead (clearly) |
  |---|---|---|---|---|
  | 10% | val-select − generalist, equal compute | +1.73 [+1.46, +2.01] | +0.43 [+0.33, +0.51] | 4 of 5 (3) |
  | 10% | val-select − generalist, 5,000 steps | +1.25 [+0.98, +1.54] | +0.37 [+0.23, +0.52] | 5 of 5 (3) |
  | 10% | val-select − rule | +0.54 [+0.29, +0.80] | +0.19 [+0.06, +0.32] | 2 of 5 (2) |
  | 10% | val-select − scratch | +1.73 [+1.35, +2.11] | −0.05 [−0.18, +0.07] | 3 of 5 (1) |
  | 10% | mix-val − generalist, equal compute | +1.33 [+1.13, +1.53] | +0.77 [+0.67, +0.86] | 5 of 5 (5) |
  | 10% | mix-val − generalist, 5,000 steps | +0.85 [+0.67, +1.03] | +0.71 [+0.56, +0.88] | 5 of 5 (5) |
  | 10% | mix-val − rule | +0.14 [−0.10, +0.39] | +0.53 [+0.34, +0.71] | 4 of 5 (3) |
  | 10% | mix-val − scratch | +1.33 [+1.01, +1.65] | +0.29 [+0.16, +0.42] | 3 of 5 (3) |
  | 10% | mix-val − val-select | −0.40 [−0.60, −0.20] | +0.34 [+0.21, +0.47] | 4 of 5 (4) |
  | 1% | mix-val − val-select | +0.47 [+0.33, +0.61] | +0.44 [+0.18, +0.72] | 4 of 5 (3) |
  | 1% | val-select − scratch | −0.78 [−1.12, −0.44] | −0.16 [−0.57, +0.22] | 2 of 5 (1) |
  | 1% | mix-val − scratch | −0.31 [−0.62, +0.01] | +0.27 [−0.09, +0.65] | 3 of 5 (1) |

  On dev, H1 holds for both arms, H2 holds through val-select only (the gate's lead over the rule on synthetic tasks is not
  established), and H3 holds. At 10% on synthetic tasks val-select is ahead of the gate; on the real average the gate is.
- Against scratch the picture is mixed: see the table; at 10% roman-empire stays below scratch for both arms.
- Gate weights of mix-val at 10% (F / N / C): amazon-ratings 0.64 / 0.18 / 0.18; pubmed 0.53 / 0.27 / 0.20; questions 0.47 / 0.24 / 0.30; roman-empire 0.73 / 0.09 / 0.18; wiki-cs 0.23 / 0.59 / 0.19. mix-learn puts most weight on N for all five. A gate fitted on frozen
  experts is worse than mix-val on synthetic dev and dropped.
- GCN (S3): Γ_align at 10%, MLP teachers F +3.45, N +0.77, C +1.49; tree teachers F +2.37, N +1.71, C +0.65.
- Real-like teachers and per-graph selection (S4): no single checkpoint beats scratch on real dev labels; validation
  selection over all 16 checkpoints beats scratch by +0.61 [0.30, 0.92] at 10%.

## Rules

- No private split or preprocessing code: everything goes through `hoard/data.py`.
- Validation and test labels are never used to build a labeling, a profile or a target decision, except that the A5
  profile is scored on validation labels, and mix-val's gate and val-select use validation labels, as stated above. Test labels are used only in the final evaluation.
- Engineering checks use the dev split and dev real graphs only.

## Amendments

**Amendment 1 (2026-12-27): source of lastfm-asia.** *What changed:* lastfm-asia is loaded from the original release at
Stanford SNAP (`lastfm_asia.zip`, sha256 51acb78a…1d47) instead of PyTorch Geometric's file. Same users, follower edges and country
labels (7,624 nodes, 27,806 edges, 18 classes, equal to SNAP's published counts). The features differ: SNAP has the original 7,842
binary artist indicators, where PyG served a 128-dimensional reduction. They go through the same `featurize` step
(standardize, PCA) as every other dataset. *Why:* PyG's only host, graphmining.ai, no longer exists. *Results seen
at the time:* none. The other held-out runs had been launched, and no output had been opened. *Then open:* facebook had the
same problem; see amendment 2.

**Amendment 2 (2026-12-27): source of facebook.** *What changed:* facebook is loaded from the authors' own deposit at the UCI
repository (dataset 527, CC BY 4.0, `facebook_large.zip`, sha256 fa2f5c4b…e0d8) instead of PyTorch Geometric's file. Same pages,
links and page types (22,470 nodes, 171,002 edges including 179 self-loops, 4 classes, equal to the published counts). Features are the original 4,714 binary
indicators, where PyG served a 128-dimensional reduction; they go through the same `featurize` step as every other dataset, and self-loops
and duplicate edges are dropped as for every other dataset. *Why:* PyG's only host is gone, and SNAP lists its own copy as "Not available" without a reason; the paper will name the source.
*Results seen at the time:* none. Other held-out runs had finished, and only job states and row counts had been read.

**Amendment 3 (2026-12-27): A5 targets, and how the A4 and A5 confirmatory runs are set up.** Written after the H1–H3 results were
opened, and before any A4 or A5 confirmatory model was trained or run.
- *A5 targets, from the frozen rule:* **amazon-photo** (profile F 0.80, N 0.90, C 0.30, S 0.74; adjusted homophily 0.79; spread 0.60):
  matched N:L, mismatched C:H. **lastfm-asia** (F 0.44, N 0.73, C 0.23, S 0.71; homophily 0.86; spread 0.50): matched N:S:L, mismatched C:H.
  Other eligible datasets: citeseer 0.47, facebook 0.34, coauthor-cs 0.28, actor 0.16. Not eligible: tolokers, minesweeper. All eight
  profiles are in `results/target_profiles_test/`. S6 (rule without F) picks the same targets and teachers, so it coincides with A5.
- *Deviation in order:* the plan computes these profiles before any model is run on the test datasets. They were computed after the
  H1–H3 runs, whose results had been seen. The rule's code is unchanged since the freeze, is deterministic and leaves no choice, so
  the targets are the ones it would have given before.
- *Generic arm:* the 200-step generic continuation trained on 2026-12-12 is reused. It has no target, and the recipe is identical.
- *Features for GraphPFN:* standard scaling, then PCA to 64 dimensions on both targets (745 and 7,842 raw features), the setting
  GraphPFN's paper uses for its two highest-dimensional datasets. The same for every arm. Splits and seeds as in the dev cases (10 splits, 10/10/80).
- *A4 builders:* besides the allowed datasets, they now write test shards as `eval-<k>.npz`, refuse test datasets without `FINAL_EVAL=1`,
  and can build one dataset per job. Seeds and labeling code are unchanged. The folders are `data/semireal_test_v1` and `data/semireal_test_v4`.

**Amendment 4 (2026-12-28): 5% labels for the H1–H3 comparisons, and gate-weight curves. Both exploratory.** Written after all held-out
results (H1–H3, A1–A5) were opened, and before any 5% run on the held-out graphs or test datasets. Requested by the advisor, who considers 1% labels too few.
- *5% labels:* the arms, 400 synthetic eval graphs, 8 test datasets, splits and seeds of the H1–H3 runs, with 5% of nodes for training and
  5% for validation. Fixed in advance: the comparisons of H1, H2 and H3 are all computed at 5%, with the same statistics and intervals
  (97.5% for H1 and H2, 95% for H3; both domains must pass), by `experiments/analyze_budget5.py`. §"Budgets" lists 5% but sets no test for it.
- *Status:* the frozen verdicts do not change. H3 was tested at 1% and failed; the paper says so, whatever 5% shows. The 5% results are
  reported in full, as exploratory, because the 1% and 10% results on the same graphs and datasets had been seen.
- *Gate curves:* the gate arm (mix-val) alone is rerun on the 8 test datasets at 5% and 10% with its weights logged at every epoch
  (`experiments/gate_curves.py`). The logging changes no computation. Descriptive only: its scores are not used as evidence.
- *Figures:* gate weights are shown for all 8 test datasets, not a selection.

**Amendment 5 (2026-12-28): more training seeds for A5, and a check of the gate drift. Both exploratory.** Written after all held-out results,
the 5% results and the gate curves were seen, and before any run below started.
- *A5 seeds:* every A5 arm was trained once (seed 0). Four more training seeds (1–4) are run for all of them: generic, and matched and mismatched
  on amazon-photo and lastfm-asia (20 trainings). Same recipe, teachers, 200 steps, features and 10 splits; only GraphPFN's `seed` changes
  (training randomness and episode draws).
- *A5 analysis, fixed in advance* (`experiments/analyze_a5_seeds.py`): the unit is the training seed. Per seed, the paired difference is
  averaged over the 10 splits, then over the 2 targets; mean and 95% t-interval over the 5 seeds. Because seed 0 had been seen, seeds 1–4 are also
  reported alone. "Matched beats generic" and "matched beats mismatched" are each called supported only if the 5-seed interval is above 0 and
  the mean of seeds 1–4 alone is above 0. All seeds and both targets are reported.
- *Status:* the frozen A5 verdict stays on record as run; the paper reports the seeds next to it and claims only what they support.
- *Gate drift:* the gate arm is rerun on the 8 test datasets at 10% labels with the three experts frozen, so only the gate and the linear head
  train (`experiments/gate_curves.py --frozen`). Question: does the weight still drift to the feature expert? If not, the drift comes from the experts changing
  during fine-tuning; if so, from the gate or the head. Descriptive; no further runs on this are planned.
- *Not included:* further A5 targets.

**Amendment 6 (2026-12-29): transferability scores as another way to choose the expert (exploratory).** Written after all results above were seen
and before any score below was computed.
- *Question:* can a standard transferability score replace Pick's three fine-tuning runs, or our fixed rule? The paper listed this as a gap.
- *Scores,* computed on each frozen expert's embeddings of the target: **LogME** (main); the H-score with Ledoit–Wolf shrinkage; and the validation score of a
  linear probe on the frozen embeddings. LEEP does not apply: our experts have no fixed set of source classes.
- *Labels:* the main version of LogME and the H-score uses the training and validation labels, the same labels Pick uses. A version with training
  labels only, the same as the rule, is also reported. The probe trains on the training labels and scores on the validation labels.
- *Choice:* the expert with the highest score, separately for each split and pretraining seed; ties share the average. Its test score is the one
  already measured for that expert on that split, so nothing is fine-tuned again and all comparisons are paired.
- *Data:* the held-out tasks and splits of H1–H3 at 1%, 5% and 10% labels.
- *Reported:* each choice minus Pick, the rule, both generalists and scratch, at all three budgets in both domains, with 95% intervals as in
  `analyze_confirm.py`. "X beats Y" is said only if the 10% interval excludes 0 in both domains; otherwise the domain is named or the difference is
  called not established. All scores are reported, whichever way they come out. No verdict changes.

**Amendment 7 (2026-12-29): a confirmatory test on eight fresh real datasets.** Written after all results above were seen, and before any model,
expert, score or profile was computed on these datasets. Only a data check was run (`experiments/check_fresh.py`: sizes, classes, homophily, splits).
- *Why:* the main real-data comparisons used eight datasets. Scratch as a fourth candidate and the linear probe were found on those same datasets, so they need new data.
- *Datasets,* chosen by us and all reported: cora, dblp, amazon-computers, coauthor-physics, github, squirrel and chameleon (both the versions
  without duplicates), artnet-exp (GraphLand). None had been used in this project. amazon-computers and coauthor-physics come from the same sources as
  amazon-photo and coauthor-cs; results without these two are also reported. No dataset is dropped or replaced once its results have been seen.
- *Files:* the PyG sources or the authors' releases; sha256 in `data/pyg/fresh_raw/SHA256SUMS` (kept in `results/transfer_eval/fresh_check/`). Features go through the same `featurize`
  as every other graph; artnet-exp's categorical columns are one-hot. Metric: accuracy, or average precision for the two binary, imbalanced datasets (github, artnet-exp).
- *Runs:* the same frozen checkpoints (three pretraining seeds), fine-tuning settings and split function as H1–H3; 10 splits; 1%, 5% and 10% labels. Arms: the three experts, both
  generalists, Gate (mix-val) and scratch. The other gate variants are left out. Pick, the rule, Pick with scratch, LogME and the probe are computed from these runs and the frozen embeddings.
- *Tests,* all at 10% labels, on the mean of the eight dataset means, by `experiments/analyze_fresh.py`:
  **F1** Pick beats both generalists (same total steps, and one run). **F2** Pick beats the fixed rule.
  **F3** Pick with scratch as a fourth candidate beats plain Pick and beats training from scratch.
  **F4** the linear probe is as good as Pick: probe − Pick is above −0.25 points, a quarter of Pick's gain of about 1 point over the generalists on the first eight datasets.
- *Decision:* 98.75% bootstrap intervals (four questions), over splits within datasets. Each question is answered on its own; F1 and F3 need both of their comparisons.
- *Scope:* these intervals speak for these eight datasets, as before. A 95% t-interval over the eight dataset means is reported next to them, and it is what a claim about other datasets would need.
- *Also reported, not tested:* 1% and 5% labels, Gate, LogME, every dataset, and leaving out one dataset at a time.
- *Consequences:* the verdicts on H1–H3 and A1–A5 do not change. The outcome of F1–F4 is stated in the paper, whichever way it comes out. If F1 or F2 fails, the claims about
  Pick on real data are weakened accordingly. If F3 holds, scratch is recommended as a candidate; if F4 holds, the probe is recommended as the cheaper choice, and otherwise not.
- *Note added 2026-12-29, after the freeze:* at the user's request the analysis was previewed on the five datasets that had finished (cora, dblp, amazon-computers, squirrel,
  chameleon) while coauthor-physics, github and artnet-exp were still running. All runs had already been submitted, and no run, test, threshold or dataset was changed.
