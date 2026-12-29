#!/bin/bash
# Downstream evaluations. Each writes $OUT/<name>/ (default rerun/transfer_eval/), with the names used in results/transfer_eval/.
#   bash scripts/03_evaluate.sh synth        H1-H3, 400 synthetic tasks, 1% and 10% labels     needs 02 hoard
#   bash scripts/03_evaluate.sh real         H1-H3, 8 real test datasets, 1% and 10% labels    needs 02 hoard
#   bash scripts/03_evaluate.sh budget5      both at 5% labels (exploratory)                   needs 02 hoard
#   bash scripts/03_evaluate.sh curves       the gate's weights at every epoch (exploratory)   needs 02 hoard
#   bash scripts/03_evaluate.sh frozen       the same with the experts frozen (exploratory)    needs 02 hoard
#   bash scripts/03_evaluate.sh experts      A2, A3                                            needs 02 hoard, controls
#   bash scripts/03_evaluate.sh factorial    A1                                                needs 02 factorial
#   bash scripts/03_evaluate.sh relabel      A4                                                needs 01 relabel, 02 hoard, controls
#   bash scripts/03_evaluate.sh theta | gcn  development checks                                needs 01 theta, 02 controls | 02 gcn
#   bash scripts/03_evaluate.sh newlabels    development check                                 needs 01 newlabels, 02 hoard, controls, newlabels
#   bash scripts/03_evaluate.sh scores       LogME, H-score and a linear probe on the frozen experts (exploratory, CPU; JOBS=8)   needs 02 hoard
#   bash scripts/03_evaluate.sh fresh        the later test on eight new real datasets (amendment 7)                  needs 01 fresh, 02 hoard
source "$(dirname "$0")/common.sh"
I=$CK/expI
EXPERTS=$(echo $I/sup-{F,N,C,all}_sage_s{0,1,2}/ckpt_100.pt)
HOARD="$EXPERTS $(echo $I/sup-all_sage_x3_s{0,1,2}/ckpt_100.pt)"
for g in mix-val mix-learn mix-avg mix-node; do for s in 0 1 2; do HOARD="$HOARD $g@$I/sup-{m}_sage_s$s/ckpt_100.pt"; done; done
EIGHT="$EXPERTS $(echo $I/{random,contrastive,masked,icl-all}_sage_s{0,1,2}/ckpt_100.pt)"
ALL8=F0:N0:C0:Ft:Nt:Ct:FN:NC; SIX=F0:N0:C0:Ft:Nt:Ct
synth() { evaluate "$1" --ckpts $HOARD scratch:sage --tasks synth --split eval --keys $ALL8 --n-graphs 50 --seeds 2 --budgets "$2" --modes ft; }
real() { FINAL_EVAL=1 evaluate "$1" --ckpts $HOARD scratch:sage --tasks real --real $TEST --real-seeds 10 --budgets "$2" --modes ft; }
case "$1" in
  synth) synth heldout_synth 0.01:0.1 ;;
  real) real heldout_real 0.01:0.1 ;;
  budget5) synth budget5_synth 0.05; real budget5_real 0.05 ;;
  curves) FINAL_EVAL=1 python experiments/gate_curves.py --real $TEST --budgets 0.05:0.1 --out "$OUT/gate_curves" ;;
  frozen) FINAL_EVAL=1 python experiments/gate_curves.py --frozen --real $TEST --budgets 0.1 --out "$OUT/gate_curves_frozen" ;;
  experts) evaluate heldout_expI --ckpts $EIGHT scratch:sage --tasks synth --split eval --keys $SIX --n-graphs 50 --seeds 2 --budgets 0.01:0.1:1.0 --modes ft ;;
  factorial) evaluate heldout_factorial --ckpts $CK/expF/*/ckpt_100.pt scratch:sage --tasks synth --split eval --keys $SIX \
      --structures sbm:hsbm:pa:geo --n-graphs 100 --seeds 2 --budgets 0.01:0.1:1.0 --modes ft ;;
  relabel)
    evaluate heldout_semireal_v1 --ckpts $EIGHT scratch:sage --corpus data/semireal_test_v1 --tasks synth --split eval --keys F0:N0:C0:R --n-graphs 200 --seeds 3 --budgets 0.01:0.1:1.0 --modes ft
    evaluate heldout_semireal_v4 --ckpts $EIGHT scratch:sage --corpus data/semireal_test_v4 --tasks synth --split eval --keys Fd:Nd:Cd:R --n-graphs 200 --seeds 3 --budgets 0.01:0.1:1.0 --modes ft ;;
  theta) evaluate theta_dev --ckpts $EXPERTS $I/random_sage_s{0,1,2}/ckpt_100.pt scratch:sage --corpus data/corpus_v4 --tasks synth --split dev \
      --keys Z0:Z1:Z2:Z3:Z4:Z5:Z6 --n-graphs 100 --seeds 2 --budgets 0.01:0.1:1.0 --modes ft ;;
  gcn) evaluate gcn_dev --ckpts $CK/expG/*/ckpt_100.pt scratch-gcn scratch:sage --tasks synth --split dev --keys $SIX --n-graphs 50 --seeds 2 --budgets 0.01:0.1:1.0 --modes ft:lp ;;
  newlabels) evaluate synth_v2 --ckpts $EXPERTS $I/random_sage_s{0,1,2}/ckpt_100.pt $CK/expR/*/ckpt_100.pt scratch:sage --corpus data/corpus_v2 --tasks synth --split dev \
      --keys S0:L0:H0:M0 --n-graphs 25 --seeds 2 --budgets 0.01:0.1:1.0 --modes ft ;;
  scores) python experiments/transfer_scores.py --tasks synth --jobs "${JOBS:-8}" --out "$OUT/scores_synth/scores.csv"
    FINAL_EVAL=1 python experiments/transfer_scores.py --tasks real --seeds 10 --jobs "${JOBS:-8}" --out "$OUT/scores_real/scores.csv" ;;
  fresh)
    CKPTS="$EXPERTS $(echo $I/sup-all_sage_x3_s{0,1,2}/ckpt_100.pt)"; for s in 0 1 2; do CKPTS="$CKPTS mix-val@$I/sup-{m}_sage_s$s/ckpt_100.pt"; done
    FRESH_EVAL=1 evaluate fresh_real --ckpts $CKPTS scratch:sage --tasks real --real $FRESH --real-seeds 10 --budgets 0.01:0.05:0.1 --modes ft
    FRESH_EVAL=1 python experiments/transfer_scores.py --tasks real --real $FRESH --seeds 10 --jobs "${JOBS:-4}" --out "$OUT/fresh_scores/scores.csv" ;;
  *) echo "usage: $0 synth | real | budget5 | curves | frozen | experts | factorial | relabel | theta | gcn | newlabels | scores | fresh"; exit 2 ;;
esac
