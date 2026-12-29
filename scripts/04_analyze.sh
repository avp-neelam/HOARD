#!/bin/bash
# Tests, tables and figures from the evaluation files. CPU only.
#   bash scripts/04_analyze.sh                             from the released files in results/
#   IN=rerun/transfer_eval bash scripts/04_analyze.sh      the tests H1-H3, A1-A4b, F1-F4 from your own runs
# Tests go to $DEST (default outputs/tests), tables and figures to outputs/{tables,figures}.
source "$(dirname "$0")/common.sh"
IN=${IN:-results/transfer_eval}; D=${DEST:-outputs/tests}; mkdir -p "$D"
python experiments/analyze_confirm.py --synth $IN/heldout_synth --real $IN/heldout_real --out $D/confirm_heldout > $D/h1_h2_h3.txt
python experiments/analyze_budget5.py --synth $IN/budget5_synth --real $IN/budget5_real --out $D/budget5 > $D/budget5.txt
mkdir -p $D/findings_heldout
python experiments/analyze_factorial.py $IN/heldout_factorial $D/findings_heldout/a1.csv > $D/findings_heldout/a1.txt
python experiments/analyze_findings.py a23 $IN/heldout_expI --out $D/findings_heldout > $D/findings_heldout/a23.txt
python experiments/analyze_findings.py a4ab $IN/heldout_semireal_v1 --out $D/findings_heldout > $D/findings_heldout/a4ab.txt
if [ -d data/semireal_test_v4 ]; then   # A4c also needs to know which pairs were matched: scripts/01_data.sh relabel
  python experiments/analyze_matched.py $IN/heldout_semireal_v4 data/semireal_test_v4 $D/findings_heldout/a4c.csv > $D/findings_heldout/a4c.txt
else echo "A4c skipped: build data/semireal_test_v4 first (released result: results/transfer_analysis/findings_heldout/a4c.csv)"; fi
G=heldout_generic
python experiments/analyze_findings.py a5 --out $D/findings_heldout --cases \
  amazon-photo=$G:heldout_amazon-photo_matched:heldout_amazon-photo_mismatched lastfm-asia=$G:heldout_lastfm-asia_matched:heldout_lastfm-asia_mismatched > $D/findings_heldout/a5.txt
python experiments/analyze_a5_seeds.py --seeds 0 1 2 3 4 --out $D/a5_seeds > $D/a5_seeds.txt   # exploratory
python experiments/analyze_posthoc.py --out $D/posthoc > $D/posthoc.txt   # post hoc, always from the released files
python experiments/analyze_scores.py --out $D/scores > $D/scores.txt   # exploratory, always from the released files
python experiments/analyze_fresh.py --real $IN/fresh_real --scores $IN/fresh_scores/*.csv* --out $D/fresh > $D/fresh.txt   # the later test on eight new datasets
python experiments/analyze_pooled.py --out $D/fresh > $D/pooled.txt   # exploratory, always from the released files
cat $D/confirm_heldout/verdict.json $D/findings_heldout/verdict_*.json $D/a5_seeds/verdict.json $D/fresh/verdict.json
python experiments/make_tables_figures.py --out outputs
