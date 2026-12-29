#!/bin/bash
# The GraphPFN continuation (A5). Needs a large GPU and two environments, because GraphPFN's training code and its released
# inference package pin different versions: env/pretrain.yml for "train", environment.yml for the rest.
#   bash scripts/05_graphpfn.sh setup            download the released GraphPFN-1.3 adapters          (either environment)
#   bash scripts/05_graphpfn.sh rule             the frozen rule that chose the targets and teachers  (environment.yml)
#   SEED=0 bash scripts/05_graphpfn.sh train     200 steps for each of the five runs                  (env/pretrain.yml)
#   SEED=0 bash scripts/05_graphpfn.sh evaluate  in-context accuracy on both targets, 10 splits       (environment.yml)
# The pre-registered result uses seed 0. PREREG amendment 5 adds seeds 1-4, exploratory (experiments/analyze_a5_seeds.py).
source "$(dirname "$0")/common.sh"
export HF_HOME="$PWD/hf_cache" DGLBACKEND=pytorch
S=${SEED:-0}; X=""; [ "$S" = 0 ] || X="_s$S"
RUNS="generic:-:- amazon-photo:matched:N,L amazon-photo:mismatched:C,H lastfm-asia:matched:N,S,L lastfm-asia:mismatched:C,H"
case "$1" in
  setup) python -c 'from huggingface_hub import hf_hub_download as d; print(d("eremeev-d/graphpfn-1.3", "graphpfn-adapters-1_3.pt"))' ;;
  rule) FINAL_EVAL=1 python experiments/target_profile.py --datasets $TEST --out rerun/target_profiles_test ;;
  train)
    [ -f checkpoints/graphpfn-1.3-converted.pt ] || python experiments/convert_graphpfn_ckpt.py
    for r in $RUNS; do IFS=: read -r t arm m <<< "$r"
      if [ "$t" = generic ]; then arm=generic; m=""; p=0; else p=0.5; fi
      HOARD_MIX_P=$p HOARD_MECHS="${m//,/:}" python experiments/continue_graphpfn.py --arm $arm --seed "$S" --steps 200 --epoch-size 50 --continue \
        --output "exp/target/$t/$arm$X/run"; done ;;
  evaluate)
    export FINAL_EVAL=1
    for r in $RUNS; do IFS=: read -r t arm m <<< "$r"
      if [ "$t" = generic ]; then arm=generic; n=heldout_generic$X; d=amazon-photo:lastfm-asia; else n=heldout_${t}_$arm$X; d=$t; fi
      python experiments/export_graphpfn_ckpt.py "exp/target/$t/$arm$X/run" "checkpoints/graphpfn_export/$n.pt"
      GPFN_CKPT="$PWD/checkpoints/graphpfn_export/$n.pt" python experiments/eval_graphpfn.py --run-dir "rerun/graphpfn_eval/$n" --resume --datasets $d --seeds 10; done ;;
  *) echo "usage: $0 setup | rule | train | evaluate"; exit 2 ;;
esac
