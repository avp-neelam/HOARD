#!/bin/bash
# Pretraining, three seeds per checkpoint. Finished runs are skipped and interrupted ones resume.
#   bash scripts/02_pretrain.sh hoard       the three experts and both generalists: all that H1-H3 need
#   bash scripts/02_pretrain.sh controls    random labels, contrastive, masked features, in-context
#   bash scripts/02_pretrain.sh factorial   view x graph family (A1)
#   bash scripts/02_pretrain.sh gcn         the same checkpoints with a GCN encoder
#   bash scripts/02_pretrain.sh newlabels   experts for the four further kinds of labels               needs 01 newlabels
source "$(dirname "$0")/common.sh"
# pretrain <folder> <config> <name> [more arguments]
pretrain() { local run=$1 cfg=$2 name=$3; shift 3
  python experiments/pretrain_transfer.py --config "$cfg" --seeds 0,1,2 --resume --out "$CK/$run/${name}_s{seed}" "$@"; }
case "$1" in
  hoard) for v in F N C all; do pretrain expI sup-$v sup-${v}_sage; done
         pretrain expI sup-all sup-all_sage_x3 --steps 15000 ;;
  controls) for c in random contrastive masked icl-all; do pretrain expI $c ${c}_sage; done ;;
  factorial) for v in F N C; do
      pretrain expF sup-$v sup-${v}_sage_community --structures sbm,hsbm
      pretrain expF sup-$v sup-${v}_sage_hub-spatial --structures pa,geo; done ;;
  gcn) for c in sup-F sup-N sup-C sup-all random contrastive masked; do pretrain expG $c ${c}_gcn --backbone gcn; done ;;
  newlabels) for c in S L H M real all2; do pretrain expR sup-$c sup-${c}_sage --corpus data/corpus_v2; done ;;
  *) echo "usage: $0 hoard | controls | factorial | gcn | newlabels"; exit 2 ;;
esac
