#!/bin/bash
# Move code to Explorer or runs back, through the transfer node (HPC.md §2). Never copies agent_tasks/ (answers, rule 1).
#   cluster/sync.sh push         # code and configs (small; big data goes through Open OnDemand, HPC.md §5.2)
#   cluster/sync.sh pull dev     # runs/dev from Explorer into runs/dev
set -euo pipefail
cd "$(dirname "$0")/.."
# cluster/local.env (not in git) sets HPC_USER, HPC_KEY and HPC_XFER; see HPC.md (local) §1
source cluster/local.env
HOST=$HPC_USER@$HPC_XFER
DIR=/scratch/$HPC_USER/onset
export RSYNC_RSH="ssh -i $HPC_KEY -o ServerAliveInterval=15"
case "${1:-}" in
  push)
    rsync -a --delete --exclude __pycache__ onset configs cluster pyproject.toml uv.lock "$HOST:$DIR/"
    rsync -a --delete --exclude .git --exclude RCAEval.egg-info third_party/RCAEval "$HOST:$DIR/third_party/"
    # SFT transcripts: train cases only, no answer fields (tests/test_sft.py); 15 MB
    [ -f runs/sft/train.jsonl ] && rsync -aR runs/sft/train.jsonl "$HOST:$DIR/"
    # GRPO reward table: train cases only, root service and indicator (onset/eval/reward_table.py); never under views/
    [ -f runs/grpo/reward_table.json ] && rsync -aR runs/grpo/reward_table.json "$HOST:$DIR/"
    [ -f runs/grpo/pairs.json ] && rsync -aR runs/grpo/pairs.json "$HOST:$DIR/"
    # app confidence: dev counts per bucket, no case ids or answers (onset/eval/calibrate.py)
    for f in runs/app/calibration-*.json; do [ -f "$f" ] || continue; rsync -aR "$f" "$HOST:$DIR/"; done
    ;;
  pull)
    # the app's checkpoint file is one database per machine: a copy would erase this one's paused threads
    mkdir -p runs && rsync -a --exclude 'checkpoints.sqlite*' "$HOST:$DIR/runs/${2:?split}" runs/
    ;;
  *) echo "usage: $0 push | pull <split>"; exit 1 ;;
esac
