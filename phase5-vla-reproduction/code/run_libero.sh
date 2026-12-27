#!/usr/bin/env bash
# Run from phase5-vla-reproduction. Never overwrite an existing experiment.
set -euo pipefail
out=./outputs/train/smolvla_libero_v2
case "${1:-}" in
 train)
    test -s data/libero_10/meta/info.json || { echo "Missing dataset metadata" >&2; exit 1; }
    test ! -e "$out" || { echo "Training directory already exists" >&2; exit 1; }
    lerobot-train --policy.path=lerobot/smolvla_base --policy.load_vlm_weights=true \
      --env.type=libero --env.task=libero_10 --seed=1000 \
      --dataset.repo_id=lerobot/libero_10 --dataset.root=./data/libero_10 \
      --output_dir="$out" --steps=20000 --batch_size=4 --num_workers=2 \
      --peft.method_type=LORA --peft.r=8 --policy.optimizer_lr=5e-4 \
      --policy.push_to_hub=false --eval.n_episodes=1 --eval.batch_size=1 \
      --log_freq=500 --save_freq=2000
    ;;
 eval)
    checkpoint="${2:-$out/checkpoints/020000/pretrained_model}"
    test -s "$checkpoint/config.json" || { echo "Missing checkpoint config: $checkpoint" >&2; exit 1; }
    test -s "$checkpoint/adapter_model.safetensors" || test -s "$checkpoint/model.safetensors" || { echo "Missing weights" >&2; exit 1; }
    target="./outputs/eval/libero10-$(date +%Y%m%d-%H%M%S)"
    lerobot-eval --policy.path="$checkpoint" --env.type=libero --env.task=libero_10 \
      --eval.n_episodes=10 --eval.batch_size=1 --eval.use_async_envs=false \
      --seed=1000 --output_dir="$target"
    python code/check_eval.py "$target/eval_info.json"
    ;;
 *) echo 'Usage: bash code/run_libero.sh train | eval [checkpoint]' >&2; exit 2 ;;
esac
