"""Validate a LeRobot 0.4.4 LIBERO-10 eval_info.json before reporting success."""
import argparse
import json
from pathlib import Path


def summarize(data, episodes=10):
    if episodes < 1:
        raise ValueError("Expected at least one episode")
    counts = {}
    for row in data["per_task"]:
        task = int(row["task_id"])
        if row["task_group"] != "libero_10" or task in counts:
            raise ValueError("Unexpected suite or duplicate task")
        flags = row["metrics"]["successes"]
        if len(flags) != episodes or any(type(x) is not bool for x in flags):
            raise ValueError(f"Task {task}: expected {episodes} boolean outcomes")
        counts[task] = sum(flags)
    if set(counts) != set(range(10)):
        raise ValueError("Require tasks 0..9 exactly once")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()
    counts = summarize(json.loads(args.path.read_text()), args.episodes)
    for task in sorted(counts):
        print(f"task {task}: {counts[task]}/{args.episodes}")
    print(f"total: {sum(counts.values())}/{10*args.episodes}")
