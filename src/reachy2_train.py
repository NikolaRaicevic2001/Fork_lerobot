#!/usr/bin/env python3
"""
Thin wrapper around `lerobot-train` for Reachy-style workflows.
    1) --smoke:  Prepends small defaults only for options you did **not** already pass (steps, save/log freq, batch size, eval off, `policy.push_to_hub=false`). 
                Add your own `--steps=5000` etc. on the command line to override smoke defaults.   
    2) --no-default-dataset: to behave like plain `lerobot-train` where dataset is required. If ommitted, `pollen-robotics/pick_and_place_bottle` is used.

Examples:
  python src/reachy2_train.py --smoke --policy.type=act
  python src/reachy2_train.py --smoke --policy.type=act --steps=3000
  python src/reachy2_train.py --policy.type=diffusion --dataset.repo_id=lerobot/aloha_mobile_cabinet
  python src/reachy2_train.py --no-default-dataset --dataset.repo_id=my/user_dataset --policy.type=act
"""

from __future__ import annotations

import sys
import os

# Define Hyperparameters
DEFAULT_DATASET_REPO = "pollen-robotics/pick_and_place_bottle"

# Define helper functions
def _option_present(argv: list[str], *dotted_names: str) -> bool:
    """True if any `--name` or `--name=value` appears (hyphens normalized to underscores)."""
    want = {n.replace("-", "_") for n in dotted_names}
    for a in argv:
        if not a.startswith("--"):
            continue
        base = a[2:].split("=", 1)[0].replace("-", "_")
        if base in want:
            return True
    return False


def _smoke_injections(argv: list[str]) -> list[str]:
    """Defaults only where the user did not already set the option."""
    inject: list[str] = []
    if not _option_present(argv, "steps"):
        inject.append("--steps=500")
    if not _option_present(argv, "save_freq"):
        inject.append("--save_freq=500")
    if not _option_present(argv, "log_freq"):
        inject.append("--log_freq=50")
    if not _option_present(argv, "batch_size"):
        inject.append("--batch_size=4")
    if not _option_present(argv, "eval_freq"):
        inject.append("--eval_freq=0")
    if not _option_present(argv, "policy.push_to_hub"):
        inject.append("--policy.push_to_hub=false")
    return inject


def _strip_wrapper_flags(argv: list[str]) -> tuple[list[str], bool, bool]:
    """ Returns (lerobot_train_argv, smoke_enabled, inject_default_dataset) """
    rest: list[str] = []
    smoke = False
    inject_dataset = True
    for a in argv:
        if a == "--smoke":
            smoke = True
        elif a == "--no-default-dataset":
            inject_dataset = False
        else:
            rest.append(a)
    return rest, smoke, inject_dataset


def main() -> None:
    user_args, smoke, inject_dataset = _strip_wrapper_flags(sys.argv[1:])

    prefix: list[str] = []
    if smoke:
        prefix.extend(_smoke_injections(user_args))

    if inject_dataset and not _option_present(user_args, "dataset.repo_id"):
        prefix.append(f"--dataset.repo_id={DEFAULT_DATASET_REPO}")

    train_args = prefix + user_args

    os.execvp(sys.executable, [sys.executable, "-m", "lerobot.scripts.lerobot_train", *train_args])


if __name__ == "__main__":
    main()
