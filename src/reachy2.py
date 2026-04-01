#!/usr/bin/env python3
"""
Reachy 2 + ACT inference: 

Before running on hardware:
  - Train a policy (or point --policy-path at a checkpoint / Hub repo you trained).
  - Use the same --dataset-repo you trained on (features + stats must match).
  - Match Reachy2RobotConfig to that dataset (arms, mobile base, cameras).
"""

from __future__ import annotations

import argparse
import torch
import os

from torch.utils.data import DataLoader
from pathlib import Path

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.feature_utils import build_dataset_frame
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.utils import make_robot_action
from lerobot.processor import make_default_processors
from lerobot.robots.reachy2 import Reachy2Robot, Reachy2RobotConfig
from lerobot.utils.constants import OBS_STR
from lerobot.utils.control_utils import predict_action
from lerobot.utils.device_utils import get_safe_torch_device


def _make_delta_timestamps(delta_indices: list[int] | None, fps: int) -> list[float]:
    if delta_indices is None:
        return [0.0]
    return [i / fps for i in delta_indices]


def _dataset_with_act_deltas(dataset_repo: str, policy_cfg: PreTrainedConfig) -> LeRobotDataset:
    meta = LeRobotDatasetMetadata(dataset_repo)
    delta_timestamps = {
        "action": _make_delta_timestamps(policy_cfg.action_delta_indices, meta.fps),
    }
    delta_timestamps |= {
        k: _make_delta_timestamps(policy_cfg.observation_delta_indices, meta.fps)
        for k in policy_cfg.image_features
    }
    return LeRobotDataset(dataset_repo, delta_timestamps=delta_timestamps)


def run_act_dry_run(policy_path: str | Path, dataset_repo: str) -> None:
    """Run one ACT inference step on frame 0 of the dataset (no robot required)."""
    policy_path = Path(policy_path)
    policy_cfg = PreTrainedConfig.from_pretrained(policy_path)
    policy_cfg.pretrained_path = policy_path

    ds_meta = LeRobotDatasetMetadata(dataset_repo)
    policy = make_policy(policy_cfg, ds_meta=ds_meta)
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg=policy,pretrained_path=policy_cfg.pretrained_path,dataset_stats=ds_meta.stats)

    dataset = _dataset_with_act_deltas(dataset_repo, policy.config)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    batch = next(iter(loader))

    policy.eval()
    preprocessor.reset()
    postprocessor.reset()
    policy.reset()

    batch = preprocessor(batch)
    with torch.inference_mode():
        action = policy.select_action(batch)
    action = postprocessor(action)

    print(f"ACT inference OK. Action tensor shape: {tuple(action.shape)}")
    print("Use the same --dataset-repo and a matching Reachy2RobotConfig for real-robot control.")


def run_act_on_robot(
    policy_path: str | Path,
    dataset_repo: str,
    ip_address: str,
    single_task: str,
    steps: int,
    robot_kwargs: dict,
) -> None:
    """Connect to Reachy 2, run ACT for `steps` control cycles."""
    policy_path = Path(policy_path)
    policy_cfg = PreTrainedConfig.from_pretrained(policy_path)
    policy_cfg.pretrained_path = policy_path

    ds_meta = LeRobotDatasetMetadata(dataset_repo)
    policy = make_policy(policy_cfg, ds_meta=ds_meta)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy,
        pretrained_path=policy_cfg.pretrained_path,
        dataset_stats=ds_meta.stats,
    )

    robot_cfg = Reachy2RobotConfig(ip_address=ip_address, **robot_kwargs)
    robot = Reachy2Robot(robot_cfg)
    _, robot_action_processor, robot_observation_processor = make_default_processors()

    robot.connect()
    try:
        policy.eval()
        preprocessor.reset()
        postprocessor.reset()
        policy.reset()

        device = get_safe_torch_device(policy.config.device)
        for _ in range(steps):
            obs = robot.get_observation()
            obs = robot_observation_processor(obs)
            observation_frame = build_dataset_frame(ds_meta.features, obs, prefix=OBS_STR)
            action_tensor = predict_action(
                observation=observation_frame,
                policy=policy,
                device=device,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                use_amp=policy.config.use_amp,
                task=single_task,
                robot_type=robot.robot_type,
            )
            robot_action = make_robot_action(action_tensor, ds_meta.features)
            robot_action_to_send = robot_action_processor((robot_action, obs))
            robot.send_action(robot_action_to_send)
    finally:
        robot.disconnect()


def main() -> None:
    parser = argparse.ArgumentParser(description="Reachy2 + ACT minimal example (README-aligned).")
    parser.add_argument("--policy-path", type=str, required=True, help="Trained ACT folder (config.json + model.safetensors) or Hugging Face repo id.")
    parser.add_argument("--dataset-repo", type=str, default="pollen-robotics/pick_and_place_bottle", help="Must match the dataset the policy was trained on.")
    parser.add_argument("--dry-run", action="store_true", help="Run ACT on dataset frame 0 only (no robot). Use this first to verify the checkpoint.")
    parser.add_argument("--ip-address", type=str, default=os.environ.get("REACHY2_IP", "localhost"), help="Reachy 2 gRPC host (or set REACHY2_IP).")
    parser.add_argument("--steps", type=int, default=10, help="Control steps when not using --dry-run.")
    parser.add_argument("--single-task", type=str, default="", help="Task string passed to the policy (if your setup uses language conditioning).")
    parser.add_argument("--with-mobile-base", action="store_true", help="Enable mobile base in config.")
    parser.add_argument("--with-left-teleop-camera", action="store_true")
    parser.add_argument("--with-right-teleop-camera", action="store_true")
    parser.add_argument("--with-torso-camera", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        run_act_dry_run(args.policy_path, args.dataset_repo)
        return

    run_act_on_robot(
        args.policy_path,
        args.dataset_repo,
        args.ip_address,
        args.single_task or None,
        args.steps,
        robot_kwargs={
            "with_mobile_base": args.with_mobile_base,
            "with_left_teleop_camera": args.with_left_teleop_camera,
            "with_right_teleop_camera": args.with_right_teleop_camera,
            "with_torso_camera": args.with_torso_camera,
        },
    )


if __name__ == "__main__":
    main()
