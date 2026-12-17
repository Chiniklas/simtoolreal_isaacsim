"""No-ROS MuJoCo sim2sim runner for the SHARPA nut-screw scene."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
import yaml

from simtoolreal_lab.deployment.mujoco.mujoco_env_no_ros import (
    DEFAULT_OBS_LIST,
    DEFAULT_POLICY_DIR,
    DEFAULT_TARGET_VOLUME_MAXS,
    DEFAULT_TARGET_VOLUME_MINS,
    HandMode,
    MujocoEnvNoRos,
    MujocoMp4Recorder,
    _make_video_camera,
    _normalize_cli_flag_aliases,
    _policy_obs_list,
    _wait_for_enter_to_start,
    hand_mode_policy_dims,
    reset_joint_pos_from_isaac_overrides,
)
from simtoolreal_lab.deployment.mujoco_nut_screw.mujoco_sim import (
    NUTSCREW_ASSET_DIR,
    NUT_SCREW_SCENE_PATH,
    MujocoNutScrewSim,
    MujocoNutScrewSimConfig,
    nut_screw_object_scales,
)
from simtoolreal_lab.deployment.mujoco_nut_screw.forge_replay import MujocoForgeReplay
from simtoolreal_lab.deployment.mujoco_nut_screw.policy_player import RlPlayer
from simtoolreal_lab.deployment.mujoco_nut_screw.replay_profiles import (
    DEFAULT_REPLAY_CONFIG_PATH,
    load_replay_profiles,
    select_replay_profile,
)
from simtoolreal_lab.deployment.mujoco.policy_player import resolve_agent_config_path


@dataclass
class MujocoNutScrewEnvArgs:
    config_path: Path | None = None
    checkpoint_path: Path = DEFAULT_POLICY_DIR / "model.pth"
    replay_config_path: Path = DEFAULT_REPLAY_CONFIG_PATH
    replay_profile: str = "auto"
    scene_xml_path: Path = NUT_SCREW_SCENE_PATH
    asset_root: Path = NUTSCREW_ASSET_DIR
    family: str | None = None
    screw: str | None = None
    nut: str | None = None
    hand_mode: HandMode | None = None
    enable_viewer: bool = True
    max_steps: int | None = None
    sim_hz: float | None = None
    control_hz: float | None = None
    reset_interval_steps: int | None = 1000
    hand_drift_reset_distance: float | None = None
    hand_min_z: float | None = None
    randomize_goal: bool = False
    target_volume_mins: tuple[float, float, float] = DEFAULT_TARGET_VOLUME_MINS
    target_volume_maxs: tuple[float, float, float] = DEFAULT_TARGET_VOLUME_MAXS
    randomize_goal_rotation: bool = True
    seed: int | None = None
    visualize_keypoints: bool = False
    visualize_grasp_bounding_box: bool = False
    press_enter_to_execute: bool = False
    record_video: bool = False
    video_path: Path = Path("mujoco_nut_screw_rollout.mp4")
    video_fps: float = 30.0
    video_width: int = 1280
    video_height: int = 720
    video_camera: str = "side_table"


def _default_name_if_blank(value: str, fallback: str) -> str:
    return fallback if value == "" else value


def _trained_reset_joint_pos(config_path: Path, hand_mode: HandMode) -> np.ndarray:
    with config_path.open() as f:
        cfg = yaml.safe_load(f)
    env_cfg = cfg.get("env_cfg", {}) if isinstance(cfg, dict) else {}
    overrides = env_cfg.get("reset_joint_pos_overrides", {})
    q = reset_joint_pos_from_isaac_overrides(hand_mode, overrides)
    print(
        f"[MuJoCo] Loaded reset pose from {config_path} "
        f"({len(overrides) if isinstance(overrides, dict) else 0} Isaac joint overrides).",
        flush=True,
    )
    return q


def main() -> None:
    _normalize_cli_flag_aliases()
    args = tyro.cli(MujocoNutScrewEnvArgs)
    if not args.checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint_path}")

    profiles = load_replay_profiles(args.replay_config_path)
    profile_name, profile, checkpoint_dimensions = select_replay_profile(
        profiles,
        args.replay_profile,
        args.checkpoint_path,
    )
    config_path = resolve_agent_config_path(args.checkpoint_path, args.config_path)
    adapter_name = str(profile["adapter"])
    family = (args.family or profile["family"]).upper()
    screw_name = _default_name_if_blank(args.screw or "", str(profile["screw"]))
    nut_name = _default_name_if_blank(args.nut or "", str(profile["nut"]))
    sim_hz = float(args.sim_hz or profile["sim_hz"])
    control_hz = float(args.control_hz or profile["control_hz"])
    hand_drift_reset_distance = (
        args.hand_drift_reset_distance
        if args.hand_drift_reset_distance is not None
        else profile.get("hand_drift_reset_distance")
    )
    hand_min_z = args.hand_min_z if args.hand_min_z is not None else profile.get("hand_min_z")
    hand_mode = args.hand_mode or profile.get("hand_mode")
    scene_cfg = profile.get("scene", {})
    screwing_kinematic_constraint = bool(
        scene_cfg.get("screwing_kinematic_constraint", True)
    )
    thread_constraint = "kinematic" if screwing_kinematic_constraint else "physical"
    print(
        f"[MuJoCo] Replay profile={profile_name} adapter={adapter_name} "
        f"checkpoint_obs/actions={checkpoint_dimensions} "
        f"thread_constraint={thread_constraint}",
        flush=True,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sim = MujocoNutScrewSim(
        MujocoNutScrewSimConfig(
            enable_viewer=args.enable_viewer,
            sim_dt=1.0 / sim_hz,
            scene_xml_path=args.scene_xml_path,
            family=family,
            screw_name=screw_name,
            nut_name=nut_name,
            asset_root=args.asset_root,
            screwing_kinematic_constraint=screwing_kinematic_constraint,
            screwing_thread_length=float(scene_cfg["screwing_thread_length"])
            if "screwing_thread_length" in scene_cfg
            else None,
            screwing_thread_angular_damping=float(
                scene_cfg.get("screwing_thread_angular_damping", 12.0)
            ),
            screwing_thread_static_angular_velocity=float(
                scene_cfg.get("screwing_thread_static_angular_velocity", 0.04)
            ),
            screwing_thread_delta_deadband=float(
                scene_cfg.get("screwing_thread_delta_deadband", 1.0e-4)
            ),
            robot_base_pos=(
                np.asarray(scene_cfg["robot_base_pos"], dtype=float)
                if "robot_base_pos" in scene_cfg
                else None
            ),
        )
    )
    num_observations, num_actions = checkpoint_dimensions
    policy = RlPlayer(
        num_observations=num_observations,
        num_actions=num_actions,
        config_path=config_path,
        checkpoint_path=args.checkpoint_path,
        device=device,
        rl_games_backend=str(profile["rl_games_backend"]),
    )
    object_scales = nut_screw_object_scales(args.asset_root, family, nut_name)
    if adapter_name == "forge_ee":
        env = MujocoForgeReplay(
            sim=sim,
            profile=profile,
            control_dt=1.0 / control_hz,
            device=device,
            object_scales=object_scales,
            visualize_keypoints=args.visualize_keypoints,
            visualize_grasp_bounding_box=args.visualize_grasp_bounding_box,
        )
    elif adapter_name == "joint_targets":
        if hand_mode is None:
            raise ValueError(f"Replay profile '{profile_name}' must define hand_mode.")
        expected_dimensions = hand_mode_policy_dims(hand_mode)
        if expected_dimensions != checkpoint_dimensions:
            raise ValueError(
                f"Hand mode '{hand_mode}' produces {expected_dimensions}, "
                f"but checkpoint contains {checkpoint_dimensions}."
            )
        obs_list = _policy_obs_list(policy)
        if obs_list != DEFAULT_OBS_LIST:
            print(f"[MuJoCo] Using policy obs list from config: {obs_list}", flush=True)
        reset_joint_pos = _trained_reset_joint_pos(config_path, hand_mode)
        env = MujocoEnvNoRos(
            sim=sim,
            object_scales=object_scales,
            hand_moving_average=0.1,
            arm_moving_average=0.1,
            hand_dof_speed_scale=1.5,
            control_dt=1.0 / control_hz,
            device=device,
            obs_list=obs_list,
            visualize_keypoints=args.visualize_keypoints,
            visualize_grasp_bounding_box=args.visualize_grasp_bounding_box,
            randomize_goal=args.randomize_goal,
            target_volume_mins=args.target_volume_mins,
            target_volume_maxs=args.target_volume_maxs,
            randomize_goal_rotation=args.randomize_goal_rotation,
            # Nut-screw replay keeps the nut constrained on the bolt. Do not use the
            # generic object lift/drop reset semantics here.
            reset_when_dropped=False,
            drop_reset_height=None,
            seed=args.seed,
            hand_mode=hand_mode,
            reset_joint_pos=reset_joint_pos,
        )
    else:
        raise ValueError(f"Unsupported replay adapter: {adapter_name}")
    env.reset()
    policy.reset()

    if args.press_enter_to_execute and not _wait_for_enter_to_start(
        sim, args.visualize_keypoints, args.visualize_grasp_bounding_box, object_scales
    ):
        return

    recorder = None
    if args.record_video:
        recorder = MujocoMp4Recorder(
            sim=sim,
            path=args.video_path,
            fps=args.video_fps,
            width=args.video_width,
            height=args.video_height,
            camera=_make_video_camera(sim, args.video_camera),
        )
        recorder.capture_until(sim.mj_data.time)

    try:
        step = 0
        while sim._continue_running() and (args.max_steps is None or step < args.max_steps):
            start = time.time()
            obs = env.compute_observation()
            action = policy.get_normalized_action(obs, deterministic_actions=True)
            env.step(action)
            reset_reason = None
            if args.reset_interval_steps is not None and args.reset_interval_steps > 0:
                if step > 0 and step % args.reset_interval_steps == 0:
                    reset_reason = f"periodic reset at step {step}"
            if reset_reason is None:
                should_reset, drift_reason = env.should_reset_after_hand_drift(
                    hand_drift_reset_distance,
                    hand_min_z,
                )
                if should_reset:
                    reset_reason = drift_reason
            if reset_reason is not None:
                print(f"[MuJoCo] Resetting nut-screw scene: {reset_reason}.", flush=True)
                env.reset()
                policy.reset()
            if recorder is not None:
                recorder.capture_until(sim.mj_data.time)
            elapsed = time.time() - start
            sleep_dt = env.control_dt - elapsed
            if sleep_dt > 0:
                time.sleep(sleep_dt)
            else:
                print(
                    f"Control loop too slow: target={control_hz:.1f}Hz actual={1.0 / elapsed:.1f}Hz"
                )
            step += 1
    finally:
        if recorder is not None:
            recorder.close()


if __name__ == "__main__":
    main()
