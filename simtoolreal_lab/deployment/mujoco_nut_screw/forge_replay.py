"""MuJoCo observation and control adapter for Forge KUKA EE policies."""

from __future__ import annotations

import math

import numpy as np
import torch

from simtoolreal_lab.deployment.mujoco.mujoco_env_no_ros import _draw_debug_markers
from simtoolreal_lab.deployment.mujoco.mujoco_sim import INIT_JOINT_POS, JOINT_NAMES


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=float,
    )


def _quat_from_euler_xyz(euler: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = 0.5 * np.asarray(euler, dtype=float)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=float,
    )


def _euler_xyz_from_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float)
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sin_pitch = float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    pitch = math.asin(sin_pitch)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw], dtype=float)


def _rotation_vector(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    q = q / max(np.linalg.norm(q), 1.0e-12)
    if q[0] < 0.0:
        q = -q
    vector_norm = np.linalg.norm(q[1:])
    if vector_norm < 1.0e-9:
        return np.zeros(3, dtype=float)
    angle = 2.0 * math.atan2(vector_norm, float(q[0]))
    return q[1:] * (angle / vector_norm)


def _quat_from_rotation_vector(vector: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(vector))
    if angle < 1.0e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = vector / angle
    return np.concatenate([[math.cos(0.5 * angle)], axis * math.sin(0.5 * angle)])


class MujocoForgeReplay:
    """Reproduce the 27-observation / 10-action Forge KUKA policy contract."""

    num_observations = 27
    num_actions = 10

    def __init__(
        self,
        sim,
        profile: dict,
        control_dt: float,
        device: str,
        object_scales: np.ndarray,
        visualize_keypoints: bool,
        visualize_grasp_bounding_box: bool,
    ) -> None:
        self.sim = sim
        self.cfg = profile["forge"]
        self.scene_cfg = profile.get("scene", {})
        self.control_dt = control_dt
        self.device = device
        self.object_scales = object_scales
        self.visualize_keypoints = visualize_keypoints
        self.visualize_grasp_bounding_box = visualize_grasp_bounding_box

        self.ee_body = str(self.cfg["ee_body"])
        self.thumb_body = str(self.cfg["thumb_body"])
        self.index_body = str(self.cfg["index_body"])
        self.position_action_bounds = np.asarray(self.cfg["position_action_bounds"], dtype=float)
        self.position_action_thresholds = np.asarray(
            self.cfg["position_action_thresholds"], dtype=float
        )
        self.rotation_action_thresholds = np.asarray(
            self.cfg["rotation_action_thresholds"], dtype=float
        )
        self.ee_base_quat = _quat_from_euler_xyz(np.asarray(self.cfg["ee_base_euler_xyz"]))
        self.ema_factor = float(self.cfg["ema_factor"])
        self.force_smoothing_factor = float(self.cfg["force_smoothing_factor"])
        self.force_threshold = float(self.cfg["force_threshold"])
        self.ik_damping = float(self.cfg["ik_damping"])
        self.ik_gain = float(self.cfg["ik_gain"])
        self.max_arm_target_step = float(self.cfg["max_arm_target_step"])

        self.reset_joint_pos = INIT_JOINT_POS.copy()
        self.reset_joint_pos[:7] = np.asarray(self.cfg["reset_arm_joint_positions"], dtype=float)
        for joint_name, value in self.cfg["frozen_hand_joint_positions"].items():
            self.reset_joint_pos[JOINT_NAMES.index(joint_name)] = float(value)

        self.pinch_joint_names = tuple(self.cfg["pinch_joint_names"])
        self.pinch_joint_indices = np.asarray(
            [JOINT_NAMES.index(name) for name in self.pinch_joint_names], dtype=np.int64
        )
        self.pinch_joint_ranges = np.asarray(self.cfg["pinch_joint_ranges"], dtype=float)
        self.arm_dof_ids = np.asarray(
            [int(self.sim.mj_model.joint(name).dofadr[0]) for name in JOINT_NAMES[:7]],
            dtype=np.int64,
        )

        if self.scene_cfg.get("align_fixed_tip_to_reset_grasp", False):
            self.fixed_tip_pos = self.sim.align_task_to_reset_grasp(
                reset_joint_pos=self.reset_joint_pos,
                thumb_body=self.thumb_body,
                index_body=self.index_body,
                nut_center_below_fixed_tip=float(self.scene_cfg["nut_center_below_fixed_tip"]),
                table_top_below_fixed_tip=float(self.scene_cfg["table_top_below_fixed_tip"]),
                table_center_x_offset=float(self.scene_cfg["table_center_x_offset"]),
            )
        else:
            fixed_pos, _ = self.sim.get_body_pose("fixed_screw")
            self.fixed_tip_pos = fixed_pos

        self.actions = np.zeros(self.num_actions, dtype=float)
        self.prev_grasp_pos = np.zeros(3, dtype=float)
        self.prev_grasp_quat = np.array([1.0, 0.0, 0.0, 0.0])
        self.smoothed_force = np.zeros(3, dtype=float)
        print(
            "[MuJoCo] Forge replay adapter: obs=27 actions=10 "
            f"control={1.0 / self.control_dt:.1f}Hz",
            flush=True,
        )

    @property
    def sim_steps_per_control_step(self) -> int:
        return max(1, int(round(self.control_dt / self.sim.config.sim_dt)))

    def _grasp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        thumb_pos, _ = self.sim.get_body_pose(self.thumb_body)
        index_pos, _ = self.sim.get_body_pose(self.index_body)
        _, ee_quat = self.sim.get_body_pose(self.ee_body)
        return 0.5 * (thumb_pos + index_pos), ee_quat

    def _initial_actions(self, grasp_pos: np.ndarray, grasp_quat: np.ndarray) -> np.ndarray:
        actions = np.zeros(self.num_actions, dtype=float)
        actions[:3] = (grasp_pos - self.fixed_tip_pos) / self.position_action_bounds
        relative_quat = _quat_multiply(_quat_conjugate(self.ee_base_quat), grasp_quat)
        relative_yaw = _euler_xyz_from_quat(relative_quat)[2]
        if relative_yaw > math.pi / 2.0:
            relative_yaw -= 2.0 * math.pi
        if relative_yaw < -math.pi:
            relative_yaw += 2.0 * math.pi
        actions[5] = (relative_yaw + math.pi) / math.radians(270.0) * 2.0 - 1.0
        actions[6] = -1.0
        actions[8:] = -1.0
        actions[3] = float(self.cfg.get("initial_roll_action", -0.7))
        return np.clip(actions, -1.0, 1.0)

    def reset(self) -> None:
        self.sim.reset_scene()
        self.sim.set_robot_joint_pos_targets(self.reset_joint_pos)
        self.sim.set_robot_joint_positions(self.reset_joint_pos)
        grasp_pos, grasp_quat = self._grasp_pose()
        self.actions = self._initial_actions(grasp_pos, grasp_quat)
        self.prev_grasp_pos = grasp_pos.copy()
        self.prev_grasp_quat = grasp_quat.copy()
        self.smoothed_force.fill(0.0)

    def compute_observation(self) -> torch.Tensor:
        self.sim.mujoco.mj_forward(self.sim.mj_model, self.sim.mj_data)
        grasp_pos, grasp_quat = self._grasp_pose()
        linear_velocity = (grasp_pos - self.prev_grasp_pos) / self.control_dt
        quat_delta = _quat_multiply(grasp_quat, _quat_conjugate(self.prev_grasp_quat))
        angular_velocity = _rotation_vector(quat_delta) / self.control_dt
        angular_velocity[:2] = 0.0
        self.prev_grasp_pos = grasp_pos.copy()
        self.prev_grasp_quat = grasp_quat.copy()

        ee_body_id = self.sim.mj_model.body(self.ee_body).id
        external_force = np.asarray(self.sim.mj_data.cfrc_ext[ee_body_id, 3:6], dtype=float)
        alpha = self.force_smoothing_factor
        self.smoothed_force = alpha * external_force + (1.0 - alpha) * self.smoothed_force

        prev_actions = self.actions.copy()
        prev_actions[3:5] = 0.0
        obs = np.concatenate(
            [
                grasp_pos - self.fixed_tip_pos,
                grasp_quat,
                linear_velocity,
                angular_velocity,
                self.smoothed_force,
                np.array([self.force_threshold]),
                prev_actions,
            ]
        )
        if obs.shape != (self.num_observations,):
            raise RuntimeError(f"Expected Forge observation width 27, got {obs.shape}.")
        return torch.from_numpy(obs[None]).float().to(self.device)

    def should_reset_after_hand_drift(
        self,
        max_hand_object_distance: float | None,
        min_hand_z: float | None,
    ) -> tuple[bool, str]:
        grasp_pos, _ = self._grasp_pose()
        object_pos = self.sim.get_sim_state()["object_pos"]
        if max_hand_object_distance is not None:
            distance = float(np.linalg.norm(grasp_pos - object_pos))
            if distance > max_hand_object_distance:
                return True, f"grasp-object distance {distance:.3f} > {max_hand_object_distance:.3f}"
        if min_hand_z is not None and float(grasp_pos[2]) < min_hand_z:
            return True, f"grasp z {float(grasp_pos[2]):.3f} < {min_hand_z:.3f}"
        return False, ""

    def _pose_target(
        self, grasp_pos: np.ndarray, grasp_quat: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        desired_pos = self.fixed_tip_pos + self.actions[:3] * self.position_action_bounds
        position_delta = np.clip(
            desired_pos - grasp_pos,
            -self.position_action_thresholds,
            self.position_action_thresholds,
        )
        target_pos = grasp_pos + position_delta

        roll, pitch = self.actions[3:5]
        yaw = -math.pi + math.radians(270.0) * (self.actions[5] + 1.0) / 2.0
        desired_quat = _quat_multiply(
            self.ee_base_quat,
            _quat_from_euler_xyz(np.array([roll, pitch, yaw])),
        )
        rotation_delta = _rotation_vector(
            _quat_multiply(desired_quat, _quat_conjugate(grasp_quat))
        )
        rotation_delta = np.clip(
            rotation_delta,
            -self.rotation_action_thresholds,
            self.rotation_action_thresholds,
        )
        target_quat = _quat_multiply(_quat_from_rotation_vector(rotation_delta), grasp_quat)
        return target_pos, target_quat

    def _arm_joint_targets(
        self,
        grasp_pos: np.ndarray,
        grasp_quat: np.ndarray,
        target_pos: np.ndarray,
        target_quat: np.ndarray,
    ) -> np.ndarray:
        jac_pos = np.zeros((3, self.sim.mj_model.nv), dtype=float)
        jac_rot = np.zeros((3, self.sim.mj_model.nv), dtype=float)
        ee_body_id = self.sim.mj_model.body(self.ee_body).id
        self.sim.mujoco.mj_jac(
            self.sim.mj_model,
            self.sim.mj_data,
            jac_pos,
            jac_rot,
            grasp_pos,
            ee_body_id,
        )
        jacobian = np.vstack([jac_pos[:, self.arm_dof_ids], jac_rot[:, self.arm_dof_ids]])
        pose_error = np.concatenate(
            [
                target_pos - grasp_pos,
                _rotation_vector(_quat_multiply(target_quat, _quat_conjugate(grasp_quat))),
            ]
        )
        regularizer = (self.ik_damping**2) * np.eye(6)
        delta_q = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + regularizer,
            pose_error,
        )
        delta_q = np.clip(
            self.ik_gain * delta_q,
            -self.max_arm_target_step,
            self.max_arm_target_step,
        )

        sim_state = self.sim.get_sim_state()
        targets = sim_state["joint_positions"][:7] + delta_q
        for index, joint_name in enumerate(JOINT_NAMES[:7]):
            joint = self.sim.mj_model.joint(joint_name)
            if joint.limited[0]:
                targets[index] = np.clip(targets[index], joint.range[0], joint.range[1])
        return targets

    def step(self, action: torch.Tensor) -> None:
        raw_action = np.clip(action.detach().cpu().numpy().reshape(-1), -1.0, 1.0)
        self.actions = self.ema_factor * raw_action + (1.0 - self.ema_factor) * self.actions
        grasp_pos, grasp_quat = self._grasp_pose()
        target_pos, target_quat = self._pose_target(grasp_pos, grasp_quat)

        joint_targets = self.reset_joint_pos.copy()
        joint_targets[:7] = self._arm_joint_targets(
            grasp_pos,
            grasp_quat,
            target_pos,
            target_quat,
        )
        pinch_values = self.pinch_joint_ranges[:, 0] + 0.5 * (
            self.actions[-len(self.pinch_joint_indices) :] + 1.0
        ) * (self.pinch_joint_ranges[:, 1] - self.pinch_joint_ranges[:, 0])
        joint_targets[self.pinch_joint_indices] = pinch_values
        self.sim.set_robot_joint_pos_targets(joint_targets)

        for _ in range(self.sim_steps_per_control_step):
            self.sim.sim_step()
            if self.sim.viewer is not None:
                if self.visualize_keypoints or self.visualize_grasp_bounding_box:
                    _draw_debug_markers(
                        self.sim,
                        self.object_scales,
                        self.visualize_keypoints,
                        self.visualize_grasp_bounding_box,
                    )
                self.sim.viewer.sync()
