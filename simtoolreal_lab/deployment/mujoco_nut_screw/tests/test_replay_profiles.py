from unittest.mock import patch

from simtoolreal_lab.deployment.mujoco_nut_screw.replay_profiles import (
    DEFAULT_REPLAY_CONFIG_PATH,
    load_replay_profiles,
    select_replay_profile,
)


def test_kinematic_forge_profile_inherits_physical_profile() -> None:
    profiles = load_replay_profiles(DEFAULT_REPLAY_CONFIG_PATH)
    physical = profiles["forge_kuka_pinch_thread"]
    kinematic = profiles["forge_kuka_pinch_thread_simtoolreal_constraint"]

    assert physical["scene"]["screwing_kinematic_constraint"] is False
    assert kinematic["scene"]["screwing_kinematic_constraint"] is True
    assert kinematic["scene"]["screwing_thread_length"] == 0.025
    assert kinematic["forge"] == physical["forge"]
    assert kinematic["auto_select"] is False


@patch(
    "simtoolreal_lab.deployment.mujoco_nut_screw.replay_profiles.checkpoint_policy_dimensions",
    return_value=(27, 10),
)
def test_auto_selection_ignores_explicit_comparison_profile(_checkpoint_dimensions) -> None:
    profiles = load_replay_profiles(DEFAULT_REPLAY_CONFIG_PATH)

    name, _, dimensions = select_replay_profile(profiles, "auto", DEFAULT_REPLAY_CONFIG_PATH)

    assert name == "forge_kuka_pinch_thread"
    assert dimensions == (27, 10)
