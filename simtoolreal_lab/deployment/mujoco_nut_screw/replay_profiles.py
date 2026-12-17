"""Config-driven policy replay profiles for the shared MuJoCo nut-screw scene."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml

from simtoolreal_lab.deployment.mujoco.policy_player import checkpoint_policy_dimensions


DEFAULT_REPLAY_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "replay_profiles.yaml"


def load_replay_profiles(path: Path) -> dict[str, dict]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Replay profile config not found: {path}")
    with path.open() as stream:
        config = yaml.safe_load(stream)
    profiles = config.get("profiles") if isinstance(config, dict) else None
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError(f"Replay config must contain a non-empty 'profiles' mapping: {path}")
    return _resolve_profile_inheritance(profiles)


def _resolve_profile_inheritance(profiles: dict[str, dict]) -> dict[str, dict]:
    resolved: dict[str, dict] = {}
    resolving: set[str] = set()

    def resolve(name: str) -> dict:
        if name in resolved:
            return resolved[name]
        if name in resolving:
            raise ValueError(f"Circular replay profile inheritance involving '{name}'.")
        if name not in profiles:
            raise KeyError(f"Replay profile extends unknown profile '{name}'.")

        profile = profiles[name]
        if not isinstance(profile, dict):
            raise ValueError(f"Replay profile '{name}' must be a mapping.")

        resolving.add(name)
        parent_name = profile.get("extends")
        child = {key: value for key, value in profile.items() if key != "extends"}
        if parent_name is None:
            merged = deepcopy(child)
        else:
            if not isinstance(parent_name, str):
                raise ValueError(f"Replay profile '{name}' has a non-string 'extends' value.")
            merged = _deep_merge(resolve(parent_name), child)
        resolving.remove(name)
        resolved[name] = merged
        return merged

    for profile_name in profiles:
        resolve(profile_name)
    return resolved


def _deep_merge(base: dict, override: dict) -> dict:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def select_replay_profile(
    profiles: dict[str, dict],
    profile_name: str,
    checkpoint_path: Path,
) -> tuple[str, dict, tuple[int, int]]:
    dimensions = checkpoint_policy_dimensions(checkpoint_path)
    if profile_name != "auto":
        if profile_name not in profiles:
            known = ", ".join(sorted(profiles))
            raise KeyError(f"Unknown replay profile '{profile_name}'. Known profiles: {known}")
        selected = profiles[profile_name]
        _validate_dimensions(profile_name, selected, dimensions)
        return profile_name, selected, dimensions

    matches = [
        (name, profile)
        for name, profile in profiles.items()
        if bool(profile.get("auto_select", True))
        if (
            int(profile.get("checkpoint_observation_dim", -1)),
            int(profile.get("checkpoint_action_dim", -1)),
        )
        == dimensions
    ]
    if len(matches) != 1:
        matched_names = ", ".join(name for name, _ in matches) or "none"
        raise ValueError(
            f"Could not select one replay profile for checkpoint dimensions "
            f"obs={dimensions[0]}, actions={dimensions[1]}; matches: {matched_names}. "
            "Pass --replay-profile explicitly or extend the replay config."
        )
    name, profile = matches[0]
    return name, profile, dimensions


def _validate_dimensions(name: str, profile: dict, actual: tuple[int, int]) -> None:
    expected = (
        int(profile["checkpoint_observation_dim"]),
        int(profile["checkpoint_action_dim"]),
    )
    if expected != actual:
        raise ValueError(
            f"Replay profile '{name}' expects obs/actions={expected}, "
            f"but the checkpoint contains {actual}."
        )
