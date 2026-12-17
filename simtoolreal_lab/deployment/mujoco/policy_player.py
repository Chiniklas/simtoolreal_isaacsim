"""Small RL-Games player wrapper for no-ROS sim2sim deployment."""

from __future__ import annotations

import os
import pathlib
import sys
from typing import Optional

import numpy as np
import torch
import yaml
from gym import spaces
from omegaconf import OmegaConf


VENDORED_RL_GAMES = pathlib.Path(__file__).resolve().parents[2] / "rl_games"


def _checkpoint_state(checkpoint_path: str | pathlib.Path) -> dict:
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if 0 in checkpoint:
        checkpoint = checkpoint[0]
    return checkpoint


def _activate_rl_games_backend(backend: str) -> None:
    vendored_path = str(VENDORED_RL_GAMES)
    sys.path[:] = [entry for entry in sys.path if entry != vendored_path]
    if backend == "vendored":
        if not VENDORED_RL_GAMES.is_dir():
            raise FileNotFoundError(f"Vendored RL-Games package not found: {VENDORED_RL_GAMES}")
        sys.path.insert(0, vendored_path)
    elif backend != "installed":
        raise ValueError(f"Unknown RL-Games backend: {backend}")

    loaded_rl_games = sys.modules.get("rl_games")
    if loaded_rl_games is not None:
        loaded_path = pathlib.Path(loaded_rl_games.__file__).resolve()
        using_vendored = VENDORED_RL_GAMES.resolve() in loaded_path.parents
        if using_vendored != (backend == "vendored"):
            raise RuntimeError(
                f"RL-Games was already imported from {loaded_path}; cannot switch to {backend} "
                "inside the same process."
            )


def checkpoint_policy_dimensions(checkpoint_path: str | pathlib.Path) -> tuple[int, int]:
    """Return the normalized observation width and action width stored in a checkpoint."""
    checkpoint = _checkpoint_state(checkpoint_path)
    model_state = checkpoint.get("model", {})

    running_mean = model_state.get("running_mean_std.running_mean")
    if running_mean is None:
        raise KeyError(f"Checkpoint has no input normalizer metadata: {checkpoint_path}")

    action_bias = next(
        (value for name, value in model_state.items() if name.endswith("mu.bias")),
        None,
    )
    if action_bias is None:
        raise KeyError(f"Checkpoint has no policy action head metadata: {checkpoint_path}")

    return int(running_mean.numel()), int(action_bias.numel())


def _checkpoint_coef_id_count(checkpoint_path: Optional[str | pathlib.Path]) -> int | None:
    if checkpoint_path is None:
        return None

    checkpoint = _checkpoint_state(checkpoint_path)
    model_state = checkpoint.get("model", {})
    for name in ("a2c_network.extra_params", "a2c_network.sigma"):
        weight = model_state.get(name)
        if weight is not None and weight.ndim >= 2:
            return int(weight.shape[0])
    return None


def _checkpoint_agent_config_path(checkpoint_path: Optional[str | pathlib.Path]) -> pathlib.Path | None:
    if checkpoint_path is None:
        return None

    checkpoint_path = pathlib.Path(checkpoint_path).resolve()
    for parent in checkpoint_path.parents:
        agent_config_path = parent / "params" / "agent.yaml"
        if agent_config_path.is_file():
            return agent_config_path
    return None


def resolve_agent_config_path(
    checkpoint_path: str | pathlib.Path,
    config_path: Optional[str | pathlib.Path] = None,
) -> pathlib.Path:
    """Resolve an explicit config or the agent config stored beside a training run."""
    if config_path is not None:
        path = pathlib.Path(config_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Policy config not found: {path}")
        return path

    checkpoint_config = _checkpoint_agent_config_path(checkpoint_path)
    if checkpoint_config is None:
        raise FileNotFoundError(
            f"Could not find params/agent.yaml above checkpoint: {checkpoint_path}. "
            "Pass --config-path explicitly."
        )
    return checkpoint_config


def _register_omegaconf_resolvers() -> None:
    resolvers = {
        "eq": lambda x, y: str(x).lower() == str(y).lower(),
        "contains": lambda x, y: str(x).lower() in str(y).lower(),
        "if": lambda pred, a, b: a if pred else b,
        "resolve_default": lambda default, arg: default if arg == "" else arg,
        "eval": lambda x: eval(x),
    }
    for name, resolver in resolvers.items():
        if not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, resolver)


def _set_train_device(cfg: dict, device: Optional[str]) -> None:
    if device is None:
        return
    if "train" in cfg:
        train_cfg = cfg["train"]["params"]["config"]
        train_cfg["device"] = device
        train_cfg["device_name"] = device
    else:
        config = cfg["params"]["config"]
        config["device"] = device
        config["device_name"] = device


def read_cfg(
    config_path: str | pathlib.Path,
    device: Optional[str] = None,
    checkpoint_path: Optional[str | pathlib.Path] = None,
) -> dict:
    _register_omegaconf_resolvers()
    with open(config_path, "r") as f:
        raw_cfg = yaml.safe_load(f)
    cfg = OmegaConf.to_container(OmegaConf.create(raw_cfg), resolve=True)

    checkpoint_agent_config_path = _checkpoint_agent_config_path(checkpoint_path)
    if checkpoint_agent_config_path is not None:
        with open(checkpoint_agent_config_path, "r") as f:
            checkpoint_agent_cfg = yaml.safe_load(f)
        if "train" in cfg:
            cfg["train"] = checkpoint_agent_cfg
        else:
            cfg["params"] = checkpoint_agent_cfg["params"]

    _set_train_device(cfg, device)
    if device is not None:
        cfg["rl_device"] = device
        cfg["sim_device"] = device
    return cfg


class RlPlayer:
    """RL-Games player facade with the 140-observation / 29-action policy contract."""

    def __init__(
        self,
        num_observations: int,
        num_actions: int,
        config_path: str | pathlib.Path,
        checkpoint_path: Optional[str | pathlib.Path],
        device: str,
        num_envs: int = 1,
        rl_games_backend: str = "vendored",
    ) -> None:
        self.num_observations = num_observations
        self.num_actions = num_actions
        self.device = device
        self.num_envs = num_envs
        self.model_observation_width = (
            checkpoint_policy_dimensions(checkpoint_path)[0]
            if checkpoint_path is not None
            else num_observations
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(num_observations,), dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(num_actions,), dtype=np.float32)
        self.restored_env_state = None
        self.cfg = read_cfg(config_path=config_path, device=device, checkpoint_path=checkpoint_path)
        _activate_rl_games_backend(rl_games_backend)

        from rl_games.torch_runner import Runner

        from rl_games.common import env_configurations

        env_configurations.register(
            "rlgpu", {"env_creator": lambda **kwargs: self, "vecenv_type": "RLGPU"}
        )

        config = self.cfg["train"] if "train" in self.cfg else {"params": self.cfg["params"]}
        config["params"]["config"]["num_actors"] = num_envs
        if checkpoint_path is not None:
            config["params"]["load_checkpoint"] = True
            config["params"]["load_path"] = str(checkpoint_path)
        coef_id_count = _checkpoint_coef_id_count(checkpoint_path)
        if coef_id_count is not None:
            config["params"]["config"].setdefault("player", {})["coef_id_count"] = coef_id_count

        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        runner = Runner()
        runner.load(config)
        self.player = runner.create_player()
        self.player.init_rnn()
        self.player.has_batch_dimension = True
        self.player.batch_size = num_envs
        if checkpoint_path is not None:
            self.player.restore(str(checkpoint_path))

    def get_normalized_action(self, obs: torch.Tensor, deterministic_actions: bool = True) -> torch.Tensor:
        batch_size = obs.shape[0]
        if obs.shape != (batch_size, self.num_observations):
            raise ValueError(f"Expected obs shape {(batch_size, self.num_observations)}, got {obs.shape}.")

        # SAPO / mixed-exploration checkpoints expect the exploration-coefficient token.
        if getattr(self.player, "intr_reward_coef_embd", None) is not None:
            token = self.player.intr_reward_coef_embd
            if token.shape[0] != batch_size:
                token = token[:1].repeat(batch_size, 1)
            obs = torch.cat([obs, token.to(obs.device)], dim=1)
        elif self.model_observation_width == self.num_observations + 1:
            obs = torch.cat([obs, 50.0 + torch.zeros((batch_size, 1), device=obs.device)], dim=1)
        elif self.model_observation_width != self.num_observations:
            raise ValueError(
                f"Checkpoint expects {self.model_observation_width} normalized inputs, "
                f"but the replay adapter produced {self.num_observations}."
            )

        action = self.player.get_action(obs=obs, is_deterministic=deterministic_actions)
        return action.reshape(batch_size, self.num_actions)

    def reset(self) -> None:
        self.player.reset()

    def set_env_state(self, env_state) -> None:
        self.restored_env_state = env_state
