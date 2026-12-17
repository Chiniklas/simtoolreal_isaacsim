# KUKA-SHARPA Forge Nut Threading

This task supports two nut-screw simulation modes with the same robot, policy
interface, M16 Factory assets, reset procedure, observations, actions, and
rewards. Select the mode with:

```text
--constraint-mode {forge,simtoolreal}
```

## Constraint Modes

| Mode | Bolt | Nut |
| --- | --- | --- |
| `forge` | Original Forge articulation dynamics, including gravity and no fixed-root override | Original Forge contact-driven rigid-body motion; no analytical concentric or thread constraint |
| `simtoolreal` | Fixed articulation root with gravity disabled | Contact-driven rotation projected onto the legacy world-Z screw path; roll/pitch are forced to zero and yaw produces axial travel using the M16 pitch |

`forge` preserves the behavior of the Forge reference task. In particular, it
does not silently stabilize or fix the bolt.

`simtoolreal` uses the harder analytical constraint from the SimToolReal
nut-screw task. The nut is not glued to the hand: finger contact must generate
its rotation. As in the legacy task, every projection discards the nut's reset
orientation, centers it on the screw in world XY, sets roll/pitch to zero, and
constructs orientation only from accumulated yaw about world Z. It then applies:

```text
axial_travel = -thread_pitch / (2*pi) * thread_angle
```

The two modes intentionally use the same Factory M16 assets. Substituting the
generated legacy assets would also change collision geometry and would no
longer be a constraint-only comparison.

## Replay

Run these commands from the repository root. Both commands replay one
environment with the same checkpoint; only the simulation mode changes.

### Forge Mode

```bash
PYTHONPATH=. python simtoolreal_lab/play_forge_rl_games.py \
  --task Isaac-Forge-NutThread-KukaPinchThread-v0 \
  --checkpoint /home/chi-zhang/projects/simtoolreal_isaacsim/simtoolreal_lab/tasks/sharpa_forgeUltra/logs/KukaForge-nutthread-run11-hard-constraint-2026-06-15_11-26-44/nn/ForgeKuka.pth \
  --num_envs 1 \
  --constraint-mode forge \
  --real-time
```

### SimToolReal Mode

```bash
PYTHONPATH=. python simtoolreal_lab/play_forge_rl_games.py \
  --task Isaac-Forge-NutThread-KukaPinchThread-v0 \
  --checkpoint /home/chi-zhang/projects/simtoolreal_isaacsim/simtoolreal_lab/tasks/sharpa_forgeUltra/logs/KukaForge-nutthread-run11-hard-constraint-2026-06-15_11-26-44/nn/ForgeKuka.pth \
  --num_envs 1 \
  --constraint-mode simtoolreal \
  --real-time
```

An explicit `--constraint-mode` overrides the value saved in the checkpoint
run's `params/env.yaml`. If the argument is omitted, replay uses the saved
`screwing_kinematic_constraint` value when available.

The old `--constraint-mode physical` spelling remains accepted as an alias for
`--constraint-mode forge`.

## Training

### Forge Mode

```bash
PYTHONPATH=. python simtoolreal_lab/train_forge_rl_games.py \
  --task Isaac-Forge-NutThread-KukaPinchThread-v0 \
  --constraint-mode forge \
  --num_envs 128 \
  --seed 0 \
  --device cuda:0 \
  --headless \
  --debug_rewards \
  --run_name run11-forge
```

### SimToolReal Mode

```bash
PYTHONPATH=. python simtoolreal_lab/train_forge_rl_games.py \
  --task Isaac-Forge-NutThread-KukaPinchThread-v0 \
  --constraint-mode simtoolreal \
  --num_envs 128 \
  --seed 0 \
  --device cuda:0 \
  --headless \
  --debug_rewards \
  --run_name run11-simtoolreal
```

Do not compare convergence by replaying one policy under both modes alone.
That is useful for visualization, but a controlled learning comparison requires
training a separate policy in each mode with the same seed and configuration.

## Diagnostics

The reward debug table reports:

- `bolt_tilt_deg`: bolt-axis tilt from world vertical.
- `nut_radial_err`: nut-center distance from the bolt axis.
- `nut_axis_err`: angular error between the nut and bolt axes.
- `nut_thread_progress`: analytical progress, available in `simtoolreal` mode.

In `simtoolreal` mode, bolt tilt, nut radial error, and nut axis error should
remain near zero. In `forge` mode, those quantities are physically unconstrained
and may increase under contact.

Training logs are written under:

```text
simtoolreal_lab/tasks/sharpa_forgeUltra/logs/
```

Hydra output is written under:

```text
simtoolreal_lab/tasks/sharpa_forgeUltra/outputs/
```
