"""Elf3 HOMIE direct locomotion task."""

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover - lets static tests import the package without Isaac Lab deps.
    gym = None

from . import agents


if gym is not None:
    gym.register(
        id="OpenHomie-Elf3-Homie-Direct-v0",
        entry_point=f"{__name__}.elf3_homie_env:Elf3HomieEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.elf3_homie_env_cfg:Elf3HomieEnvCfg",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Elf3HomiePPORunnerCfg",
        },
    )
