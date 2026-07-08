from __future__ import annotations

import runpy
import sys
from pathlib import Path


DEFAULT_TASK = "OpenHomie-Elf3-Homie-Direct-v0"
ISAACLAB_TRAIN_RELATIVE_PATH = "scripts/reinforcement_learning/rsl_rl/train.py"
DEFAULT_ISAACLAB_ROOT = Path("/home/pc/DavidHong/code/IsaacLab-main")


def _add_extension_to_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    package_root = repo_root / "isaaclab_ext" / "source" / "openhomie_isaaclab"
    sys.path.insert(0, str(package_root))
    return repo_root


def _insert_default_task():
    if "--task" not in sys.argv:
        sys.argv.extend(["--task", DEFAULT_TASK])


def main():
    _add_extension_to_path()
    import openhomie_isaaclab.tasks.locomotion.elf3  # noqa: F401

    _insert_default_task()
    train_script = DEFAULT_ISAACLAB_ROOT / ISAACLAB_TRAIN_RELATIVE_PATH
    sys.path.insert(0, str(train_script.parent))
    sys.argv[0] = str(train_script)
    runpy.run_path(str(train_script), run_name="__main__")


if __name__ == "__main__":
    main()
