from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_config(name, config_dir=CONFIG_DIR):
    return yaml.safe_load((Path(config_dir) / f"{name}.yaml").read_text(encoding="utf-8"))
