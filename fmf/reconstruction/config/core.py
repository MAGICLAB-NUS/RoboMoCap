"""Validated YAML experiment configs; paths in configs are relative to the repository root."""
import argparse
from copy import deepcopy
import math
from pathlib import Path

import yaml

METHOD = Path(__file__).resolve().parents[3]  # repository root
CONFIGS = METHOD / "fmf" / "configs" / "reconstruction"
BASE = CONFIGS / "core.yaml"

# Keep the training loop's internal names and historical checkpoint args compatible.
FIELDS = {
    "run": {"name": "name", "seed": "seed", "init": "init"},
    "model": {"mode": "mode"},
    "data": {"observations": "obs", "pair": "pair", "imu_set": "imu_set", "jitter": "jitter", "yaw_sampling_fraction": "yaw_sampling_fraction", "yaw_sampling_strategy": "yaw_sampling_strategy"},
    "trainer": {"devices": "devices", "epochs": "epochs", "max_steps": "steps", "batch_size": "bs",
                "accumulate_grad_batches": "accum", "workers": "workers", "group": "group",
                "eval_every": "eval_every", "ckpt_every": "ckpt_every",
                "stop_after_hours": "stop_after_hours", "val_windows": "val_windows", "quick": "quick",
                "freeze_base": "freeze_base"},
    "optimizer": {"lr": "lr", "weight_decay": "wd", "warmup_steps": "warmup"},
    "logging": {"project": "project", "entity": "entity", "group": "wandb_group"},
}


def _merge(base, updates, prefix=""):
    out = deepcopy(base)
    for key, value in updates.items():
        field = f"{prefix}{key}"
        if key not in base:
            raise ValueError(f"unknown config key: {field}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"{field} must be a mapping")
            out[key] = _merge(base[key], value, field + ".")
        else:
            out[key] = value
    return out


def _read(path, chain=()):
    path = Path(path).resolve()
    if path in chain:
        raise ValueError(f"config inheritance cycle: {path}")
    with path.open() as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"config must be a mapping: {path}")
    parent = raw.pop("extends", None)
    base = yaml.safe_load(BASE.read_text())
    if parent is not None:
        if not isinstance(parent, str) or not parent:
            raise ValueError("extends must be a nonempty YAML path")
        base = _read(path.parent / parent, (*chain, path))
    return _merge(base, raw)


def validate(config):
    """Reject typos, wrong scalar types and invalid training settings before data/GPU access."""
    c = _merge(yaml.safe_load(BASE.read_text()), config)
    integer = {
        "run.seed": 0, "model.d": 1, "model.layers": 1, "model.heads": 1, "model.ff": 1,
        "model.event_decoder_layers": 0, "trainer.devices": 1, "trainer.epochs": 0, "trainer.max_steps": 1, "trainer.batch_size": 1,
        "trainer.accumulate_grad_batches": 1, "trainer.workers": 0, "trainer.group": 1,
        "trainer.ckpt_every": 1, "trainer.val_windows": 1, "optimizer.warmup_steps": 1,
    }
    for field, lower in integer.items():
        section, key = field.split(".")
        v = c[section][key]
        if type(v) is not int or v < lower:
            raise ValueError(f"{field} must be an integer >= {lower}")
    v = c["trainer"]["eval_every"]
    if v is not None and (type(v) is not int or v < 1):
        raise ValueError("trainer.eval_every must be null or a positive integer")
    for section, key in (("run", "resume"), ("trainer", "quick"), ("trainer", "freeze_base"),
                         ("model", "residual_condition_on_prediction"), ("model", "separate_correction_gates")):
        if type(c[section][key]) is not bool:
            raise ValueError(f"{section}.{key} must be boolean")
    choices = {("data", "yaw_sampling_strategy"): ("balanced", "uniform"),
               ("model", "mode"): ("imu", "imu_geo", "app", "app_res"),
               ("model", "residual_gate"): ("learned", "fixed"),
               ("data", "pair"): ("eye", "front"), ("data", "imu_set"): ("both", "right", "left")}
    for (section, key), options in choices.items():
        if c[section][key] not in options:
            raise ValueError(f"{section}.{key} must be one of {options}")
    numeric = [("data", "yaw_sampling_fraction"), ("model", "dropout"), ("model", "residual_xy_scale"), ("data", "jitter"), ("trainer", "stop_after_hours"),
               ("optimizer", "lr"), ("optimizer", "weight_decay")]
    numeric += [("loss", k) for k in c["loss"]]
    for section, key in numeric:
        v = c[section][key]
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError(f"{section}.{key} must be a finite non-negative number")
    if not 0 <= c["model"]["dropout"] < 1 or c["optimizer"]["lr"] <= 0:
        raise ValueError("model.dropout must be < 1 and optimizer.lr must be > 0")
    if c["model"]["residual_xy_scale"] <= 0:
        raise ValueError("model.residual_xy_scale must be positive")
    if not 0 <= c["data"]["yaw_sampling_fraction"] < 1:
        raise ValueError("data.yaw_sampling_fraction must be in [0, 1)")
    if c["model"]["separate_correction_gates"] and c["model"]["mode"] != "app_res":
        raise ValueError("separate_correction_gates requires model.mode: app_res")
    if c["trainer"]["freeze_base"] and c["model"]["event_decoder_layers"]:
        raise ValueError("event decoder requires an unfrozen base")
    if c["trainer"]["freeze_base"]:
        if c["model"]["mode"] != "app_res":
            raise ValueError("trainer.freeze_base requires model.mode: app_res")
        if not c["run"]["init"]:
            raise ValueError("trainer.freeze_base requires run.init with a complete base checkpoint")
    if c["model"]["d"] % c["model"]["heads"] or (c["model"]["d"] // c["model"]["heads"]) % 2:
        raise ValueError("model.d must be divisible by model.heads with an even head dimension (RoPE)")
    for section, key in (("run", "name"), ("data", "observations"), ("logging", "project")):
        v = c[section][key]
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"{section}.{key} must be a nonempty string")
    if c["logging"]["entity"] is not None and not isinstance(c["logging"]["entity"], str):
        raise ValueError("logging.entity must be a string or null")
    name = c["run"]["name"]
    if name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError("run.name must be a single directory name")
    obs = c["data"]["observations"]
    if obs in (".", "..") or "/" in obs or "\\" in obs:
        raise ValueError("data.observations must be a single cache directory name")
    for section, key in (("run", "init"), ("logging", "group")):
        v = c[section][key]
        if v is not None and (not isinstance(v, str) or not v.strip()):
            raise ValueError(f"{section}.{key} must be null or a nonempty string")
    group = c["trainer"]["group"] if c["model"]["mode"] in ("app", "app_res") else 1
    if c["trainer"]["batch_size"] % group:
        raise ValueError("trainer.batch_size must be a multiple of trainer.group for video modes")
    if c["run"]["init"] is not None:
        c["run"]["init"] = str((METHOD / c["run"]["init"]).resolve())
    return c


def load_config(path):
    return validate(_read(path))


def as_namespace(config):
    values = {dest: config[section][key] for section, fields in FIELDS.items() for key, dest in fields.items()}
    values["no_resume"] = not config["run"]["resume"]
    return argparse.Namespace(**values)


def effective_config(config, args):
    """Include derived epoch step counts and quick-mode settings in the saved snapshot."""
    c = deepcopy(config)
    for section, fields in FIELDS.items():
        for key, source in fields.items():
            c[section][key] = getattr(args, source)
    return c


def resume_config(requested, state):
    """Restore scientific settings, including legacy checkpoints; allow job runtime changes."""
    if "config" in state:
        saved = deepcopy(state["config"])
    else:
        saved = yaml.safe_load(BASE.read_text())
        old = state["args"]
        for section, fields in FIELDS.items():
            for key, source in fields.items():
                if source in old:
                    saved[section][key] = old[source]
        saved["loss"].update(state.get("cfg", {}).get("loss_weights", {}))
        for key in ("step_xy", "step_yaw"):
            saved["loss"][key] = old.get(key + "_weight", state.get("cfg", {}).get("loss_weights", {}).get(key, 0.0))
    if saved["run"]["name"] != requested["run"]["name"]:
        raise ValueError("resume checkpoint run.name differs; use run.init with a new name to fine-tune")
    saved["run"]["resume"] = requested["run"]["resume"]
    for key in ("workers", "ckpt_every", "stop_after_hours"):
        saved["trainer"][key] = requested["trainer"][key]
    return validate(saved)


def write_config(config, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(yaml.safe_dump(config, sort_keys=False))
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect an FMF YAML config without loading the model")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-name", action="store_true", help="print only run.name (used by job scripts)")
    args = parser.parse_args()
    config = load_config(args.config)
    print(config["run"]["name"] if args.run_name else yaml.safe_dump(config, sort_keys=False), end="\n" if args.run_name else "")
