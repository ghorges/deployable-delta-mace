#!/usr/bin/env python3
"""Cross-platform MACE training driver translating declarative YAML configs into
`mace_run_train` invocations for DFT base, Delta head, CC-TL, and Direct-CC routes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_mace_train_cmd() -> list[str]:
    override = os.environ.get("MACE_BIN")
    if override:
        return [override]
    exe = shutil.which("mace_run_train")
    if exe:
        return [exe]
    return [sys.executable, "-m", "mace.cli.run_train"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch MACE training from a versioned YAML config.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML training configuration.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Output directory for checkpoints and logs.")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu", "mps"])
    parser.add_argument("--dry-run", action="store_true", help="Write command.json without launching training.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = REPO_ROOT

    dataset = str(cfg.get("prepared_dataset", cfg["dataset"]))

    def data_path(split: str) -> Path:
        token = "val" if split == "valid" and "prepared_dataset" in cfg else split
        return root / dataset.format(split=token)

    if not data_path("train").exists():
        raw_ds = str(cfg["dataset"])
        train_p, valid_p, test_p = (root / raw_ds.format(split=s) for s in ("train", "valid", "test"))
    else:
        train_p, valid_p, test_p = (data_path(s) for s in ("train", "valid", "test"))

    refs_path = (root / cfg["references"]).resolve()
    refs = json.loads(refs_path.read_text(encoding="utf-8"))["e0s_eV"]
    e0s = "{" + ", ".join(f"{k}: {v:.16g}" for k, v in sorted(refs.items(), key=lambda kv: int(kv[0]))) + "}"

    m = cfg["model_parameters"]
    t = cfg["training"]

    run_rel = args.run_dir if not args.run_dir.is_absolute() else args.run_dir.relative_to(root)
    cmd = [
        *resolve_mace_train_cmd(),
        f"--name={run_rel / 'model'}",
        f"--train_file={train_p}",
        f"--valid_file={valid_p}",
        f"--test_file={test_p}",
        f"--E0s={e0s}",
        f"--model={m.get('model', 'MACE')}",
        f"--correlation={m['correlation']}",
        f"--r_max={m['r_max']}",
        f"--forces_weight={t['forces_weight']}",
        f"--energy_weight={t['energy_weight']}",
        f"--batch_size={t['batch_size']}",
        f"--valid_batch_size={t['batch_size']}",
        f"--max_num_epochs={t['max_num_epochs']}",
        f"--patience={t['patience']}",
        "--scheduler_patience=15",
        "--eval_interval=1",
        "--error_table=PerAtomMAE",
        f"--default_dtype={m['default_dtype']}",
        f"--device={args.device}",
        f"--seed={cfg['seed']}",
        "--restart_latest",
        "--save_cpu",
    ]

    if m.get("hidden_irreps"):
        cmd.append(f"--hidden_irreps={m['hidden_irreps']}")
    else:
        if m.get("num_channels") is not None:
            cmd.append(f"--num_channels={m['num_channels']}")
        if m.get("max_L") is not None:
            cmd.append(f"--max_L={m['max_L']}")

    cmd.append(f"--num_interactions={m.get('num_interactions', 2)}")
    if t.get("lr") is not None:
        cmd.append(f"--lr={t['lr']}")
    if t.get("num_workers") is not None:
        cmd.append(f"--num_workers={int(t['num_workers'])}")
    if t.get("scaling"):
        cmd.append(f"--scaling={t['scaling']}")

    for flag in ("swa", "ema", "amsgrad"):
        if t.get(flag):
            cmd.append(f"--{flag}")
    for key in ("start_swa", "ema_decay", "swa_lr", "swa_energy_weight", "swa_forces_weight", "weight_decay"):
        if t.get(key) is not None:
            cmd.append(f"--{key}={t[key]}")

    if cfg.get("energy_key"):
        cmd.append(f"--energy_key={cfg['energy_key']}")
    if cfg.get("forces_key"):
        cmd.append(f"--forces_key={cfg['forces_key']}")
    if cfg.get("foundation_checkpoint"):
        fc = Path(cfg["foundation_checkpoint"])
        if not fc.is_absolute():
            fc = root / fc
        cmd.append(f"--foundation_model={fc}")

    if cfg.get("statistics_file"):
        stats = Path(cfg["statistics_file"])
        if not stats.is_absolute():
            stats = root / stats
        if stats.exists():
            cmd.append(f"--statistics_file={stats}")
            if m.get("scaling", t.get("scaling", "")) != "no_scaling":
                stats_obj = json.loads(stats.read_text(encoding="utf-8"))
                if stats_obj.get("mean") is not None:
                    cmd.append(f"--mean={stats_obj['mean']}")
                if stats_obj.get("std") is not None:
                    cmd.append(f"--std={stats_obj['std']}")

    cmd.extend([
        f"--log_dir={root}",
        f"--model_dir={root}",
        f"--checkpoints_dir={root}",
        f"--results_dir={root}",
    ])

    out_run_dir = root / run_rel
    out_run_dir.mkdir(parents=True, exist_ok=True)
    (out_run_dir / "command.json").write_text(json.dumps(cmd, indent=2), encoding="utf-8")
    print(" ".join(cmd))
    if args.dry_run:
        return 0
    return subprocess.call(cmd, cwd=root, env=os.environ.copy())


if __name__ == "__main__":
    raise SystemExit(main())
