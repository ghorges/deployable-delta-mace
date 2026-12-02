"""Dataset sanitization, molecular-graph split construction, and train-only E0 fitting."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

HA_TO_EV = 27.211386245988
SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O"}
MAX_VALENCE_DEGREE = {1: 1, 6: 4, 7: 4, 8: 2}

OFFICIAL_DFT_E0_EV: dict[str, float] = {
    "1": -13.62222753701504,
    "6": -1029.4130839658328,
    "7": -1484.8710358098756,
    "8": -2041.8396277138045,
}


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk_bytes):
            h.update(block)
    return h.hexdigest()


def infer_canonical_graph(numbers: np.ndarray, positions: np.ndarray) -> tuple[str | None, str]:
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    rw = Chem.RWMol()
    for z in numbers:
        rw.AddAtom(Chem.Atom(int(z)))
    mol = rw.GetMol()
    conf = Chem.Conformer(len(numbers))
    for idx, pos in enumerate(positions):
        conf.SetAtomPosition(idx, tuple(map(float, pos)))
    mol.AddConformer(conf)

    try:
        rdDetermineBonds.DetermineConnectivity(mol, charge=0)
    except Exception as exc:
        return None, f"connectivity_error:{type(exc).__name__}"

    if len(Chem.GetMolFrags(mol)) != 1:
        return None, "disconnected"
    for atom in mol.GetAtoms():
        max_deg = MAX_VALENCE_DEGREE.get(atom.GetAtomicNum())
        if max_deg is None or atom.GetDegree() < 1 or atom.GetDegree() > max_deg:
            return None, f"invalid_degree_Z{atom.GetAtomicNum()}_{atom.GetDegree()}"
    return Chem.MolToSmiles(mol, canonical=True), "accepted"


def assign_disjoint_graph_splits(rows: list[dict[str, Any]], seed: int = 20260828) -> None:
    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        buckets[str(row["graph_id"])].append(idx)

    keys = sorted(buckets.keys())
    random.Random(seed).shuffle(keys)
    total = len(rows)
    targets = {"train": int(0.8 * total), "valid": int(0.1 * total)}
    targets["test"] = total - targets["train"] - targets["valid"]
    assigned = {s: 0 for s in targets}

    for key in keys:
        split = min(targets, key=lambda name: assigned[name] / max(targets[name], 1))
        for idx in buckets[key]:
            rows[idx]["split"] = split
        assigned[split] += len(buckets[key])


def fit_atomic_e0_least_squares(
    h5_path: Path,
    train_rows: list[dict[str, Any]],
    target: str,
) -> dict[str, float]:
    import h5py

    if target == "dft":
        return OFFICIAL_DFT_E0_EV.copy()
    if target not in ("cc", "delta"):
        raise ValueError(f"Unsupported E0 target={target!r}")

    by_group: dict[str, list[int]] = defaultdict(list)
    for r in train_rows:
        by_group[str(r["group"])].append(int(r["index"]))

    with h5py.File(h5_path, "r") as h5:
        elements = sorted({int(z) for name in by_group for z in h5[name]["atomic_numbers"][()]})
        pos = {z: i for i, z in enumerate(elements)}
        xtx = np.zeros((len(elements), len(elements)), dtype=np.float64)
        xty = np.zeros(len(elements), dtype=np.float64)

        for name, indices in by_group.items():
            g = h5[name]
            z = np.asarray(g["atomic_numbers"][()], dtype=int)
            x = np.bincount([pos[int(v)] for v in z], minlength=len(elements)).astype(np.float64)
            idx = np.asarray(indices, dtype=int)
            dft = np.asarray(g["wb97x_dz.energy"][()], dtype=np.float64)[idx]
            cc = np.asarray(g["ccsd(t)_cbs.energy"][()], dtype=np.float64)[idx]
            y = (cc * HA_TO_EV) if target == "cc" else ((cc - dft) * HA_TO_EV)
            xtx += len(idx) * np.outer(x, x)
            xty += x * float(np.sum(y))

    coeff, *_ = np.linalg.lstsq(xtx, xty, rcond=None)
    return {str(z): float(v) for z, v in zip(elements, coeff)}


def write_extxyz_frame(
    fh,
    numbers: np.ndarray,
    coords: np.ndarray,
    energy_eV: float,
    forces_eV_A: np.ndarray | None,
    *,
    graph_id: str,
    source_group: str,
    source_index: int,
) -> None:
    props = "species:S:1:pos:R:3" + (":REF_forces:R:3" if forces_eV_A is not None else "")
    fh.write(
        f'{len(numbers)}\nProperties={props} REF_energy={energy_eV:.16g} '
        f'config_type=Default graph_id="{graph_id}" source_group="{source_group}" '
        f'source_index={source_index} pbc="F F F"\n'
    )
    for i, z in enumerate(numbers):
        sym = SYMBOLS.get(int(z), f"Z{int(z)}")
        xyz_str = " ".join(f"{v:.10f}" for v in coords[i])
        if forces_eV_A is not None:
            f_str = " ".join(f"{v:.10f}" for v in forces_eV_A[i])
            fh.write(f"{sym} {xyz_str} {f_str}\n")
        else:
            fh.write(f"{sym} {xyz_str}\n")


def _iter_paired_groups(h5) -> Iterable[tuple[str, Any]]:
    import h5py

    for name, grp in h5.items():
        if isinstance(grp, h5py.Group) and "coordinates" in grp:
            if "wb97x_dz.energy" in grp and "ccsd(t)_cbs.energy" in grp:
                yield name, grp


def build_molecular_graph_manifest(
    h5_path: Path,
    output_dir: Path,
    *,
    seed: int = 20260828,
    max_force_eV_per_A: float = 10.0,
) -> dict[str, Any]:
    import h5py
    import pyarrow as pa
    import pyarrow.parquet as pq

    accepted: list[dict[str, Any]] = []
    rejection_counts: dict[str, int] = defaultdict(int)
    source_configs = 0

    with h5py.File(h5_path, "r") as h5:
        for group_name, grp in sorted(_iter_paired_groups(h5), key=lambda kv: kv[0]):
            n_conf = int(grp["coordinates"].shape[0])
            dft_e = np.asarray(grp["wb97x_dz.energy"][()]).reshape(n_conf, -1)
            cc_e = np.asarray(grp["ccsd(t)_cbs.energy"][()]).reshape(n_conf, -1)
            valid_mask = np.isfinite(dft_e).all(axis=1) & np.isfinite(cc_e).all(axis=1)
            if not np.any(valid_mask):
                continue

            numbers = np.asarray(grp["atomic_numbers"][()], dtype=int)
            counts = defaultdict(int)
            for z in numbers.tolist():
                counts[int(z)] += 1
            comp = ";".join(f"{k}:{counts[k]}" for k in sorted(counts))
            coords_all = np.asarray(grp["coordinates"][()], dtype=np.float64)
            forces_all = np.asarray(grp["wb97x_dz.forces"][()], dtype=np.float64)

            for idx in np.flatnonzero(valid_mask):
                source_configs += 1
                max_f = float(np.max(np.linalg.norm(forces_all[int(idx)], axis=1)) * HA_TO_EV)
                if max_f > max_force_eV_per_A:
                    rejection_counts["force_filter"] += 1
                    continue
                smiles, status = infer_canonical_graph(numbers, coords_all[int(idx)])
                if smiles is None:
                    rejection_counts[status] += 1
                    continue
                gid = hashlib.sha256(smiles.encode("utf-8")).hexdigest()[:24]
                accepted.append({
                    "group": str(group_name),
                    "index": int(idx),
                    "num_atoms": int(len(numbers)),
                    "composition": comp,
                    "max_dft_force_eV_per_A": max_f,
                    "graph_smiles": smiles,
                    "graph_id": gid,
                    "status": "accepted",
                })

    assign_disjoint_graph_splits(accepted, seed=seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "molecular_graph_split.parquet"
    pq.write_table(pa.Table.from_pylist(accepted), manifest_path)

    graph_splits: dict[str, set[str]] = defaultdict(set)
    for r in accepted:
        graph_splits[r["graph_id"]].add(r["split"])
    leakage = sum(len(s) > 1 for s in graph_splits.values())
    if leakage != 0:
        raise RuntimeError(f"Graph leakage across splits: {leakage}")

    train_rows = [r for r in accepted if r["split"] == "train"]
    for target in ("dft", "cc", "delta"):
        e0s = fit_atomic_e0_least_squares(h5_path, train_rows, target)
        (output_dir / f"references_{target}.json").write_text(
            json.dumps({"target": target, "e0s_eV": e0s}, indent=2), encoding="utf-8"
        )

    report = {
        "seed": seed,
        "max_force_eV_per_A": max_force_eV_per_A,
        "source_configurations": source_configs,
        "accepted_configurations": len(accepted),
        "unique_graphs": len(graph_splits),
        "split_configurations": {
            sp: sum(r["split"] == sp for r in accepted) for sp in ("train", "valid", "test")
        },
        "split_graphs": {
            sp: len({r["graph_id"] for r in accepted if r["split"] == sp})
            for sp in ("train", "valid", "test")
        },
        "graph_split_leakage_count": leakage,
        "manifest_sha256": sha256_file(manifest_path),
        "rejection_reasons": dict(sorted(rejection_counts.items())),
    }
    (output_dir / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build molecular-graph split manifest from paired ANI HDF5.")
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260828)
    parser.add_argument("--max-force-ev-per-a", type=float, default=10.0)
    args = parser.parse_args(argv)
    rep = build_molecular_graph_manifest(
        args.h5, args.out, seed=args.seed, max_force_eV_per_A=args.max_force_ev_per_a
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
