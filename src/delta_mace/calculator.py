"""ASE calculators for explicit dual-surrogate Delta-MACE inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes


def _load_mace_module(model_path: str | Path, device: Any, dtype: Any) -> Any:
    import torch

    resolved = str(Path(model_path).expanduser().resolve())
    try:
        model = torch.load(resolved, map_location=device, weights_only=False)
    except TypeError:
        model = torch.load(resolved, map_location=device)
    model = model.to(device=device, dtype=dtype)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def _select_device(device: str) -> str:
    if device == "auto":
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class FusedDeltaMACECalculator(Calculator):
    """Dual-surrogate MACE calculator sharing a single neighbor graph and autograd pass."""

    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(
        self,
        dft_model_path: str | Path,
        delta_model_path: str | Path,
        *,
        device: str = "auto",
        default_dtype: str = "float64",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        import torch
        from mace import data
        from mace.tools import AtomicNumberTable, torch_geometric, torch_tools

        if default_dtype not in ("float64", "float32"):
            raise ValueError(f"Unsupported default_dtype={default_dtype!r}")

        self._torch = torch
        self._data_mod = data
        self._tg = torch_geometric
        self.device = torch_tools.init_device(_select_device(device))
        self.target_dtype = torch.float64 if default_dtype == "float64" else torch.float32

        self.dft_model = _load_mace_module(dft_model_path, self.device, self.target_dtype)
        self.delta_model = _load_mace_module(delta_model_path, self.device, self.target_dtype)

        r_dft = float(self.dft_model.r_max.detach().cpu().item())
        r_del = float(self.delta_model.r_max.detach().cpu().item())
        if abs(r_dft - r_del) > 1e-6:
            raise ValueError(f"Cutoff mismatch: base r_max={r_dft} vs delta r_max={r_del}")
        self.r_max = r_dft

        z_dft = [int(z) for z in self.dft_model.atomic_numbers]
        z_del = [int(z) for z in self.delta_model.atomic_numbers]
        if z_dft != z_del:
            raise ValueError(f"Element table mismatch: {z_dft} vs {z_del}")
        self.z_table = AtomicNumberTable(z_dft)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        if atoms is None:
            raise ValueError("atoms must not be None")

        torch = self._torch
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(self.target_dtype)
        try:
            cfg = self._data_mod.config_from_atoms(atoms)
            adata = self._data_mod.AtomicData.from_config(cfg, z_table=self.z_table, cutoff=self.r_max)
            batch = self._tg.batch.Batch.from_data_list([adata]).to(self.device)
            bdict = batch.to_dict()
            for key, val in list(bdict.items()):
                if torch.is_tensor(val) and val.is_floating_point():
                    bdict[key] = val.to(dtype=self.target_dtype)

            need_forces = properties is None or "forces" in properties
            if need_forces:
                bdict["positions"].requires_grad_(True)
                out_dft = self.dft_model(dict(bdict), compute_force=False)
                out_delta = self.delta_model(dict(bdict), compute_force=False)
                total_e = out_dft["energy"] + out_delta["energy"]
                grad = torch.autograd.grad(
                    outputs=[total_e.sum()],
                    inputs=[bdict["positions"]],
                    create_graph=False,
                    retain_graph=False,
                )[0]
                forces = -grad.detach().cpu().numpy()
            else:
                with torch.no_grad():
                    out_dft = self.dft_model(dict(bdict), compute_force=False)
                    out_delta = self.delta_model(dict(bdict), compute_force=False)
                    total_e = out_dft["energy"] + out_delta["energy"]
                forces = np.zeros((len(atoms), 3), dtype=np.float64)
        finally:
            torch.set_default_dtype(prev_dtype)

        e_val = float(total_e.detach().cpu().item())
        self.results["energy"] = e_val
        self.results["free_energy"] = e_val
        if need_forces:
            self.results["forces"] = forces

    def predict_batch(
        self,
        atoms_list: Sequence[Atoms],
        *,
        batch_size: int = 32,
        compute_forces: bool = False,
    ) -> dict[str, Any]:
        torch = self._torch
        energies_dft: list[float] = []
        energies_delta: list[float] = []
        forces_out: list[np.ndarray] = []

        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(self.target_dtype)
        try:
            data_list = [
                self._data_mod.AtomicData.from_config(
                    self._data_mod.config_from_atoms(at),
                    z_table=self.z_table,
                    cutoff=self.r_max,
                )
                for at in atoms_list
            ]
            for start in range(0, len(data_list), batch_size):
                chunk = data_list[start : start + batch_size]
                batch = self._tg.batch.Batch.from_data_list(chunk).to(self.device)
                bdict = batch.to_dict()
                for key, val in list(bdict.items()):
                    if torch.is_tensor(val) and val.is_floating_point():
                        bdict[key] = val.to(dtype=self.target_dtype)

                if compute_forces:
                    bdict["positions"].requires_grad_(True)
                    out_dft = self.dft_model(dict(bdict), compute_force=False)
                    out_delta = self.delta_model(dict(bdict), compute_force=False)
                    e_dft = out_dft["energy"]
                    e_del = out_delta["energy"]
                    total_e = e_dft + e_del
                    grad = torch.autograd.grad(
                        outputs=[total_e.sum()],
                        inputs=[bdict["positions"]],
                        create_graph=False,
                        retain_graph=False,
                    )[0]
                    f_np = -grad.detach().cpu().numpy()
                    ptr = bdict["ptr"].detach().cpu().numpy()
                    for k in range(len(ptr) - 1):
                        forces_out.append(f_np[ptr[k] : ptr[k + 1]].copy())
                else:
                    with torch.no_grad():
                        out_dft = self.dft_model(dict(bdict), compute_force=False)
                        out_delta = self.delta_model(dict(bdict), compute_force=False)
                        e_dft = out_dft["energy"]
                        e_del = out_delta["energy"]

                energies_dft.extend(e_dft.detach().cpu().numpy().astype(float).tolist())
                energies_delta.extend(e_del.detach().cpu().numpy().astype(float).tolist())
        finally:
            torch.set_default_dtype(prev_dtype)

        e_dft_arr = np.asarray(energies_dft, dtype=np.float64)
        e_del_arr = np.asarray(energies_delta, dtype=np.float64)
        result: dict[str, Any] = {
            "energy": e_dft_arr + e_del_arr,
            "energy_dft": e_dft_arr,
            "energy_delta": e_del_arr,
        }
        if compute_forces:
            result["forces"] = forces_out
        return result


class NaiveDeltaMACECalculator(Calculator):
    """Two-calculator reference wrapper running separate MACE passes for base and delta."""

    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(
        self,
        dft_model_path: str | Path,
        delta_model_path: str | Path,
        *,
        device: str = "auto",
        default_dtype: str = "float64",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        from mace.calculators import MACECalculator

        dev = _select_device(device)
        self.dft = MACECalculator(
            model_paths=str(Path(dft_model_path).expanduser().resolve()),
            device=dev,
            default_dtype=default_dtype,
        )
        self.delta = MACECalculator(
            model_paths=str(Path(delta_model_path).expanduser().resolve()),
            device=dev,
            default_dtype=default_dtype,
        )

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        if atoms is None:
            raise ValueError("atoms must not be None")
        dft_atoms = atoms.copy()
        dft_atoms.calc = self.dft
        delta_atoms = atoms.copy()
        delta_atoms.calc = self.delta
        energy = float(dft_atoms.get_potential_energy()) + float(delta_atoms.get_potential_energy())
        forces = np.asarray(dft_atoms.get_forces(), dtype=np.float64) + np.asarray(
            delta_atoms.get_forces(), dtype=np.float64
        )
        self.results["energy"] = energy
        self.results["free_energy"] = energy
        self.results["forces"] = forces


class OracleDeltaCalculator(Calculator):
    """Evaluation oracle combining reference DFT labels on Atoms with a Delta-MACE model."""

    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(
        self,
        delta_model_path: str | Path,
        *,
        energy_key: str = "REF_energy",
        forces_key: str = "REF_forces",
        device: str = "auto",
        default_dtype: str = "float64",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        from mace.calculators import MACECalculator

        dev = _select_device(device)
        self.delta = MACECalculator(
            model_paths=str(Path(delta_model_path).expanduser().resolve()),
            device=dev,
            default_dtype=default_dtype,
        )
        self.energy_key = energy_key
        self.forces_key = forces_key

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        if atoms is None:
            raise ValueError("atoms must not be None")
        delta_atoms = atoms.copy()
        delta_atoms.calc = self.delta
        energy = float(atoms.info[self.energy_key]) + float(delta_atoms.get_potential_energy())
        self.results["energy"] = energy
        self.results["free_energy"] = energy
        if self.forces_key in atoms.arrays:
            self.results["forces"] = np.asarray(atoms.arrays[self.forces_key], dtype=np.float64) + np.asarray(
                delta_atoms.get_forces(), dtype=np.float64
            )
