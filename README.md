# Deployable Explicit Dual-Surrogate Delta-Learning Force Fields

Source code, trained double-precision MACE checkpoints, zero-leakage molecular-graph split manifests, and analytical `CCSD(T)/cc-pVTZ` nuclear force benchmark accompanying the manuscript *"Deployable Explicit Dual-Surrogate $\Delta$-Learning Force Fields: Variance Mechanics, Asymmetric Compression, and Immunity to Coupled-Cluster Force Forgetting"*.

## 1. System Requirements

### Operating systems
* Linux (x86_64), Windows 10/11 (64-bit), or macOS 13+.

### Software dependencies
* Python `>= 3.10`
* `torch >= 2.1` and `mace-torch >= 0.3.6` (with `float64` support)
* `ase >= 3.22`, `numpy >= 1.24`, `scipy >= 1.10`, `pyyaml >= 6.0`
* Optional for raw dataset extraction and SDF torsion processing: `h5py >= 3.9`, `pyarrow >= 14.0`, `rdkit >= 2023.9`
* Optional for recomputing reference quantum-chemical nuclear gradients: `pyscf >= 2.4`

### Hardware requirements
* A standard desktop CPU (8 GB RAM) is sufficient to run the verification scripts, unit tests, single-point/force evaluations, and short NVE trajectories using the bundled checkpoints.
* Re-training full `ANI-1x` / `ANI-1ccx` models (`311,501` training configurations in `float64`) is intended for a CUDA-enabled GPU (16+ GB VRAM).

## 2. Installation

```bash
git clone https://github.com/ghorges/deployable-delta-mace.git
cd deployable-delta-mace
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[mace,data,dev]"
```

## 3. Quick Verification on CPU

No external downloads are needed to verify the inference engine, unit tests, and coupled-cluster force benchmark:

```bash
python scripts/run_demo.py --device cpu
python scripts/eval_ccsd_t_forces.py --device cpu
python scripts/verify_tables.py
pytest
```

* `scripts/run_demo.py` evaluates `FusedDeltaMACECalculator` (single neighbor-graph build and single reverse-mode autograd pass over $\hat{E}_{\mathrm{DFT}} + \hat{\Delta}$) against two separate MACE calculator passes, verifying IEEE-754 double-precision agreement (`|dE| < 1e-12 eV`, `max|dF| < 1e-12 eV/A`).
* `scripts/eval_ccsd_t_forces.py` evaluates the bundled checkpoints across all 15 unseen conformations (270 Cartesian force components) in `benchmarks/ccsd_t_cc_pvtz_forces.json`, reproducing the force MAE/RMSE values reported in Table 1 (`0.1337 eV/A` RMSE for `128L1 + 64L0`, `0.1453 eV/A` for `128L1 + 128L1`, and `0.1576 eV/A` for the upgraded `200-ep` base swap).
* `scripts/verify_tables.py` checks the centered variance-covariance decomposition identity, nested subset metadata, and zero graph overlap across the `389,447`-conformer split manifest (`manifests/molecular_graph_split.parquet`).

### Python / ASE interface

```python
from ase.io import read
from delta_mace import FusedDeltaMACECalculator

atoms = read("benchmarks/sample_druglike_conformers.xyz", index=0)
atoms.calc = FusedDeltaMACECalculator(
    dft_model_path="checkpoints/dft_base_128L1_swa200.model",
    delta_model_path="checkpoints/delta_head_128L1_comp20.model",
    device="auto",
    default_dtype="float64",
)

energy_eV = atoms.get_potential_energy()
forces_eV_A = atoms.get_forces()
```

## 4. Repository Layout

* `src/delta_mace/`:
  * `calculator.py`: `FusedDeltaMACECalculator`, `NaiveDeltaMACECalculator`, and `OracleDeltaCalculator`.
  * `data.py`: `ANI-1x` / `ANI-1ccx` HDF5 filtering, RDKit connectivity hashing, disjoint graph splitting, and train-only least-squares $E_0(Z)$ fitting.
  * `metrics.py`: Molecule-centered conformational variance-covariance decomposition, conformer MAE/CI aggregation, and torsional profile scoring.
* `checkpoints/`: Trained `float64` MACE models (`dft_base_128L1_swa20.model`, `dft_base_128L1_swa200.model`, `delta_head_64L0_scalar.model`, `delta_head_128L1_equiv.model`, and `delta_head_128L1_comp20.model`).
* `benchmarks/`: Analytical `PySCF` `CCSD(T)/cc-pVTZ` and `wB97X/6-31G*` nuclear forces on 15 unseen conformers (`.json` and `.xyz`), plus sample druglike conformers.
* `manifests/`: Canonical `molecular_graph_split.parquet` (`29,553` train / `3,748` valid / `3,818` test graphs), atomic $E_0$ reference JSONs, and nested subset (`1%` to `50%`) summaries.
* `configs/`: Declarative YAML training configurations for base DFT, scalar and equivariant $\Delta$ heads, `CC-TL`, and `Direct-CC`.
* `results/`: Archived evaluation summary (`benchmark_summary_metrics.json`).
* `scripts/`: Command-line drivers for data extraction, HDF5 sharding, training, force/torsion/conformer evaluation, and microcanonical NVE MD.
* `tests/`: Unit and integration test suite.

## 5. End-to-End Reproduction from Raw Public Datasets

1. **Extract zero-leakage molecular-graph XYZ splits and nested subsets** from the public `ANI-1x` / `ANI-1ccx` HDF5 archive (`ani1x-release.h5`, Smith et al., *Sci. Data* **2020**, *7*, 134; Figshare collection `10.6084/m9.figshare.c.4712477`):
   ```bash
   python scripts/prepare_ani_splits.py \
       --h5 /path/to/ani1x-release.h5 \
       --manifest manifests/molecular_graph_split.parquet \
       --out-dir data/processed/molecular_graph
   ```

2. **Build MACE HDF5 shards and neighbor statistics**:
   ```bash
   python scripts/build_mace_h5.py --target dft
   python scripts/build_mace_h5.py --target delta
   python scripts/build_mace_h5.py --target cc
   ```

3. **Train base, residual $\Delta$, `CC-TL`, or `Direct-CC` models**:
   ```bash
   python scripts/train_mace_route.py --config configs/dft_base_128L1_swa20.yaml --run-dir runs/dft_base_128L1
   python scripts/train_mace_route.py --config configs/delta_head_64L0.yaml --run-dir runs/delta_head_64L0
   ```

4. **Evaluate unseen-graph conformer energetics and variance-covariance decomposition**:
   ```bash
   python scripts/eval_conformer_and_variance.py \
       --cc-test-xyz data/processed/molecular_graph/xyz/cc_test.xyz \
       --dft-test-xyz data/processed/molecular_graph/xyz/dft_test.xyz \
       --manifest manifests/molecular_graph_split.parquet \
       --output-json results/conformer_eval.json
   ```

5. **Evaluate Genentech 45-fragment torsional scans** (`Sellers et al., J. Med. Chem. 2017`, single-point or `FixInternals` + `FIRE` constrained dihedral relaxation):
   ```bash
   python scripts/relax_genentech_torsions.py \
       --sdf /path/to/Genentech_torsion_benchmark.sdf \
       --dft-model checkpoints/dft_base_128L1_swa200.model \
       --delta-model checkpoints/delta_head_128L1_comp20.model \
       --relax \
       --output-json results/genentech_relaxed.json
   ```

6. **Run microcanonical (NVE) Velocity-Verlet dynamics**:
   ```bash
   python scripts/run_nve_md_benchmark.py \
       --xyz benchmarks/sample_druglike_conformers.xyz \
       --steps 2000 --dt-fs 0.5 --device cpu
   ```

## License

Released under the [MIT License](LICENSE).
