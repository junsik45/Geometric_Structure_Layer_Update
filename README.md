# Layer-Update Geometry: Core Reproducibility Package

This repository contains the **core code needed to reproduce the main experiments and four central figures** from the paper:

**On the Geometric Structure of Layer Updates in Deep Language Models**

It is a **core reproducibility package**, not the full internal research codebase.  
In particular, it includes the scripts needed to reproduce:

- the main layer-update sweep results,
- the local MLP baseline comparison,
- the orthogonal residual probe,
- the primary geometry/behavior figures built from these results.

It does **not** include every auxiliary script, exploratory artifact, or all secondary figures used during development.

## Contents

- `pythia_diag-Large.py`  
  Main experiment driver for the tokenwise approximation sweep.

- `run_batch.sh`  
  Batch launcher for the released core sweep configuration.

- `analyze_plots.py`  
  Aggregates sweep outputs and prepares processed summaries for plotting/analysis.

- `standalone_local_mlp_baseline.py`  
  Runs the local MLP baseline and writes summary files used for tangential/geometry-behavior plots.

- `plots_tangential.py`  
  Generates the tangential / local-MLP-based plots from the MLP baseline outputs.

- `orthogonal_residual_probe.py`  
  Runs the orthogonal residual probe experiment.

- `environment.yml`  
  Conda environment specification used for the released package.

---

## Scope of this release

This release reproduces the **core experimental story** of the paper:

1. **Main sweep**  
   Restricted tokenwise fitting across models/layers and summary analysis.

2. **Local MLP baseline**  
   Comparison between linear tokenwise fits and expressive local nonlinear fits.

3. **Orthogonal residual probe**  
   Evaluation of residual components relative to the tokenwise subspace.

4. **Core plots / central figures**  
   The main geometry/behavior figures derived from the above experiments.

This package is intended to make the **main claims of the paper reproducible**.  
It is not intended to reproduce every exploratory run, every intermediate artifact, or every auxiliary figure from the full development repository.

---

## Environment setup

We recommend using Conda:

```bash
conda env create -f environment.yml
conda activate <ENV_NAME>
```
The released environment file is intentionally minimal.
If your system requires a CUDA-specific PyTorch build, please install the appropriate `torch` package for your platform after creating the environment.

## Reproducing the main sweep

Run the released batch configuration:

```bash
bash run_batch.sh
```
This launches the core sweep through:

- `run_batch.sh`
- `pythia_diag-Large.py`

Outputs are written under the configured results directory (expected: `results_v2/`).

After the sweep finishes, aggregate the outputs:

```bash
python analyze_plots.py
```

This prepares processed summaries for the main analysis pipeline.

## Reproducing the local MLP baseline

Run the local MLP baseline:

```bash
python standalone_local_mlp_baseline.py --help
```

Use the same arguments/configuration as in the paper setup.
This script writes summary files such as:

- `summary.json`
- `anchor_results.csv`

and, when tangential outputs are enabled, also writes:

- `tangential_summary.json`
- `tangential_rows.csv`
- `tangential_metrics.npz`

Then generate the corresponding plots:

```bash
python plots_tangential.py --run-dir <MLP_RUN_DIR>
```

where `<MLP_RUN_DIR>` is the output directory produced by `standalone_local_mlp_baseline.py`.

## Reproducing the orthogonal residual probe

Run:

```bash
python orthogonal_residual_probe.py --help
```

Use the released configuration corresponding to the paper’s orthogonal residual probe experiment.

This script reproduces the residual-subspace analysis discussed in the paper.

## Expected workflow

The intended order is:

1. Create environment
2. Run the main sweep
3. Aggregate sweep outputs with `analyze_plots.py`
4. Run the local MLP baseline
5. Generate tangential / MLP comparison plots
6. Run the orthogonal residual probe

## Extending the sweep manually

The provided `run_batch.sh` corresponds to the released core sweep configuration.

To run additional sweep settings, edit the relevant model/source lists inside `run_batch.sh` and then rerun:

```bash
bash run_batch.sh
```

In particular, users can extend the released configuration by enabling or modifying:
- model groups,
- source lists,
- output directories,
- or other experiment arguments passed to `pythia_diag-Large.py`.

## Notes on reproducibility

- The released package is designed to reproduce the **main experimental results and central figures**.
- Some scripts and artifacts from the original research workflow are intentionally omitted if they were:
  - exploratory,
  - cluster-specific,
  - debugging-only,
  - or not required for the central claims of the paper.
- Paths, hardware settings, and runtime may need minor adjustment depending on the local environment.

## Citation

If you use this code, please cite the associated paper:

**On the Geometric Structure of Layer Updates in Deep Language Models**

## Contact

For questions about this reproducibility package, please contact the authors through the paper / repository contact information.
