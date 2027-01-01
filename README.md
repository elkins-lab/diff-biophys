# diff-biophys

[![Tests](https://github.com/elkins-lab/diff-biophys/actions/workflows/test.yml/badge.svg)](https://github.com/elkins-lab/diff-biophys/actions/workflows/test.yml)
[![PyPI version](https://img.shields.io/pypi/v/diff-biophys.svg)](https://pypi.org/project/diff-biophys/)
[![Python versions](https://img.shields.io/pypi/pyversions/diff-biophys.svg)](https://pypi.org/project/diff-biophys/)
[![codecov](https://codecov.io/gh/elkins-lab/diff-biophys/branch/main/graph/badge.svg)](https://codecov.io/gh/elkins-lab/diff-biophys)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/13178/badge)](https://www.bestpractices.dev/projects/13178)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20673558-blue)](https://doi.org/10.5281/zenodo.20673558)

**Use NMR and SAXS data as a loss function for protein structures, in JAX or PyTorch.**

diff-biophys calculates what an experiment should measure for a given structure, and the exact gradient with respect to the atomic positions. Use it to score a model against data, refine it, or train a neural network on experimental measurements.

```bash
pip install diff-biophys
```

## Example

Score a protein structure against measured N–H residual dipolar couplings (RDCs), and get the gradient. First download the structure and the data:

```bash
curl -O https://files.rcsb.org/download/2KUT.pdb
curl -O https://raw.githubusercontent.com/elkins-lab/diff-biophys/main/examples/readme/rdc_GmR58A.tsv
```

```python
import jax
from diff_biophys.geometry import get_backbone_coords, get_residue_info, load_pdb_model
from diff_biophys.nmr import load_rdc_table, make_rdc_refinement_fns

model = load_pdb_model("2KUT.pdb")
coords = get_backbone_coords(model)
res_ids, _ = get_residue_info(model)
rdc = load_rdc_table("rdc_GmR58A.tsv")["LIST_1"]

loss_fn, q_factor, fit_tensor, _ = make_rdc_refinement_fns(rdc["res_id"], rdc["rdc"], res_ids)
print(q_factor(coords))  # about 0.04; 0 is a perfect fit

loss, grad = jax.value_and_grad(loss_fn)(coords, fit_tensor(coords))  # grad: one 3D vector per atom
```

![Measured against calculated couplings for the protein GmR58A in three alignment media. Points lie close to the diagonal, with Q-factors of 0.04, 0.25 and 0.03.](https://raw.githubusercontent.com/elkins-lab/diff-biophys/main/docs/images/rdc_fit.png)

*Measured and calculated couplings for GmR58A (PDB 2KUT, BMRB 16746) in three alignment media. Only the five alignment parameters are fitted for each. The structure was probably refined against these data, so this checks the calculation; it is not a prediction. [Code for this figure](https://github.com/elkins-lab/diff-biophys/blob/main/examples/readme/make_figure.py).*

### In PyTorch

Install with `pip install "diff-biophys[torch]"`, then wrap any JAX function that returns a single array:

```python
import torch
from diff_biophys.torch_interop import jax_to_torch

tensor = fit_tensor(coords)
rdc_loss = jax_to_torch(lambda xyz: loss_fn(xyz, tensor))

xyz = torch.tensor(coords.tolist(), requires_grad=True)  # or the output of your model
rdc_loss(xyz).backward()
```

## What it calculates

| Module | Observables | Checked against |
|---|---|---|
| [`nmr`](https://elkins-lab.github.io/diff-biophys/api/nmr/) | RDCs and alignment tensors, ³J couplings (Karplus), ring-current shifts, approximate Cα shifts | Measured RDCs, `synth-nmr`, physical constants |
| [`saxs`](https://elkins-lab.github.io/diff-biophys/api/saxs/) | Scattering curves (Debye), with excluded volume and hydration shell | Analytical sphere, Guinier limit, [FoXS and measured data](https://elkins-lab.github.io/diff-biophys/validation/) |
| [`geometry`](https://elkins-lab.github.io/diff-biophys/api/geometry/) | Torsions to coordinates (NeRF), superposition (Kabsch), radius of gyration | Round trips, finite differences |
| [`cryo_em`](https://elkins-lab.github.io/diff-biophys/api/cd_and_cryoem/) | Fourier shell correlation | `synth-core` |
| [`cd`](https://elkins-lab.github.io/diff-biophys/api/cd_and_cryoem/) | Circular dichroism: ⚠️ **experimental, spectra are not physical yet** | – |

`Ensemble` averages any of these over several conformations.

## Before you refine a structure

diff-biophys calculates observables. It is not a force field, and nothing in it stops atoms from clashing. A free backbone fitted to a few dozen RDCs will always overfit: the Q-factor falls, but the structure doesn't improve. Combine these losses with a structure-prediction model, a force field or restraints. See [when refinement works, and when it overfits](https://elkins-lab.github.io/diff-biophys/limitations/).

## Tutorials

These run in your browser:

| Tutorial | For |
|---|---|
| [Hello, gradient descent](https://colab.research.google.com/github/elkins-lab/diff-biophys/blob/main/examples/interactive_tutorials/01_hello_gradient_descent.ipynb) | Students; no biology needed |
| [NMR fundamentals](https://colab.research.google.com/github/elkins-lab/diff-biophys/blob/main/examples/interactive_tutorials/02_nmr_fundamentals.ipynb) | Biology and chemistry students |
| [CD spectroscopy](https://colab.research.google.com/github/elkins-lab/diff-biophys/blob/main/examples/interactive_tutorials/03_cd_spectroscopy.ipynb) (experimental) | Biology and chemistry students |
| [From NMR data to a helix](https://colab.research.google.com/github/elkins-lab/diff-biophys/blob/main/examples/interactive_tutorials/04_protein_folding_nerf.ipynb) | Biology and chemistry students |
| [Hybrid refinement](https://colab.research.google.com/github/elkins-lab/diff-biophys/blob/main/examples/interactive_tutorials/05_hybrid_refinement_pdb.ipynb) | Researchers |
| [Fitting a real SAXS curve](https://colab.research.google.com/github/elkins-lab/diff-biophys/blob/main/examples/interactive_tutorials/diff_biophys_showcase.ipynb) | Researchers |
| [Cryo-EM maps and the Fourier shell correlation](https://colab.research.google.com/github/elkins-lab/diff-biophys/blob/main/examples/interactive_tutorials/structure_refinement.ipynb) | Researchers |

## Documentation

- [Concepts](https://elkins-lab.github.io/diff-biophys/concepts/): NMR and SAXS for machine-learning engineers, and automatic differentiation for biologists
- [Use cases](https://elkins-lab.github.io/diff-biophys/use_cases/), [theory](https://elkins-lab.github.io/diff-biophys/theory/) and [benchmarks on real proteins](https://github.com/elkins-lab/diff-biophys/tree/main/benchmarks)
- [Changelog](https://github.com/elkins-lab/diff-biophys/blob/main/CHANGELOG.md)

For an NVIDIA GPU, install with `pip install "jax[cuda12]" diff-biophys`.

## Related projects

[synth-pdb](https://github.com/elkins-lab/synth-pdb), [synth-nmr](https://github.com/elkins-lab/synth-nmr) and [synth-saxs](https://github.com/elkins-lab/synth-saxs) generate synthetic structures and data. [diff-fret](https://github.com/elkins-lab/diff-fret), [diff-hdx](https://github.com/elkins-lab/diff-hdx) and [diff-epr](https://github.com/elkins-lab/diff-epr) cover other experiments. [diff-ensemble](https://github.com/elkins-lab/diff-ensemble), [torsion-tuner](https://github.com/elkins-lab/torsion-tuner) and [resonance-flow](https://github.com/elkins-lab/resonance-flow) build on diff-biophys.

## Contributing

Questions, bug reports and pull requests are welcome. See [CONTRIBUTING.md](https://github.com/elkins-lab/diff-biophys/blob/main/CONTRIBUTING.md).

## Citation

```bibtex
@software{diff_biophys,
  author  = {Elkins, George},
  title   = {diff-biophys: Differentiable biophysics kernels for JAX},
  year    = {2027},
  publisher = {Zenodo},
  version = {v0.4.0},
  doi     = {10.5281/zenodo.20673558},
  url     = {https://doi.org/10.5281/zenodo.20673558}
}
```

MIT License. See [LICENSE](https://github.com/elkins-lab/diff-biophys/blob/main/LICENSE).
