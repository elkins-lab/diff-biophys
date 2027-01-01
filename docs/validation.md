# SAXS Validation

This page compares `debye_saxs` with [FoXS](https://salilab.org/foxs) and with measured data of four proteins from [SASBDB](https://www.sasbdb.org/). The script, the FoXS output and the commands are in [`benchmarks/SAXS`](https://github.com/elkins-lab/diff-biophys/tree/main/benchmarks/SAXS).

**In short**

- The Debye sum agrees with the exact calculation of FoXS to better than 1 part in 10 million.
- With the default volumes, `debye_saxs` does not fit measured data well. Scale the volumes to the data, as FoXS and CRYSOL do.
- With scaled volumes, the fit is close to that of FoXS for two of the four proteins, and worse for carbonic anhydrase 2. It is poor for serum albumin, because `diff-biophys` has no hydration shell.

## The Debye sum

Both programs used the same atoms (hydrogens included), form factors and displaced volumes, without a hydration shell. With the solvent term of FoXS, the largest relative difference for $q \le 0.5$ 1/Å was:

| Structure | Atoms | Largest difference |
|---|--:|--:|
| Ubiquitin (1UBQ) | 1,231 | 2 × 10⁻⁸ |
| Lysozyme (1AKI) | 1,960 | 4 × 10⁻⁸ |
| Carbonic anhydrase 2 | 4,033 | 4 × 10⁻⁸ |

This is in double precision. In single precision, the default of JAX, the profiles change by about 3 parts in a million.

### The solvent term differs from FoXS
`debye_saxs` describes the solvent displaced by an atom of volume $V$ as

$$\rho_0 V \exp\left(-\frac{q^2 V^{2/3}}{4\pi}\right)$$

This is the Fourier transform of the Gaussian of Fraser *et al.* (1978). FoXS has $16\pi$ in place of $4\pi$, so its solvent term falls off more slowly. Without any fitting, this makes the intensity of `debye_saxs` 8–11% higher at $q$ = 0.2 1/Å.

[Lytje and Pedersen (2025)](https://doi.org/10.1107/S160057672500562X) derived the term independently. They report that the code of CRYSOL and Pepsi-SAXS is free of the errors in the published formulas, and that the FoXS term deviates from the derived one.

The correct Fourier transform does not guarantee a better fit. With the default volumes, the FoXS term fits all four data sets below better (χ² of 18.4, 12.8, 5.9 and 244). A narrower Gaussian displaces more solvent at high $q$, which partly makes up for volumes that are too small.

## Measured data

The score is the reduced χ² for $q \le 0.3$ 1/Å, after fitting a scale and a constant background. A value of 1 means that the difference is as large as the measurement error. Compare values only within a row, because the errors of the data sets differ a lot.

- **Default**: `debye_saxs` with `VOLUMES`.
- **Scaled**: all volumes multiplied by one factor, fitted between 0.86 and 1.16. The upper limit is that of FoXS, which allows 5% for the radius.
- **FoXS**: version 2.26 with its default settings, which fit the volume and the hydration shell.

| Protein | Data | Default | Scaled | Factor | FoXS |
|---|---|--:|--:|--:|--:|
| Ubiquitin | [SASDAQ2](https://www.sasbdb.org/data/SASDAQ2/) | 24.7 | 17.0 | 1.12 | 14.9 |
| Lysozyme | [SASDPT4](https://www.sasbdb.org/data/SASDPT4/) | 50.0 | 9.1 | 1.07 | 12.1 |
| Carbonic anhydrase 2 | [SASDFP8](https://www.sasbdb.org/data/SASDFP8/) | 12.3 | 2.6 | 1.11 | 1.0 |
| Serum albumin | [SASDBT4](https://www.sasbdb.org/data/SASDBT4/) | 288 | 128 | 1.16 (limit) | 10.4 |

![Measured SAXS curves of four proteins with the fits of FoXS and diff-biophys, and the errors of both fits](images/saxs_validation.png)

*Measured intensity (grey) with the fits of FoXS and of `debye_saxs` with scaled volumes. The lower panels show the error of each fit, averaged in steps of 0.01 1/Å. For ubiquitin, the errors above 0.28 1/Å are outside the panel.*

### Right and wrong structures
Each data set was also fitted with the other three structures, with the same freedom to scale the volumes.

| Data | Right structure | Best wrong structure |
|---|--:|--:|
| Ubiquitin | 17.0 | 45 (lysozyme) |
| Lysozyme | 9.1 | 3,030 (ubiquitin) |
| Carbonic anhydrase 2 | 2.6 | 1,129 (lysozyme) |
| Serum albumin | 128 | 16,383 (carbonic anhydrase 2) |

The right structure always fits best. This is an easy test, because the four proteins differ in size. It does not show that the data can tell apart similar conformations.

## What this means for refinement

- **Fit the volume scale together with the coordinates**, or determine it first with the starting structure. Otherwise the coordinates change to make up for a wrong solvent term.
- **Include hydrogens**, either as atoms or added to the form factors of the heavy atoms. The volumes of Fraser assume them.
- **Limit the range of $q$.** Even with scaled volumes, the error near the minimum of the curve reaches 16% for ubiquitin, 23% for carbonic anhydrase 2 and 36% for serum albumin, and 63% for ubiquitin at $q$ = 0.3 1/Å. Serum albumin has errors of 9% already at $q$ = 0.1 1/Å. Only lysozyme stays within 2% for $q$ > 0.01 1/Å.
- **Check the final structure with FoXS or CRYSOL.** Both model the hydration shell.

```python
import jax.numpy as jnp
from diff_biophys.saxs.kernels import VOLUMES, debye_saxs

volumes = jnp.array([VOLUMES[e] for e in elements])

# q, form_factors, measured and sigma are JAX arrays
def saxs_loss(params):
    model = debye_saxs(params["coords"], q, form_factors, volumes=params["volume_scale"] * volumes)
    design = jnp.stack([model, jnp.ones_like(model)], axis=1) / sigma[:, None]
    scale_and_background = jnp.linalg.lstsq(design, measured / sigma)[0]
    return jnp.mean((design @ scale_and_background - measured / sigma) ** 2)
```

## Limits of this comparison

- Four proteins are a small sample. They were chosen because the data were at hand, not at random.
- CRYSOL was not run. [The validation of synth-saxs](https://github.com/elkins-lab/synth-saxs/blob/main/docs/validation.md) includes published CRYSOL fits for 11 proteins.
- FoXS adds hydrogens to the form factors of the heavy atoms. `debye_saxs` used explicit hydrogens, placed by [hydride](https://hydride.biotite-python.org/).
- The zinc ion of carbonic anhydrase 2 was left out for `debye_saxs`, and for FoXS in this fit as well.
