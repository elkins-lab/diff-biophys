# SAXS Validation

This page compares `debye_saxs` with [FoXS](https://salilab.org/foxs) and with measured data of six proteins from [SASBDB](https://www.sasbdb.org/). The script, the FoXS output and the commands are in [`benchmarks/SAXS`](https://github.com/elkins-lab/diff-biophys/tree/main/benchmarks/SAXS).

**In short**

- The Debye sum agrees with the exact calculation of FoXS to better than 1 part in 10 million.
- With a hydration shell and two fitted solvent parameters, `debye_saxs` comes close to FoXS for all six proteins. Two of them were not used to design the shell, and FoXS fits both somewhat better.
- With its default settings (no shell, unscaled volumes), it does not fit measured data well.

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

The correct Fourier transform does not guarantee a better fit. With the default volumes, the FoXS term fits all six data sets below better (the script prints the values). A narrower Gaussian displaces more solvent at high $q$, which partly makes up for volumes that are too small.

## Measured data

The score is the reduced χ² for $q \le 0.3$ 1/Å, after fitting a scale and a constant background. A value of 1 means that the difference is as large as the measurement error. Compare values only within a row, because the errors of the data sets differ a lot.

- **Default**: `debye_saxs` with `VOLUMES`, and no hydration shell.
- **Volumes**: with `volume_scale` fitted between 0.86 and 1.16. The upper limit is that of FoXS, which allows 5% for the radius.
- **Volumes and shell**: with `shell_density` also fitted, between 0 and 0.06 e/Å³.
- **FoXS**: from IMP 2.26, with its default ranges for the volume and the hydration shell, and with a fitted background.

The last two proteins were added after the code was final. They show how well the model works on proteins it was not adjusted to.

| Protein | Data | Default | Volumes | Volumes and shell | FoXS |
|---|---|--:|--:|--:|--:|
| Ubiquitin | [SASDAQ2](https://www.sasbdb.org/data/SASDAQ2/) | 24.7 | 17.0 | **14.9** | 14.9 |
| Lysozyme | [SASDPT4](https://www.sasbdb.org/data/SASDPT4/) | 50.0 | 9.1 | **8.9** | 12.1 |
| Carbonic anhydrase 2 | [SASDFP8](https://www.sasbdb.org/data/SASDFP8/) | 12.3 | 2.6 | **1.0** | 1.0 |
| Serum albumin | [SASDBT4](https://www.sasbdb.org/data/SASDBT4/) | 288 | 128 | **9.7** | 10.4 |
| Ribonuclease A (not used for the design) | [SASDPP4](https://www.sasbdb.org/data/SASDPP4/) | 1754 | 1662 | **64.7** | 55.3 |
| Xylanase (not used for the design) | [SASDPS4](https://www.sasbdb.org/data/SASDPS4/) | 113 | 39.6 | **13.1** | 9.3 |

![Measured SAXS curves of six proteins with the fits of FoXS and diff-biophys, and the errors of both fits](images/saxs_validation.png)

*Measured intensity (grey) with the fits of FoXS and of `debye_saxs` with fitted volumes and shell. The lower panels show the error of each fit, averaged in steps of 0.01 1/Å.*

### Fitted solvent

| Protein | Volume scale | Shell density (e/Å³) |
|---|--:|--:|
| Ubiquitin | 0.86 (limit) | 0.047 |
| Lysozyme | 1.05 | 0.002 |
| Carbonic anhydrase 2 | 1.01 | 0.010 |
| Serum albumin | 0.96 | 0.060 (limit) |
| Ribonuclease A | 0.86 (limit) | 0.032 |
| Xylanase | 0.96 | 0.011 |

These values are not measurements of the solvent. Three of the six fits end at a limit, and the two parameters partly replace each other. The fit of FoXS to serum albumin also ends at the upper limit of its shell. The fitted parameters probably make up for other errors of the model, or for differences between the crystal and the solution.

### Right and wrong structures
Each data set was also fitted with the other five structures, with the same freedom to fit the volumes and the shell.

| Data | Right structure | Best wrong structure |
|---|--:|--:|
| Ubiquitin | 14.9 | 45 (lysozyme) |
| Lysozyme | 8.9 | 95 (ribonuclease A) |
| Carbonic anhydrase 2 | 1.0 | 21 (xylanase) |
| Serum albumin | 9.7 | 9,088 (carbonic anhydrase 2) |
| Ribonuclease A | 64.7 | 913 (lysozyme) |
| Xylanase | 13.1 | 268 (lysozyme) |

The right structure always fits best. This is an easy test, because the proteins differ in size and shape. It does not show that the data can tell apart similar conformations.

## What this means for refinement

- **Use the shell, and fit `volume_scale` and `shell_density`** together with the coordinates, or first with the starting structure. Otherwise the coordinates change to make up for a wrong solvent term.
- **Include hydrogens**, either as atoms or added to the form factors of the heavy atoms. The volumes of Fraser assume them.
- **Keep both parameters within a physical range**, for example with the sigmoid below.
- **Check the final structure with FoXS or CRYSOL.**

```python
import jax
import jax.numpy as jnp
from diff_biophys.saxs import RADII, VOLUMES, debye_saxs

volumes = jnp.array([VOLUMES[e] for e in elements])
radii = jnp.array([RADII[e] for e in elements])

# q, form_factors, measured and sigma are JAX arrays
def saxs_loss(params):
    model = debye_saxs(
        params["coords"], q, form_factors, volumes=volumes, radii=radii,
        volume_scale=0.86 + 0.30 * jax.nn.sigmoid(params["volume"]),
        shell_density=0.06 * jax.nn.sigmoid(params["shell"]),
    )
    design = jnp.stack([model, jnp.ones_like(model)], axis=1) / sigma[:, None]
    scale_and_background = jnp.linalg.lstsq(design, measured / sigma)[0]
    return jnp.mean((design @ scale_and_background - measured / sigma) ** 2)
```

## Limits of this comparison

- Six proteins are a small sample, and only two of them were not used to design the shell. None was chosen at random.
- CRYSOL was not run. [The validation of synth-saxs](https://github.com/elkins-lab/synth-saxs/blob/main/docs/validation.md) includes published CRYSOL fits for 11 proteins.
- FoXS adds hydrogens to the form factors of the heavy atoms. `debye_saxs` used explicit hydrogens, placed by [hydride](https://hydride.biotite-python.org/).
- The zinc ion of carbonic anhydrase 2 was left out for `debye_saxs`, and for FoXS in this fit as well.
