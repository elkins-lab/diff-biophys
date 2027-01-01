# SAXS benchmark

Compares `debye_saxs` with FoXS and with measured data of six proteins. The results and their interpretation are on the [validation page](https://elkins-lab.github.io/diff-biophys/validation/).

```bash
pip install diff-biophys biotite hydride scipy matplotlib
python fetch_data.py
python benchmark_SAXS.py --figure saxs_validation.png
```

It takes about a minute on a laptop. FoXS is not needed, because its output is in `foxs/`.

## How the files in `foxs/` were made

FoXS is part of IMP: `mamba create -n imp -c conda-forge imp`. The files are from IMP 2.26.0.

**`*_exact.tsv`** is the calculation with the form factors at each q, without a hydration shell. The input is the output of `load_protein` in `benchmark_SAXS.py`, written as a PDB file:

```bash
python foxs_reference.py 1UBQ_hydrogens.pdb foxs/1UBQ_exact.tsv
```

**`*_fit.tsv`** is the curve that FoXS fits to the measured data. The input is the structure without hydrogens and `HETATM` records, and the data up to q = 0.3 1/Å with q in 1/Å:

```bash
foxs -o -u 2 -q 0.3 1AKI.pdb SASDPT4.dat
```
