# GmR58A diff-biophys Benchmark

**Protein**: GmR58A from *Geobacter metallireducens*
**PDB**: [2KUT](https://www.rcsb.org/structure/2KUT) (10-model NMR ensemble) | **BMRB**: [16746](https://bmrb.io/data_library/summary/index.php?bmrbId=16746)

**Why this is a better benchmark than 2KZV**: All data is fully public in BMRB 16746. The dataset includes **3 independent alignment media**, which over-determines the Saupe tensor and makes the benchmark much harder to overfit than a single-medium measurement.

---

## Files

| File | Description | Status |
|---|---|---|
| `parse_nmrstar.py` | Universal NMR-STAR v3 parser (shifts + RDC saveframes) | ✅ Ready |
| `benchmark_GmR58A.py` | Main benchmark (Phase 1 + Phase 2, `--rdc` flag) | ✅ Ready |
| `fetch_data.py` | Downloads 2KUT.pdb + bmrb16746.str | ✅ Ready |
| `2KUT.pdb` | NMR ensemble from RCSB | ⬇️ Run `fetch_data.py` |
| `bmrb16746_GmR58A.str` | NMR-STAR v3 file from BMRB | ⬇️ Run `fetch_data.py` |
| `loss_history.txt` | Per-step loss values from last run | Auto-generated |

---

## Quick Start

```bash
# 1. Download data files
python fetch_data.py

# 2. Cα shifts only (Phase 1)
python benchmark_GmR58A.py --steps 300

# 3. Cα shifts + all 3 RDC alignment media (full benchmark)
python benchmark_GmR58A.py --steps 500 --rdc all

# 4. Single RDC medium (e.g., only stretched gel)
python benchmark_GmR58A.py --steps 300 --rdc RDC_list_1
```

---

## Benchmark Design

### Observables (all from BMRB 16746)

| Observable | Residues | Module |
|---|---|---|
| Cα chemical shifts | 114 | `diff_biophys.nmr.chemical_shifts.predict_ca_shifts` |
| ¹⁵N-¹H RDC (RDC_list_1, stretched gel) | 43 | `diff_biophys.nmr.rdc.*` |
| ¹⁵N-¹H RDC (RDC_list_2, negative gel) | 59 | `diff_biophys.nmr.rdc.*` |
| ¹⁵N-¹H RDC (RDC_list_3, PEG) | 53 | `diff_biophys.nmr.rdc.*` |

### Why 3 Alignment Media Matters

With a single alignment medium, the 5 Saupe tensor parameters are determined from N RDC values — any set of bond vectors can always be fit better than the data. With 3 media, the 3×5 = 15 tensor parameters must be simultaneously satisfied by the same set of bond vectors. This is the gold standard for RDC-based structure refinement.

### Phase 1 Result (Cα shifts only, 300 steps)

| | Cα RMSD (ppm) |
|---|---|
| Before | 1.277 |
| After  | 1.049 |
| Δ | **+0.228 ppm** |

### Phase 2 Result (Cα + 3 RDC media, 300 steps)

| Observable | Deposited model 1 | Before (rebuilt) | After |
|---|---|---|---|
| Cα RMSD (ppm) | 1.277 | 1.277 | 1.246 |
| Q (RDC_list_1, stretched gel) | 0.043 | 0.192 | 0.043 |
| Q (RDC_list_2, negative gel)  | 0.255 | 0.256 | 0.130 |
| Q (RDC_list_3, PEG)           | 0.034 | 0.161 | 0.049 |

**How to read these numbers:**

- The deposited NMR model already fits the RDCs well.
- Refinement starts from a backbone rebuilt with ideal bond lengths, bond angles and flat
  peptide planes, which moves the N–H bonds slightly and raises Q. For RDC_list_1 and
  RDC_list_3, refinement mostly recovers what the rebuild lost.
- For RDC_list_2, the final Q is well below that of the deposited model. Treat this as
  overfitting, not as a better structure.

> **Correction:** versions up to 0.3.0 reported starting Q-factors of about 0.9 and much larger
> improvements. That script used the CA→N direction in place of the N–H bond. It now uses
> `nh_bond_vectors`, which gives nearly the same Q as the H atoms in the PDB file.

---

## Comparison with 2KZV Benchmark

| | **2KZV** (CvR118A) | **GmR58A** |
|---|---|---|
| Residues | 83 | 122 |
| RDC media | 2 (PAG, PEG) | **3** (Gel+, Gel−, PEG) |
| RDC data location | RPI GitHub (private) | **BMRB 16746 (public)** |
| Chemical shifts | BMRB 17020 ✅ | BMRB 16746 ✅ |
| Published AF2 comparison | Li et al. 2023 ✅ | None yet (new) |

---

## NMR-STAR Parser

`parse_nmrstar.py` is a universal parser for any BMRB entry. It handles:
- `save_assigned_chem_shift_list_1` → Cα, N, HN shifts
- Any `save_RDC_*` saveframe → ¹⁵N-¹H RDC values with errors

This replaces the 2KZV-specific `parse_bmrb.py` and can be used for any future benchmark.
