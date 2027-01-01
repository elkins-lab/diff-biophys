"""Write foxs/*_exact.tsv, the exact calculation of FoXS. Run with the Python of IMP.

    python foxs_reference.py 1UBQ_h.pdb foxs/1UBQ_exact.tsv

The input must contain hydrogens. `reciprocal=True` uses the form factors at each q. The
`foxs` program uses a faster approximation: one common decay for all atoms.
"""

import sys

import IMP
import IMP.atom
import IMP.saxs

model = IMP.Model()
protein = IMP.atom.read_pdb(sys.argv[1], model, IMP.atom.NonWaterPDBSelector())
atoms = IMP.atom.get_by_type(protein, IMP.atom.ATOM_TYPE)
library = IMP.saxs.get_data_path("formfactors-int_tab_solvation.lib")
# The last point of the table stays zero in IMP, so go one step further than needed
table = IMP.saxs.FormFactorTable(library, 0, 0.51, 0.01)
profile = IMP.saxs.Profile(0, 0.51, 0.01)
profile.set_ff_table(table)
profile.calculate_profile(atoms, IMP.saxs.ALL_ATOMS, True)
with open(sys.argv[2], "w") as out:
    out.write(
        f"# FoXS (IMP {IMP.__version__}), all atoms, excluded volume, no shell\n# q (1/A)\tI\n"
    )
    for i in range(51):
        out.write(f"{profile.get_q(i):.2f}\t{profile.get_intensity(i):.10e}\n")
