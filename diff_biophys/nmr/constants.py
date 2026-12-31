# Default NMR parameters (Vuister & Bax 1993, J. Am. Chem. Soc. 115, 7772-7777)
KARPLUS_A = 6.51
KARPLUS_B = -1.76
KARPLUS_C = 1.60

# Default Ring Current Intensities (Consistent with synth-nmr/SHIFTX2)
RING_INTENSITIES = {
    "PHE": 1.2,
    "TYR": 1.2,
    "TRP": 1.3,
    "HIS": 0.5,
    "HID": 0.5,
    "HIE": 0.5,
    "HIP": 0.5,
}

# Ring-current scaling (ppm·Å³), consistent with synth-nmr. Converts the geometric term
# (1 − 3cos²θ) / r³ into ppm. Literature values for protons range from 8 to 15.
RING_B_FACTOR_H = 11.0
RING_B_FACTOR_C = 2.0

# Maximum ¹⁵N–¹H dipolar coupling in Hz, for r(NH) = 1.04 Å
D_MAX_NH = 21700.0

# Try to pull from synth-nmr if installed
try:
    import synth_nmr.chemical_shifts as sc
    import synth_nmr.j_coupling as sj

    KARPLUS_A = sj.KARPLUS_PARAMS.get("A", KARPLUS_A)
    KARPLUS_B = sj.KARPLUS_PARAMS.get("B", KARPLUS_B)
    KARPLUS_C = sj.KARPLUS_PARAMS.get("C", KARPLUS_C)

    RING_INTENSITIES.update(sc.RING_INTENSITIES)
except (ImportError, AttributeError, KeyError):
    # ImportError  : synth-nmr is not installed (expected in many environments)
    # AttributeError: synth-nmr exists but lacks the expected module attributes
    # KeyError      : KARPLUS_PARAMS dict is missing expected keys
    pass
