# When Refinement Works, and When It Overfits

Protein conformational space is notoriously **rugged**, filled with countless local minima ("traps") that can catch a simple gradient descent optimizer. It is important to be realistic about where differentiable physics excels and where it has limitations.

## The Local Minimum Problem
Because gradient descent (the core of this library) follows the mathematically steepest path, it will always slide into the nearest "valley." If your starting structure is very far from the correct fold (e.g., a random string of atoms), the optimizer may get stuck in a physically impossible or non-native local minimum.

## The Need for Structural Priors (Preventing Overfitting)
`diff-biophys` is a library of **differentiable experimental observables**, not a full molecular dynamics forcefield (like Amber or CHARMM). It does not natively calculate Van der Waals repulsions (steric clashes), hydrogen bond networks, or Ramachandran plot probabilities. If you run gradient descent using *only* experimental losses (like RDCs or SAXS) on an underdetermined system, the optimizer will happily smash atoms through each other to perfectly fit the data—resulting in extreme mathematical overfitting. To maintain physical realism, the library assumes you will pair its experimental losses with some form of **structural prior**, such as a simple harmonic restraint on the backbone, a differentiable molecular mechanics penalty, or by fine-tuning an AI folding model that already "knows" what a protein looks like.

## The "Experimental Funnel"
Differentiable physics is most powerful when combined with **experimental data (RDCs, SAXS, FSC)**. These observables act like a "global gravitational pull." Because a SAXS curve or an RDC depends on the *entire* shape of the molecule, they create a much wider and smoother "basin of attraction" than pure physical forces (like hydrogen bonds), helping the optimizer cross small physical "bumps" in the landscape.

## The Recommended Hybrid Workflow
For complex proteins, we do not recommend "folding from scratch." Instead, use a **Hybrid Refinement** strategy:

1. **Initial State:** Use **AlphaFold** or **synth-pdb** to generate a "physically plausible" starting structure that is in the correct global neighborhood.
2. **Gradient Descent:** Use **diff-biophys** to surgically "slide" that structure down the final few inches to match the exact experimental solution data.

## What is "Adam"?
In our tutorials, we use an optimizer called **Adam** (Adaptive Moment Estimation). Think of it as "gradient descent with memory and friction." Unlike a simple ball rolling down a hill, Adam:

- **Momentum:** Remembers its previous speed to help roll over small local dips.
- **Adaptive Steps:** Automatically slows down in steep areas and speeds up in flat plains, making it much more robust than standard gradient descent.

## When Does Optimization Actually Work? (Honest Use Cases)

The [benchmarks](https://github.com/elkins-lab/diff-biophys/tree/main/benchmarks) were designed to expose the limits of the library, not
just demonstrate its successes. Here is an evidence-based summary of which setups
genuinely improve a structure and which overfit.

| Use case | Overfits? | Why not |
|---|---|---|
| **ML training loss** — backprop experimental gradients through AlphaFold/ESMFold | ✅ No | The generative model encodes structural priors; diff-biophys provides the experimental signal |
| **Alignment tensor fitting** for a fixed structure (`fit_saupe_tensor`) | ✅ No | 5 free parameters vs 20–70+ RDC observations; problem is overdetermined |
| **Cα chemical shift refinement only** (Phase 1) | ✅ Rarely | The shift predictor is smooth and broad; gradients are gentle |
| **SAXS global shape refinement** | ✅ Rarely | Hundreds of q-points constrain global shape, not local torsions |
| **Forward evaluation** — computing Q-factors, SAXS χ², etc. for fixed structures | ✅ N/A | No optimization; pure observable calculation |
| **Small loop refinement** with harmonic restraint (`--w-restraint`) | ⚠️ Controlled | Restraint limits the effective search radius |
| **Free backbone + sparse RDCs only** | ❌ Always | ~3× more torsional DOFs than RDC constraints per medium |

**The bottom line:** `diff-biophys` is a library of *differentiable experimental observables*, designed
to be embedded inside a larger system that supplies physical realism — whether that is a generative
AI model, a molecular mechanics forcefield, or even a simple harmonic spring. Running gradient
descent on a fully free backbone against a handful of RDCs will always overfit, for the same reason
that NMR structure calculation programs (CYANA, X-PLOR) never use RDCs in isolation: the system
is underdetermined. The benchmarks demonstrate this failure mode explicitly so users do not mistake
a low Q-factor after optimization for genuine structural improvement.
