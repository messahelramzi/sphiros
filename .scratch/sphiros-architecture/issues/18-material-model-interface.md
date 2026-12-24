# Material-model interface for solids

Type: grilling
Status: open
Blocked by: 

## Question

What does the material-model extension point require, so that elastic and elasto-plastic solids fit the pipeline (ADR 0001 stage 7) without changing it? Decide:
- **Inputs**: ∇v from pass A, the EOS pressure, the current deviatoric stress s, history variables, and the material parameters.
- **Outputs**: σ = −pI + s for pass B, ds/dt as a rate field, and history updates. Are history variables evolved through rates by `Leapfrog`, or updated directly in stage 7?
- **Objective stress rate**: Jaumann or another, and where rotation enters, since ∇v is stored as a full D×D.
- **Tensile instability**: whether an artificial-stress correction (Monaghan/Gray) is part of the interface, an option, or out of scope.
- **The Euler case** (`Inviscid`): σ = −pI only, with no solid field group allocated (ADR 0003).
- How the per-type history count `n_hist` is declared (ADR 0004 traits).
