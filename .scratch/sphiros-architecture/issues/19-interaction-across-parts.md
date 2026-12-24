# Interaction across Parts

Type: grilling
Status: open
Blocked by: 

## Question

Do any pair terms need special treatment when i and j belong to different Parts (for example the Sod contact, or water–air)? Every Particle already evaluates its own Part's EOS (ADR 0002), and pairs are found regardless of Part (ADR 0008). Decide for each of the following whether it is applied unchanged across a Part boundary, modified, or switched off:
- the Price/Zisis dissipation on ρ, v and u (in particular the artificial density and energy diffusion across a density jump);
- the momentum discretisation;
- the material-model terms (fluid–solid pairs).

Check the Fortran's behaviour (`art_visc.f90`, `int_force.f90`) for its itype pairs, and how the Fortran 1D cases 02–03 (water–air) behave.

Input from *Material-model interface for solids*: pairs between a fluid and a solid use σ_i and σ_j directly in the momentum term (σ replaces −PI in every discretisation). The open question is whether dissipation or the deviatoric terms need treatment at the interface.
