# Interaction across Parts

Type: grilling
Status: resolved
Blocked by: 
Assignee: Ramzi MESSAHEL

## Question

Do any pair terms need special treatment when i and j belong to different Parts (for example the Sod contact, or water–air)? Every Particle already evaluates its own Part's EOS (ADR 0002), and pairs are found regardless of Part (ADR 0008). Decide for each of the following whether it is applied unchanged across a Part boundary, modified, or switched off:
- the Price/Zisis dissipation on ρ, v and u (in particular the artificial density and energy diffusion across a density jump);
- the momentum discretisation;
- the material-model terms (fluid–solid pairs).

Check the reference Fortran code's behaviour for pairs of different materials, and how its 1D cases 02–03 (water–air) behave.

Input from *Material-model interface for solids*: pairs between a fluid and a solid use σ_i and σ_j directly in the momentum term (σ replaces −PI in every discretisation). The open question is whether dissipation or the deviatoric terms need treatment at the interface.

## Answer

Resolved by grilling on 2026-12-24. No ADR was written.

- **What the reference Fortran code does:** nothing special. Neither its dissipation nor its force routine reads the material type inside the pair loop; the material type only selects the EOS.
- **Default: unchanged.** Every pair term (momentum with σ, Price/Zisis density diffusion, viscosity, energy) applies the same way to pairs from different Parts. Each side uses its own Part's EOS values (P, c).
  - The density diffusion is driven by (P_i − P_j), not by the density jump, so it vanishes at a contact in pressure equilibrium (Sod, water–air at rest).
- **One switch for the energy conductivity.** The α_u v_sig,u (u_i − u_j) term does act across a contact, where u jumps. `solver.dissipation.conductivity_across_parts: true | false` (default `true`, as in the reference Fortran code) turns it off for pairs whose `part_id` differs: one comparison in pass B. Validation cases 02–03 (water–air) decide which setting is recommended. A Part × Part table can come later if a real case needs it.
- **Signal speed.** v_sig,k = √(c_eff,i² + β_k v_r²) + √(c_eff,j² + β_k v_r²) − v_r, with each side's `effectiveSoundSpeed` (*Material-model interface for solids*), so fluid–solid pairs see both materials' wave speeds.
- **Fluid–solid interfaces** are handled only by the SPH sums, with σ_i and σ_j entering momentum directly. Contact and penetration algorithms between separate bodies are out of scope.
