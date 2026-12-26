# The remaining EOS types: Tait, JWL, Mie–Grüneisen and the phase-change models

Type: build
Status: ready
Blocked by: 17

## Goal

Add every EOS of the reference code that SPHiros does not have yet, as input-selectable types with their parameters read from the input, never hard-wired. Then run the reference's 1D cases 04–06 (explosive gas against air and water), which the spec left for later (§12: "cases 04–06, which need JWL, Tait and Grüneisen").

Spec: [spec.md](../../sphiros-architecture/spec.md) §4.1, §7.5, §10, §12; ADR 0002 (EOS extension point), ADR 0004 (type lists, tag dispatch); decision [10](../../sphiros-architecture/issues/10-reference-parity-policy.md).

## The EOS types

Built: `IdealGas` and `StiffenedGas`. To add (reference: `int_force.f90:429-1153`):

| type | p(ρ, u) | c | depends on u | notes |
|---|---|---|---|---|
| `Tait` | B((ρ/ρ₀)^γ − 1) + A, clamped at p_cutoff | √(γB(ρ/ρ₀)^γ/ρ) | no (barotropic) | case 05's water |
| `JWL` | A(1 − ω/(R₁V))e^{−R₁V} + B(1 − ω/(R₂V))e^{−R₂V} + ωρu, V = ρ₀/ρ | c² = (p/ρ² − ∂e/∂ρ)/∂e/∂p | yes, linear | detonation products, cases 04–06 |
| `JWLIsentropic` | A e^{−R₁V} + B e^{−R₂V} + C V^{−(1+ω)}, V = ρ₀/ρ | c² = (V²/ρ₀)(AR₁e^{−R₁V} + BR₂e^{−R₂V} + C(1+ω)V^{−(2+ω)}) | no (barotropic) | the products along the CJ isentrope |
| `MieGruneisen` | compression (μ > 0): ρ₀c₀²μ(1 + (1 − γ₀/2)μ − (a/2)μ²) / (1 − (S₁−1)μ − S₂μ²/(1+μ) − S₃μ³/(1+μ)²)² + (γ₀ + aμ)ρ₀u; tension: ρ₀c₀²μ + (γ₀ + aμ)ρ₀u; μ = ρ/ρ₀ − 1 | from ∂e/∂ρ and ∂e/∂p per branch | yes, linear | the LS-DYNA form; case 06's water |
| `SchmidtCavitation` | liquid ρ > ρ_l: P_lsat + (ρ − ρ_l)c_l² (V1) or P_lsat + (K₀/γ_l)((ρ/ρ_l)^{γ_l} − 1) (V2); mixture ρ_v ≤ ρ ≤ ρ_l: P_lsat + P_vl ln(ρ_v c_v² (ρ_l + α(ρ_v − ρ_l)) / (ρ_l(ρ_v c_v² − α(ρ_v c_v² − ρ_l c_l²)))), α = (ρ − ρ_l)/(ρ_v − ρ_l); vapour: ρc_v² | Wood's mixture speed in the mixture | no (barotropic) | two variants in the reference: V1 (diesel, linear liquid) and V2 (water, Tait liquid, γ_v vapour) |
| `WaterPhaseChange` | liquid, saturated mixture and vapour phases, with the temperature T from the energy balance by fixed-point iteration and the saturation curves p_sat(T), ρ_l,sat(T), ρ_v,sat(T) as Oldenbourg-type polynomials | per phase, Wood's speed in the mixture | yes | T and the void fraction are extra per-Particle outputs; the iteration starts from the previous T |

**Reference defects** (not carried over, listed as in spec §12):
- `SchmidtCavitation`: both variants use the void fraction α in the mixture pressure before assigning it.
- `SchmidtCavitation` V2: the liquid branch returns c = √ρ instead of √c².
- `WaterPhaseChange`: picks its phase by exact floating-point equality on α (`void.eq.0.d0`).
- Every type: hard-wired parameters and units (Mbar–g/cm³–µs for JWL, Tait and Grüneisen; SI for the phase-change models).

## Scope

- **`eos`:**
  - One class per type above, satisfying `EOSType`.
  - Parameters from `params` (required, or optional with defaults). The reference's values go in the docs as examples, with their units.
  - Branches (Mie–Grüneisen's compression or tension, the phases) become masks or selects, not `if` (G-02).
- **The interface:**
  - **Barotropic types** (`Tait`, `JWLIsentropic`, `SchmidtCavitation`) cannot invert p for u. A trait (for example `depends_on_energy = false`) marks them, and the density initialiser and the input then keep u as given (question 1).
  - **Extra per-Particle outputs** (`WaterPhaseChange`'s T and void fraction, `SchmidtCavitation`'s void fraction) need an EOS state, which `eval(ρ, u) → (p, c)` cannot return (question 2).
- **`input`:** the new `type` names and their keys are added to the schema and the input reference.
- **Tests, for every EOS type:**
  - `eval` against independent values (a Python transcription, as `two_particles.py` is for the solver);
  - thermodynamic consistency: c² = ∂p/∂ρ|_u + (p/ρ²) ∂p/∂u|_ρ by finite differences, on a grid of states in each branch;
  - `energyFromPressure ∘ eval` round-trips where u matters;
  - continuity of p and c across Mie–Grüneisen's μ = 0 and the phase boundaries;
  - mixed per-Particle dispatch with every type against a host reference, on OpenMP and CUDA.
- **Validation:** cases 04–06 in 1D, with what to compare against settled by question 3.
- **Docs:**
  - theory/equations: each EOS, its formulas, and its parameters with the reference's values and units;
  - the input reference;
  - the validation pages for cases 04–06;
  - GLOSSARY: the EOS families.

  Every new entity is documented (`check_doc_coverage.py`).

## Acceptance criteria

- [ ] Every EOS of the table is selectable in the input, with its parameters, and runs on OpenMP and CUDA.
- [ ] Every type passes its reference values and the thermodynamic consistency check; the non-barotropic ones round-trip `energyFromPressure`.
- [ ] Cases 04–06 run end to end in 1D on 1 and several ranks and pass their gates.
- [ ] Runs with only IdealGas and StiffenedGas are unchanged bit for bit (existing baselines and restart tests pass untouched).
- [ ] Docs build with no warnings and the coverage check passes.

## Questions to settle before starting

1. **Barotropic EOS and u.** For `Tait`, `JWLIsentropic` and `SchmidtCavitation`, p does not depend on u. The input still gives ρ and u (states are density + internal energy), and u still evolves by the PdV term, but nothing reads it. The density initialiser keeps p by recomputing u, which these types cannot do. Should u be kept as given (p then follows the new ρ), or should the initialiser be refused for Parts with a barotropic EOS?
2. **EOS state (`WaterPhaseChange`, `SchmidtCavitation`).** Their temperature and void fraction need storage. One option is a new field group allocated when a Part uses such an EOS, holding T (cross-step state: permuted, halo-exchanged, checkpointed) and α (derived, output only). Another is to compute α only on output and to restart T's iteration from a fixed T₀ each call, which drops the reference's warm start. Which one? And should the two phase-change models be in this ticket, or in a follow-up?
3. **Validation of cases 04–06.** The exact Riemann solver handles ideal and stiffened gases only. The options:
   - (a) extend it to general EOS: Hugoniot by root-finding, rarefactions by integrating the isentrope; this is exact for any EOS here;
   - (b) compare with the reference's archived profiles ("no worse than", spec §12);
   - (c) both.
4. **`SchmidtCavitation` V1 and V2.** One type with a `liquid` key (`linear` or `tait`) and an optional vapour γ, or two types?
5. **JWL burn fraction.** The reference has an LS-DYNA burn fraction F = min((1 − V)/(1 − V_CJ), 1), commented out in both JWL forms. Should it be left out, or added as an option?

## Out of scope

- Reactive burn (programmed burn, detonation front tracking) beyond question 5.
- Tabulated EOS (SESAME and the like).
- Material models beyond Inviscid.
- The reference's 2D cases.
