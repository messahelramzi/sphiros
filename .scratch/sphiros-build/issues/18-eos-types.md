# The remaining EOS types: Tait, JWL and Mie–Grüneisen

Type: build
Status: done
Blocked by: 17
Assignee: Claude

## Goal

Add every EOS of the reference code that SPHIROS does not have yet, as input-selectable types with their parameters read from the input, never hard-wired. Then run the reference's 1D cases 04–06 (explosive gas against air and water), which the spec left for later (§12: "cases 04–06, which need JWL, Tait and Grüneisen").

Spec: [spec.md](../../sphiros-architecture/spec.md) §4.1, §7.5, §10, §12; ADR 0002 (EOS extension point), ADR 0004 (type lists, tag dispatch); decision [10](../../sphiros-architecture/issues/10-reference-parity-policy.md).

## The EOS types

Built: `IdealGas` and `StiffenedGas`. To add (reference: the reference Fortran code):

| type | p(ρ, u) | c | depends on u | notes |
|---|---|---|---|---|
| `Tait` | B((ρ/ρ₀)^γ − 1) + A, clamped at p_cutoff | √(γB(ρ/ρ₀)^γ/ρ) | no (barotropic) | case 05's water |
| `JWL` | A(1 − ω/(R₁V))e^{−R₁V} + B(1 − ω/(R₂V))e^{−R₂V} + ωρu, V = ρ₀/ρ | c² = (p/ρ² − ∂e/∂ρ)/∂e/∂p | yes, linear | detonation products, cases 04–06 |
| `JWLIsentropic` | A e^{−R₁V} + B e^{−R₂V} + C V^{−(1+ω)}, V = ρ₀/ρ | c² = (V²/ρ₀)(AR₁e^{−R₁V} + BR₂e^{−R₂V} + C(1+ω)V^{−(2+ω)}) | no (barotropic) | the products along the CJ isentrope |
| `MieGruneisen` | compression (μ > 0): ρ₀c₀²μ(1 + (1 − γ₀/2)μ − (a/2)μ²) / (1 − (S₁−1)μ − S₂μ²/(1+μ) − S₃μ³/(1+μ)²)² + (γ₀ + aμ)ρ₀u; tension: ρ₀c₀²μ + (γ₀ + aμ)ρ₀u; μ = ρ/ρ₀ − 1 | from ∂e/∂ρ and ∂e/∂p per branch | yes, linear | the LS-DYNA form; case 06's water |

The reference's phase-change models (Schmidt cavitation V1/V2, water with temperature) were dropped (Decisions).

**Reference defects** (not carried over):
- Every type: hard-wired parameters and units (g–cm–s or Mbar–g/cm³–µs).
- JWL's (commented-out) burn fraction uses V = ρ/ρ₀, the inverse of LS-DYNA's relative volume; here V = ρ₀/ρ.

## Scope

- **`eos`:**
  - One class per type above, satisfying `EOSType`.
  - Parameters from `params` (required, or optional with defaults). The reference's values go in the docs as examples, with their units.
  - Branches (Mie–Grüneisen's compression or tension, the phases) become masks or selects, not `if` (G-02).
- **The interface:**
  - **Barotropic types** (`Tait`, `JWLIsentropic`) cannot invert p for u: the density initialiser keeps u as given (Decisions).
- **`input`:** the new `type` names and their keys are added to the schema and the input reference.
- **Tests, for every EOS type:**
  - `eval` against independent values (a Python transcription, as `two_particles.py` is for the solver);
  - thermodynamic consistency: c² = ∂p/∂ρ|_u + (p/ρ²) ∂p/∂u|_ρ by finite differences, on a grid of states in each branch;
  - `energyFromPressure ∘ eval` round-trips where u matters;
  - continuity of p and c across Mie–Grüneisen's μ = 0;
  - mixed per-Particle dispatch with every type against a host reference, on OpenMP and CUDA.
- **Validation:** cases 04–06 in 1D, against an exact general-EOS Riemann solver (Decisions).
- **Docs:**
  - theory/equations: each EOS, its formulas, and its parameters with the reference's values and units;
  - the input reference;
  - the validation pages for cases 04–06;
  - GLOSSARY: the EOS families.

  Every new entity is documented (`check_doc_coverage.py`).

## Acceptance criteria

- [x] Every EOS of the table is selectable in the input, with its parameters, and runs on OpenMP and CUDA.
- [x] Every type passes its reference values and the thermodynamic consistency check; the non-barotropic ones round-trip `energyFromPressure`.
- [x] Cases 04–06 run end to end in 1D on 1 and several ranks and pass their gates.
- [x] Runs with only IdealGas and StiffenedGas are unchanged bit for bit (existing baselines and restart tests pass untouched).
- [x] Docs build with no warnings and the coverage check passes.

## Decisions (user, 2026-12-26)

- **Phase change dropped:** `SchmidtCavitation` and `WaterPhaseChange` leave this ticket (not yet ticketed). It builds `Tait`, `JWL`, `JWLIsentropic` and `MieGruneisen`; no EOS state field is needed.
- **Burn fraction:** an option of `JWL` and `JWLIsentropic`, stateless as in the reference. F = (1 − V)/(1 − V_CJ) clamped to [0, 1] from the current density, p ← F·p. The irreversible form (the largest F reached), which needs a per-Particle history, is a follow-up.
- **Barotropic EOS** (`Tait`, `JWLIsentropic`): the density initialiser keeps their u as given, and p follows the new ρ. Realised without a trait: `energyFromPressure(ρ, p, u)` takes the current u and returns it wherever p does not depend on u. That also covers runtime cases a compile-time trait cannot see: a JWL with F = 0 (unburnt), and a Mie–Grüneisen where γ₀ + aμ = 0.
- **Validation:** the exact Riemann solver is extended to general EOS (Hugoniot by root-finding, rarefactions by integrating the isentrope); cases 04–06 are gated like 01–03 (order ≥ 0.5 for ρ and p, 5% regression).
- **Seams:** per EOS, `eval` against independent Python values; thermodynamic consistency c² = ∂p/∂ρ|_u + (p/ρ²)∂p/∂u|_ρ by finite differences; the `energyFromPressure` round trip; continuity across branches; mixed dispatch on OpenMP and CUDA; the binary end to end through the validation gates.

## Out of scope

- Reactive burn (programmed burn, detonation front tracking), and the irreversible burn fraction.
- The phase-change models.
- Tabulated EOS (SESAME and the like).
- Material models beyond Inviscid.
- The reference's 2D cases.

## Done (2026-12-26)

- **EOS** (`src/eos/`): `tait.hpp`, `jwl.hpp`, `jwl_isentropic.hpp`, `mie_gruneisen.hpp`, and `burn_fraction.hpp` (F and dF/dρ, branch-free; `v_cj` ≥ 1, the default, turns it off). Sound speeds derived from c² = ∂p/∂ρ|_u + (p/ρ²)∂p/∂u|_ρ, clamped at 0; Mie–Grüneisen's branches evaluated at max(μ, 0) and min(μ, 0), so no branch. All six types in `EOSTypes`; the parser needed no change.
- **Interface:** `energyFromPressure(ρ, p, u)` (spec §4.1); the density initialiser passes the current u.
- **Tests:** `tests/validation/eos_models.py`, an independent Python model whose c comes from complex-step derivatives, prints the reference values `eos_point.cpp` quotes (23 tests: values, consistency by finite differences, round trips, μ = 0 continuity, burn clamps, barotropic u kept). `eos_dispatch`: all six types through the table, eval and inverse. `density_initialiser`: a Tait Part keeps its u. Mutations of the burn derivative, JWL's F² term, Mie–Grüneisen's S₃ slope and Tait's inverse were all caught.
- **Exact solver:** `tests/validation/riemann_eos.py` (Hugoniot by bisection, isentrope by RK4 in ln ρ with Hermite interpolation), tested in `test_riemann_eos.py` against the closed form (Toro, Sod, water–air), JWL with A = B = 0 as an ideal gas, and the jump conditions and fan invariants of the three explosive cases.
- **Cases 04–06** (`cases_1d.py`, the models of `eos_models.py`): case 04 (TNT against air at 1 bar, designed here; the reference had no SPH input) needs a fixed dt = 2e-8 s at 400 Particles, halved per rung: with cfl 0.3 the air Particles at the 78 000:1 pressure jump blow up in two steps. End times are three quarters of the time to the walls. Orders (ρ, p), number_density: 0.84, 0.98; 0.63, 0.77; 0.68, 0.96; mass and volume all ≥ 0.63. Baselines added for the nine new keys only; 01–03 inputs are unchanged and keep the closed form.
- **Several ranks:** `examples/explosive_water.yaml` (case 05 at 400 Particles), `explosive_water_ranks_{2,4}` against 1 rank (exact on OpenMP and CUDA).
- **CUDA:** eos_point 23, eos_dispatch 3, eos_concept, density_initialiser 12, rates 38, the rank test, and the binary on the example.
- **Docs:** input reference (every new key), theory/equations, validation (one_d, exact), examples, extending (example renamed to `Murnaghan`), GLOSSARY (Tait, JWL, Mie–Grüneisen, Barotropic EOS, Burn fraction), spec §4.1 and §12.

