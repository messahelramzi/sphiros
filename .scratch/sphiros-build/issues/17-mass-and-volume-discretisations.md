# The `mass` and `volume` discretisations

Type: build
Status: done (2026-12-26)
Blocked by: 14, 16
Assignee: Claude

## Goal

Run the compressible formulation with any of its three discretisations, `mass`, `volume` and `number_density` (spec §4.4). The input already accepts all three, but `SpatialSolver` static_asserts on `number_density` and `sphiros` refuses the other two at start-up ("is not available yet"). This ticket is the first item the spec lists after the Sod target (§15).

Spec: [spec.md](../../sphiros-architecture/spec.md) §4.4, §7.1–7.3, §12.

## The equations

Notation as in §7: V_j = m_j/ρ_j, ∇W_ij(h) = ∇_i W(|r_ij|, h), v_ij = v_i − v_j, and the sums run over every neighbour, the self pair included. Each discretisation brings its matched set: the Ω mass factor, the continuity equation and the momentum equation. These are the reference forms (`density.f90:48-225`, `int_force.f90:68-200`).

| | Ω_i = 1 + h_i/(Dρ_i) Σ_j m_* ∂W_ij(h_i)/∂h | dρ_i/dt (continuity) | dv_i/dt (pressure part) |
|---|---|---|---|
| `mass` | m_* = m_j | (1/Ω_i) Σ_j m_j v_ij·∇W_ij(h_i) | −Σ_j m_j [P_i/(Ω_i ρ_i²) ∇W_ij(h_i) + P_j/(Ω_j ρ_j²) ∇W_ij(h_j)] |
| `volume` | m_* = m_j | (ρ_i/Ω_i) Σ_j V_j v_ij·∇W_ij(h_i) | −(1/ρ_i) Σ_j V_j [P_i/Ω_i ∇W_ij(h_i) + P_j/Ω_j ∇W_ij(h_j)] |
| `number_density` (built) | m_* = m_i | (m_i/Ω_i) Σ_j v_ij·∇W_ij(h_i) | −(1/m_i) Σ_j [P_i V_i²/Ω_i ∇W_ij(h_i) + P_j V_j²/Ω_j ∇W_ij(h_j)] |

The rest is unchanged in every discretisation:
- h from ρ (§7.1);
- the energy equation, du_i/dt = (P_i/ρ_i²)(dρ_i/dt) with the continuity rate taken before density diffusion (defect #12);
- the Price/Zisis dissipation on ρ, v and u (§7.4, both viscosity forms);
- the signal velocity and the CFL bound;
- the per-Part EOS on each side of a pair (§7.3).

With one mass for every Particle, `mass` and `number_density` are the same equations; they differ only in the order of the arithmetic. The discretisations differ only where the masses differ. Masses are constant per Part, so that means across Parts. Cases 02 and 03 have such a mass jump, and so does 2D planar Sod, whose spacing is the same on both sides.

## Scope

- **`spatial_solvers`:**
  - Pass A, `FinishPassA` and Pass B take the discretisation as their template argument (already a template parameter of `SpatialSolver`).
  - The weights come from `if constexpr` on `Disc`, or from a small per-discretisation traits struct. There is no runtime switch on the device (G-02).
  - The `static_assert` goes.
  - `FinishPassA`'s Ω uses Σ_j m_j ∂W/∂h for `mass` and `volume`, so Pass A gathers the mass-weighted sum there.
- **`sphiros` binary:** the "is not available yet" refusal goes. The start-up dispatch already instantiates every discretisation.
- **Tests:**
  - `tests/spatial_solvers/two_particles.py` gives independent reference values for `mass` and `volume` as well: two Particles of different mass, 1D and 2D, both viscosity forms. `rates.cpp` checks every discretisation against them.
  - Conservation per discretisation, with the dissipation on and off: Σ m_i dv_i/dt = 0, and Σ m_i (v_i·dv_i/dt + du_i/dt) = 0 (radial viscosity, every D).
  - Equal masses: `mass` matches `number_density` to round-off.
  - The startup test's expectations follow from the binary accepting all three.
- **Validation:** the 1D ladder (cases 01–03 and sod) and 2D planar Sod run for `mass` and `volume` too, with the same gates (order ≥ 0.5 for ρ and p, and a 5% regression against stored values). The results go in spec §12, with a recommendation for multi-Part runs.
- **Docs:**
  - `docs/theory/equations.rst` gives the three sets, in place of "the solver does not run them yet".
  - `docs/user/input.rst` drops "refuses the others at start-up".
  - The validation pages show the comparison.
  - Every new or changed entity is documented (`check_doc_coverage.py`).

## Acceptance criteria

- [x] `examples/sod.yaml` runs with `discretisation: mass` and with `volume`, on 1 and several ranks.
- [x] Rates match the independent reference values for the three discretisations in 1D and 2D, on OpenMP and CUDA.
- [x] Momentum and total energy are conserved to round-off by the rates of each discretisation.
- [x] With equal masses, `mass` agrees with `number_density` to round-off.
- [x] The 1D and 2D validation gates pass for `mass` and `volume`. Their L1 values are stored as regression baselines.
- [x] No branch on the discretisation in device code. `number_density` results are unchanged bit for bit: the existing validation baselines and restart tests pass untouched.
- [x] Docs build with no warnings, and the coverage check passes.

## Decisions (user, 2026-12-26)

- Validation: full ladders for all three discretisations (1D cases 01–03 and sod, 2D planar Sod) under `ctest -L validation`, about 20 min.
- Density initialiser: follows the discretisation's m_*: the sum is Σ_j m_i W for `number_density`, Σ_j m_j W for `mass` and `volume` (the reference's `kernel.f90:92`). This changes `number_density` start-ups that use `initial_density: summation` with several masses; spec §7.5 is updated.
- Default: `number_density` stays; the validation results and a recommendation go in spec §12.
- Seams: (1) `computeRates` per discretisation against independent two-Particle values; (2) momentum and energy conservation by `computeRates`; (3) `mass` ≡ `number_density` for equal masses; (4) the binary end to end through the validation gates.

- (user, 2026-12-26, after the first run) 2D planar Sod with `mass` and `volume` loses planarity at the contact (an instability of those forms at the 8:1 mass jump, from round-off to 15–24% of max |v_x| from n = 200): normal for those schemes, and why `number_density` is the default. All three run and are gated on order and regression; the planarity gate holds for `number_density` only. The docs show only `number_density` figures (the other two in tables).
- (user, 2026-12-26) Case 03 with `volume` converges in ρ at order 0.40; the density summation helps (0.60), so its gated run uses it; the run without is reported.

## Done

- `SpatialSolver`: Pass A, `FinishPassA` and Pass B take `Disc`; `if constexpr` selects each discretisation's weights (Ω with m_j, continuity weighted by m_j or V_j, `detail::pressureFactor<Disc>` for the momentum). The `number_density` expressions are unchanged: its outputs are bit for bit those of the code before (sod 900, case 01 400 and case 03 800, every field of every file). The `static_assert` and the binary's "not available yet" refusal are gone.
- `initialiseDensity<D, Kernel, Disc>`: the summation's mass factor m_* follows the discretisation (m_i for `number_density`). Callers updated.
- Tests: `two_particles.py` gives the three forms; `rates.cpp` checks `mass` and `volume` in 1D and 2D (BVH and brute force; 2D with both viscosity forms), conservation per discretisation on a cloud whose Parts differ 0.6 in mass (with full dissipation, without conductivity across Parts, and pressure alone), `mass` = `number_density` for equal masses, `volume` ≠ `number_density`. `density_initialiser.cpp`: the oracle takes the mass factor; `mass` (1D) and `volume` (2D) against it; the factor changes ρ at the tube's jump only. ctest `sod_example_{mass,volume}_4_ranks_{run,h5py}`. Mutations: Ω with m_i for `mass`; `volume`'s momentum with V_i; continuity with m_j for `volume`; the initialiser with m_j for `number_density`: all caught.
- Validation: `test_gates_1d.py` and `test_gates_2d.py` gate every case (2D: planar Sod) per discretisation; `cases_1d.py`/`cases_2d.py` take the discretisation; baselines `"<case> mass"`, `"<case> volume"`. The `number_density` baselines are untouched (the 1D ones predate ticket 14 and differ from today's runs at round-off; spec §12). `report_1d.md` refreshed. Results in spec §12.
- Docs: theory/equations (the three sets, the initialiser's m_*), user/input, validation (generated comparison tables `compare_<case>.rst`, findings), GLOSSARY: Discretisation. Spec §4.4, §7.2, §7.3, §7.5, §12, §15.
- OpenMP: 261 tests, both validation suites. CUDA: rates (38), density_initialiser (11), startup.

## Out of scope

- The `inverse volume` variant of the reference (`pa_sph = 3`), which the spec does not list.
- Material models beyond Inviscid; σ in place of −PI (§7.3) is written in for Inviscid only.
- New EOS types.
- Checkpoint format changes: the discretisation is in the input, which a restart re-reads.
