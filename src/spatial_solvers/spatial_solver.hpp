/// \file
/// The compressible Spatial solver: computeRates runs the nine stages of one rate
/// evaluation in place on the Particle store. This build covers Inviscid Parts and the three
/// discretisations, each with its matched Ω, continuity and momentum:
///
///   number_density  Ω with m_i  dρ_i/dt = (m_i/Ω_i) Σ v_ij·∇W_i
///                               dv_i/dt = −(1/m_i) Σ (P_i V_i²/Ω_i ∇W_i + P_j V_j²/Ω_j ∇W_j)
///   mass            Ω with m_j  dρ_i/dt = (1/Ω_i) Σ m_j v_ij·∇W_i
///                               dv_i/dt = −Σ m_j (P_i/(Ω_i ρ_i²) ∇W_i + P_j/(Ω_j ρ_j²) ∇W_j)
///   volume          Ω with m_j  dρ_i/dt = (ρ_i/Ω_i) Σ V_j v_ij·∇W_i
///                               dv_i/dt = −(1/ρ_i) Σ V_j (P_i/Ω_i ∇W_i + P_j/Ω_j ∇W_j)
///
/// with ∇W_i = ∇W_ij(h_i). The discretisation is a template argument: the choice is made at compile
/// time, so the device code has no branch on it (G-02). The stages:
///
///   1 h = η(m/ρ)^{1/D}                                  owned
///   2 EOS: p, c per Particle from its Part's EOS          owned
///   3 ghost refresh, halo point 1 (mirror ghosts)          ghosts
///   4 neighbour search over owned + ghost
///   5 pass A: Σ ∂W/∂h(h_i) for Ω_i, Σ v_ij·∇W(h_i)       owned i
///   6 finish Ω_i and continuity dρ_i/dt; halo point 2     owned, then ghosts
///   7 material model: nothing for Inviscid (σ = −pI)
///   8 pass B: momentum, PdV energy, Price/Zisis dissipation, max v_sig    owned i
///   9 external forces: none yet; assembly is done in place by stages 6 and 8
///
/// Pair functors gather into i only, with no atomics. Masks replace branches in the pair
/// terms (G-02): the dissipation applies to approaching pairs through a 0/1 factor.
#pragma once

#include <mpi.h>

#include <Kokkos_Core.hpp>
#include <Kokkos_MinMax.hpp>

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/choices.hpp"
#include "common/dissipation.hpp"
#include "common/profiling.hpp"
#include "common/real.hpp"
#include "common/tensors.hpp"
#include "common/type_table.hpp"
#include "eos/eos_types.hpp"
#include "ghosts/ghost_refresh.hpp"
#include "kernels/kernel_base.hpp"
#include "material_models/material_model_types.hpp"
#include "neighbour_search/bvh_search.hpp"
#include "particles/particles.hpp"

namespace sphiros {

/// Everything one Simulation's Spatial solver needs, built by the driver from the input.
template <int D>
struct SpatialSolverConfig {
    EOSTable eos;                               ///< the EOS instances, by type
    MaterialModelTable material_models;         ///< the material model instances, by type
    std::vector<TypeRef> part_eos;              ///< indexed by part_id
    std::vector<TypeRef> part_material_model;   ///< indexed by part_id
    std::vector<Real> kernel_params;            ///< the kernel's parameter values (defaults when left out)
    Real eta = 1.2;                             ///< the smoothing-length factor η
    Dissipation dissipation;                    ///< the artificial dissipation's coefficients
    std::vector<MirrorPlane<D>> mirror_planes;  ///< the mirror-plane boundaries
    std::vector<PeriodicAxis> periodic;         ///< the periodic axes
    MPI_Comm comm = MPI_COMM_SELF;              ///< the ranks sharing the Particles (the MPI halo)
};

/// What one rate evaluation reports to the Driver.
struct RateStats {
    /// Local minimum over Owned i of h_i / v_sig,i, with v_sig,i the largest v_sig,v over i's pairs
    /// (self pair included, so v_sig,i ≥ 2c_i). The Driver reduces it over ranks for the CFL dt. With no
    /// Owned Particles (or c = 0 at rest) it is +∞.
    Real min_h_over_vsig;
    /// Local minimum over Owned i of the viscous bound C_ν h_i²/ν_i, with ν the kinematic viscosity of
    /// i's material model and C_ν = 0.125. +∞ with no viscous Part (Inviscid has ν = 0).
    Real viscous_dt = Kokkos::Experimental::infinity_v<Real>;
};

/// The viscous time-step factor C_ν of dt ≤ C_ν h²/ν.
inline constexpr Real kViscousDtFactor = 0.125;

namespace detail {

/// Stage 1 and 2: h from ρ, then p and c from each Particle's Part EOS.
template <int D>
struct SmoothingLengthAndEOS {
    Kokkos::View<const Real*> mass;         ///< masses
    Kokkos::View<const Real*> rho;          ///< densities
    Kokkos::View<const Real*> eint;         ///< specific internal energies
    Kokkos::View<const int*> part_id;       ///< Parts
    Kokkos::View<Real*> h;                  ///< smoothing lengths, written
    Kokkos::View<Real*> p;                  ///< pressures, written
    Kokkos::View<Real*> c;                  ///< sound speeds, written
    Kokkos::View<const TypeRef*> part_eos;  ///< per Part, its EOS instance
    EOSTable eos;                           ///< the EOS instances
    Real eta;                               ///< the smoothing-length factor η
    /// h, p and c of Particle i.
    KOKKOS_FUNCTION void operator()(const int i) const {
        h(i)                  = eta * Kokkos::pow(mass(i) / rho(i), Real(1) / D);
        const PressureSound s = evalEOS(eos, part_eos(part_id(i)), rho(i), eint(i));
        p(i)                  = s.p;
        c(i)                  = s.c;
    }
};

/// T and α of Owned Particle i from its Part's EOS, for the output fields of the thermo group.
struct ThermoStateStage {
    Kokkos::View<const Real*> rho;          ///< densities
    Kokkos::View<const Real*> eint;         ///< specific internal energies
    Kokkos::View<const int*> part_id;       ///< Parts
    Kokkos::View<Real*> temperature;        ///< temperatures, written
    Kokkos::View<Real*> void_fraction;      ///< void fractions, written
    Kokkos::View<const TypeRef*> part_eos;  ///< per Part, its EOS instance
    EOSTable eos;                           ///< the EOS instances
    /// T and α of Particle i.
    KOKKOS_FUNCTION void operator()(const int i) const {
        const ThermoState s = thermoState(eos, part_eos(part_id(i)), rho(i), eint(i));
        temperature(i)      = s.T;
        void_fraction(i)    = s.alpha;
    }
};

/// Pass A, self pair included: for number_density, omega(i) ← Σ_j ∂W/∂h(r_ij, h_i) and
/// drhodt(i) ← Σ_j v_ij·∇W_ij(h_i); for mass, both terms weighted by m_j; for volume, Σ_j m_j ∂W/∂h and
/// Σ_j V_j v_ij·∇W_ij(h_i). With Gradient, grad_sum(i) ← Σ_j w_j v_ij ⊗ ∇W_ij(h_i) with the continuity's
/// weight w_j (1, m_j, V_j). FinishPassA applies the factors of i.
template <int D, class K, Discretisation Disc, bool Gradient = false>
struct PassA {
    K kernel;                             ///< the kernel
    Kokkos::View<const Real* [D]> v;      ///< velocities
    Kokkos::View<const Real*> h;          ///< smoothing lengths
    Kokkos::View<const Real*> mass;       ///< masses (mass and volume)
    Kokkos::View<const Real*> rho;        ///< densities (volume)
    Kokkos::View<Real*> omega_sum;        ///< the Ω sum, accumulated (in the omega field)
    Kokkos::View<Real*> continuity_sum;   ///< the continuity sum, accumulated (in the drhodt field)
    Kokkos::View<Real* [D][D]> grad_sum;  ///< the ∇v sum, accumulated (in the grad_v field; Gradient only)
    /// Adds neighbour j's terms to i.
    KOKKOS_FUNCTION void operator()(const int i, const int j, const Vec<D>& x_ij, const Real r2) const {
        const Real r = Kokkos::sqrt(r2);
        Real vx      = 0;
        for (int k = 0; k < D; ++k) vx += (v(i, k) - v(j, k)) * x_ij[k];
        if constexpr (Disc == Discretisation::number_density) {
            omega_sum(i) += kernel.template dWdh<D>(r, h(i));
            continuity_sum(i) += vx * kernel.template gradWFactor<D>(r, h(i));
            if constexpr (Gradient) addGradient(i, j, x_ij, kernel.template gradWFactor<D>(r, h(i)));
        } else {
            Real w_j = mass(j);  // m_j (mass) or V_j (volume)
            if constexpr (Disc == Discretisation::volume) w_j /= rho(j);
            omega_sum(i) += mass(j) * kernel.template dWdh<D>(r, h(i));
            continuity_sum(i) += w_j * vx * kernel.template gradWFactor<D>(r, h(i));
            if constexpr (Gradient) addGradient(i, j, x_ij, w_j * kernel.template gradWFactor<D>(r, h(i)));
        }
    }
    /// grad_sum(i) += weight v_ij ⊗ x_ij, with weight = w_j F_i (∇W_ij(h_i) = F_i x_ij).
    KOKKOS_FUNCTION void addGradient(const int i, const int j, const Vec<D>& x_ij, const Real weight) const {
        for (int a = 0; a < D; ++a) {
            const Real v_a = weight * (v(i, a) - v(j, a));
            for (int b = 0; b < D; ++b) grad_sum(i, a, b) += v_a * x_ij[b];
        }
    }
};

/// Stage 6 (owned): Ω_i = 1 − (∂h/∂ρ) Σ m_* ∂W/∂h with ∂h/∂ρ = −h/(Dρ) (m_* = m_i for number_density,
/// already in the sum otherwise), and dρ_i/dt from the continuity sum: ×m_i/Ω_i (number_density), ÷Ω_i
/// (mass), ×ρ_i/Ω_i (volume). Also starts pass B's accumulators: deint/dt with the PdV term from
/// continuity (before the density diffusion is added), dv/dt = 0 and v_sig = 0. With Gradient, ∇v_i from
/// its sum with the factor that makes tr ∇v_i = −(dρ_i/dt)/ρ_i: −V_i/Ω_i, −1/(ρ_iΩ_i), −1/Ω_i.
template <int D, Discretisation Disc, bool Gradient = false>
struct FinishPassA {
    Kokkos::View<const Real*> mass;     ///< masses
    Kokkos::View<const Real*> rho;      ///< densities
    Kokkos::View<const Real*> h;        ///< smoothing lengths
    Kokkos::View<const Real*> p;        ///< pressures
    Kokkos::View<Real*> omega;          ///< in: Σ ∂W/∂h; out: Ω
    Kokkos::View<Real*> drhodt;         ///< in: Σ v_ij·∇W; out: dρ/dt
    Kokkos::View<Real*> deintdt;        ///< out: the PdV term
    Kokkos::View<Real*> vsig;           ///< out: 0
    Kokkos::View<Real* [D]> dvdt;       ///< out: 0
    Kokkos::View<Real* [D][D]> grad_v;  ///< in: the ∇v sum; out: ∇v (Gradient only)
    /// Finishes Particle i.
    KOKKOS_FUNCTION void operator()(const int i) const {
        const Real dWdh_sum       = omega(i);  // pass A's sums, finished in place
        const Real continuity_sum = drhodt(i);
        if constexpr (Disc == Discretisation::number_density) {
            omega(i)  = 1 + h(i) / (D * rho(i)) * mass(i) * dWdh_sum;
            drhodt(i) = mass(i) / omega(i) * continuity_sum;
        } else if constexpr (Disc == Discretisation::mass) {
            omega(i)  = 1 + h(i) / (D * rho(i)) * dWdh_sum;
            drhodt(i) = continuity_sum / omega(i);
        } else {
            omega(i)  = 1 + h(i) / (D * rho(i)) * dWdh_sum;
            drhodt(i) = rho(i) / omega(i) * continuity_sum;
        }
        deintdt(i) = p(i) / (rho(i) * rho(i)) * drhodt(i);
        vsig(i)    = 0;
        for (int k = 0; k < D; ++k) dvdt(i, k) = 0;
        if constexpr (Gradient) {
            Real factor = -1 / omega(i);  // volume
            if constexpr (Disc == Discretisation::number_density) factor *= mass(i) / rho(i);
            if constexpr (Disc == Discretisation::mass) factor /= rho(i);
            for (int a = 0; a < D; ++a)
                for (int b = 0; b < D; ++b) grad_v(i, a, b) *= factor;
        }
    }
};

/// τ : ∇v for a symmetric τ (SymTensor order) and a full ∇v (row-major).
template <int D>
KOKKOS_INLINE_FUNCTION Real doubleDot(const SymTensor<D>& tau, const Tensor<D>& grad_v) {
    Real sum = 0;
    for (int a = 0; a < D; ++a) sum += tau[a] * grad_v[a * D + a];
    int k = D;
    for (int a = 0; a < D; ++a)
        for (int b = a + 1; b < D; ++b) sum += tau[k++] * (grad_v[a * D + b] + grad_v[b * D + a]);
    return sum;
}

/// Stage 7 (gradient group): σ_dev of every Particle, Owned and ghost, from its Part's material model
/// and its own ∇v. Tag Owned also adds the stress heating τ_i:∇v_i/ρ_i to du_i/dt.
template <int D>
struct MaterialStress {
    struct Owned {};                           ///< Owned Particles: σ_dev and the heating
    struct Ghost {};                           ///< ghosts: σ_dev only
    Kokkos::View<const Real*> rho;             ///< densities
    Kokkos::View<const Real*> p;               ///< pressures
    Kokkos::View<const int*> part_id;          ///< Parts
    Kokkos::View<const Real* [D][D]> grad_v;   ///< velocity gradients
    Kokkos::View<const TypeRef*> part_model;   ///< per Part, its material model instance
    MaterialModelTable models;                 ///< the material model instances
    Kokkos::View<Real * [NSym(D)]> sigma_dev;  ///< deviatoric stresses, written
    Kokkos::View<Real*> deintdt;               ///< deint/dt, the heating added (Owned)
    /// ∇v of i, and σ_dev(i) written.
    KOKKOS_FUNCTION Real stress(const int i, Tensor<D>& g) const {
        for (int a = 0; a < D; ++a)
            for (int b = 0; b < D; ++b) g[a * D + b] = grad_v(i, a, b);
        MaterialState<D> state{};
        state.rho              = rho(i);
        state.p                = p(i);
        const SymTensor<D> tau = deviatoricStress<D>(models, part_model(part_id(i)), state, g);
        for (int k = 0; k < NSym(D); ++k) sigma_dev(i, k) = tau[k];
        return doubleDot<D>(tau, g);
    }
    /// An Owned Particle: σ_dev and the heating.
    KOKKOS_FUNCTION void operator()(Owned, const int i) const {
        Tensor<D> g;
        deintdt(i) += stress(i, g) / rho(i);
    }
    /// A ghost: σ_dev.
    KOKKOS_FUNCTION void operator()(Ghost, const int i) const {
        Tensor<D> g;
        stress(i, g);
    }
};

/// Price's signal velocity √(c_i² + β v_r²) + √(c_j² + β v_r²) − v_r.
KOKKOS_INLINE_FUNCTION Real signalVelocity(Real c_i, Real c_j, Real v_r, Real beta) {
    return Kokkos::sqrt(c_i * c_i + beta * v_r * v_r) + Kokkos::sqrt(c_j * c_j + beta * v_r * v_r) - v_r;
}

/// The pressure term of dv_i/dt for the pair (i, j), as the factor of x_ij (∇W_ij(h) = F x_ij), in
/// the momentum equation of discretisation Disc (σ = −pI; see the file comment).
template <Discretisation Disc>
KOKKOS_INLINE_FUNCTION Real pressureFactor(Real m_i, Real m_j, Real rho_i, Real rho_j, Real p_i, Real p_j, Real omega_i,
                                           Real omega_j, Real F_i, Real F_j) {
    if constexpr (Disc == Discretisation::number_density) {
        const Real V_i = m_i / rho_i, V_j = m_j / rho_j;
        const Real a_i = p_i * V_i * V_i / omega_i, a_j = p_j * V_j * V_j / omega_j;
        return -(a_i * F_i + a_j * F_j) / m_i;
    } else if constexpr (Disc == Discretisation::mass) {
        const Real a_i = p_i / (omega_i * rho_i * rho_i), a_j = p_j / (omega_j * rho_j * rho_j);
        return -m_j * (a_i * F_i + a_j * F_j);
    } else {
        const Real a_i = p_i / omega_i, a_j = p_j / omega_j;
        return -(m_j / rho_j) * (a_i * F_i + a_j * F_j) / rho_i;
    }
}

/// τ x for a symmetric τ (SymTensor order).
template <int D>
KOKKOS_INLINE_FUNCTION Vec<D> symTimes(const SymTensor<D>& tau, const Vec<D>& x) {
    Vec<D> y;
    for (int a = 0; a < D; ++a) y[a] = tau[a] * x[a];
    int k = D;
    for (int a = 0; a < D; ++a)
        for (int b = a + 1; b < D; ++b, ++k) {
            y[a] += tau[k] * x[b];
            y[b] += tau[k] * x[a];
        }
    return y;
}

/// The weights A_i, A_j of the pressure term −(A_i p_i F_i + A_j p_j F_j) x_ij of dv_i/dt in
/// discretisation Disc, which the stress term (A_i F_i τ_i + A_j F_j τ_j) x_ij shares (σ = −pI + τ).
struct StressWeights {
    Real a_i;  ///< the weight of i's stress
    Real a_j;  ///< the weight of j's stress
};
/// The StressWeights of discretisation Disc for the pair (i, j).
template <Discretisation Disc>
KOKKOS_INLINE_FUNCTION StressWeights stressWeights(Real m_i, Real m_j, Real rho_i, Real rho_j, Real omega_i,
                                                   Real omega_j) {
    if constexpr (Disc == Discretisation::number_density) {
        const Real V_i = m_i / rho_i, V_j = m_j / rho_j;
        return {V_i * V_i / (omega_i * m_i), V_j * V_j / (omega_j * m_i)};
    } else if constexpr (Disc == Discretisation::mass) {
        return {m_j / (omega_i * rho_i * rho_i), m_j / (omega_j * rho_j * rho_j)};
    } else {
        const Real V_j = m_j / rho_j;
        return {V_j / (omega_i * rho_i), V_j / (omega_j * rho_i)};
    }
}

/// Pass B: momentum (discretisation Disc, σ = −pI), Price/Zisis dissipation on ρ, v and eint for
/// approaching pairs, and the largest v_sig,v of i. The momentum dissipation acts along v_r r̂ (radial)
/// or v_ij (full), blended by a 0/1 factor (G-02). The dissipation is the same in every discretisation.
/// With Gradient, momentum gains the deviatoric stress term of σ = −pI + τ.
template <int D, class K, Discretisation Disc, bool Gradient = false>
struct PassB {
    K kernel;                                        ///< the kernel
    Kokkos::View<const Real*> mass;                  ///< masses
    Kokkos::View<const Real*> rho;                   ///< densities
    Kokkos::View<const Real*> h;                     ///< smoothing lengths
    Kokkos::View<const Real*> p;                     ///< pressures
    Kokkos::View<const Real*> c;                     ///< sound speeds
    Kokkos::View<const Real*> eint;                  ///< specific internal energies
    Kokkos::View<const Real*> omega;                 ///< grad-h factors Ω
    Kokkos::View<const Real* [D]> v;                 ///< velocities
    Kokkos::View<const int*> part_id;                ///< Parts
    Kokkos::View<const TypeRef*> part_model;         ///< per Part, its material model instance
    MaterialModelTable models;                       ///< the material model instances
    Dissipation diss;                                ///< the dissipation coefficients
    Kokkos::View<Real* [D]> dvdt;                    ///< dv/dt, accumulated
    Kokkos::View<Real*> deintdt;                     ///< deint/dt, accumulated
    Kokkos::View<Real*> drhodt;                      ///< dρ/dt, the density diffusion added
    Kokkos::View<Real*> vsig;                        ///< the largest viscous signal velocity of i
    Kokkos::View<const Real * [NSym(D)]> sigma_dev;  ///< deviatoric stresses τ (Gradient only)

    /// Adds neighbour j's terms to i.
    KOKKOS_FUNCTION void operator()(const int i, const int j, const Vec<D>& x_ij, const Real r2) const {
        const Real r   = Kokkos::sqrt(r2);
        const Real F_i = kernel.template gradWFactor<D>(r, h(i));  // ∇W_ij(h_i) = F_i x_ij
        const Real F_j = kernel.template gradWFactor<D>(r, h(j));

        const Real pressure =
            pressureFactor<Disc>(mass(i), mass(j), rho(i), rho(j), p(i), p(j), omega(i), omega(j), F_i, F_j);

        // Dissipation. r̂ = x_ij/r (the self pair, r = 0, has x_ij = 0 and divides by 1).
        const Real r_safe = r + static_cast<Real>(r2 == 0);
        Vec<D> v_ij;
        Real vx = 0;
        for (int k = 0; k < D; ++k) {
            v_ij[k] = v(i, k) - v(j, k);
            vx += v_ij[k] * x_ij[k];
        }
        const Real v_r      = vx / r_safe;
        const Real rho_bar  = Real(0.5) * (rho(i) + rho(j));
        const Real F_hat    = Real(0.5) * (F_i + F_j) * r;  // r̂·½(∇W(h_i) + ∇W(h_j))
        const Real c_i      = effectiveSoundSpeed(models, part_model(part_id(i)), c(i), rho(i));
        const Real c_j      = effectiveSoundSpeed(models, part_model(part_id(j)), c(j), rho(j));
        const Real vsig_rho = signalVelocity(c_i, c_j, v_r, diss.beta_rho);
        const Real vsig_v   = signalVelocity(c_i, c_j, v_r, diss.beta_v);
        const Real vsig_u   = signalVelocity(c_i, c_j, v_r, diss.beta_eint);
        const Real approach = static_cast<Real>(vx < 0);
        const Real conducts = static_cast<Real>(static_cast<int>(diss.conductivity_across_parts) |
                                                static_cast<int>(part_id(i) == part_id(j)));
        const Real weight   = approach * mass(j) / rho_bar * F_hat;
        const Real full_v   = static_cast<Real>(diss.viscosity == Viscosity::full);

        for (int k = 0; k < D; ++k) {
            const Real viscous = full_v * v_ij[k] + (1 - full_v) * v_r * x_ij[k] / r_safe;
            dvdt(i, k) += pressure * x_ij[k] + weight * diss.alpha_v * vsig_v * viscous;
        }
        drhodt(i) += weight * diss.alpha_rho * (p(i) - p(j)) / (vsig_rho + static_cast<Real>(vsig_rho == 0));
        deintdt(i) -= weight * (Real(0.5) * diss.alpha_v * vsig_v * v_r * v_r -
                                conducts * diss.alpha_eint * vsig_u * (eint(i) - eint(j)));
        vsig(i) = Kokkos::max(vsig(i), vsig_v);

        if constexpr (Gradient) {
            const StressWeights w = stressWeights<Disc>(mass(i), mass(j), rho(i), rho(j), omega(i), omega(j));
            SymTensor<D> tau_i, tau_j;
            for (int k = 0; k < NSym(D); ++k) {
                tau_i[k] = sigma_dev(i, k);
                tau_j[k] = sigma_dev(j, k);
            }
            const Vec<D> ti = symTimes<D>(tau_i, x_ij), tj = symTimes<D>(tau_j, x_ij);
            for (int k = 0; k < D; ++k) dvdt(i, k) += w.a_i * F_i * ti[k] + w.a_j * F_j * tj[k];
        }
    }
};

/// Every Owned Particle's part_id indexes the Part tables (an out-of-range id would read past them).
/// A free function: nvcc refuses an extended lambda in a private member function.
/// The number of the first n_owned Particles whose part_id is outside [0, n_parts).
inline int countBadPartIds(const Kokkos::View<const int*>& part_id, std::size_t n_owned, std::size_t n_parts) {
    const int parts = static_cast<int>(n_parts);
    int bad         = 0;
    Kokkos::parallel_reduce(
        "sphiros::SpatialSolver::check_part_ids", static_cast<int>(n_owned),
        KOKKOS_LAMBDA(const int i, int& b) {
            b += static_cast<int>(part_id(i) < 0) | static_cast<int>(part_id(i) >= parts);
        },
        bad);
    return bad;
}

/// Throws std::out_of_range if any Owned Particle's part_id is outside [0, n_parts).
inline void checkPartIds(const Kokkos::View<const int*>& part_id, std::size_t n_owned, std::size_t n_parts) {
    if (const int bad = countBadPartIds(part_id, n_owned, n_parts); bad != 0)
        throw std::out_of_range("SpatialSolver: " + std::to_string(bad) + " Particles have a part_id outside [0, " +
                                std::to_string(n_parts) + ")");
}

/// min over the first n Owned Particles of h_i / v_sig,i. A free function: nvcc refuses an extended
/// lambda in a private member function.
inline Real minHOverVsig(const Kokkos::View<const Real*>& h, const Kokkos::View<const Real*>& vsig, int n) {
    Real min_ratio = Kokkos::reduction_identity<Real>::min();
    Kokkos::parallel_reduce(
        "sphiros::SpatialSolver::cfl", n, KOKKOS_LAMBDA(const int i, Real& m) { m = Kokkos::min(m, h(i) / vsig(i)); },
        Kokkos::Min<Real>(min_ratio));
    return min_ratio;
}

/// min over the first n Owned Particles of C_ν h_i²/ν_i (+∞ where ν_i = 0).
inline Real minViscousDt(const Kokkos::View<const Real*>& h, const Kokkos::View<const Real*>& rho,
                         const Kokkos::View<const int*>& part_id, const Kokkos::View<const TypeRef*>& part_model,
                         const MaterialModelTable& models, int n) {
    Real min_dt = Kokkos::reduction_identity<Real>::min();
    Kokkos::parallel_reduce(
        "sphiros::SpatialSolver::viscous_dt", n,
        KOKKOS_LAMBDA(const int i, Real& m) {
            const Real nu = kinematicViscosity(models, part_model(part_id(i)), rho(i));
            m             = Kokkos::min(m, kViscousDtFactor * h(i) * h(i) / nu);
        },
        Kokkos::Min<Real>(min_dt));
    return min_dt;
}

/// A host vector of TypeRefs as a device View.
inline Kokkos::View<const TypeRef*> toDevice(const std::vector<TypeRef>& refs, const std::string& label) {
    Kokkos::View<TypeRef*> view(label, refs.size());
    auto host = Kokkos::create_mirror_view(view);
    for (std::size_t k = 0; k < refs.size(); ++k) host(k) = refs[k];
    Kokkos::deep_copy(view, host);
    return view;
}

}  // namespace detail

/// The compressible spatial solver: computeRates runs the stages of one rate evaluation (h, the EOS, the
/// ghost refresh, the neighbour passes for Ω, dρ/dt, dv/dt and deint/dt, and the CFL bound) in place on the
/// store, for kernel Kernel, discretisation Disc and neighbour search Search.
template <int D, class Kernel, Discretisation Disc, template <int> class Search = BVHSearch>
class SpatialSolver {
   public:
    /// Copies the Part tables to the device and builds the ghost refresh.
    explicit SpatialSolver(const SpatialSolverConfig<D>& config)
        : config_(config),
          kernel_(makeKernel<Kernel>(config.kernel_params)),
          part_eos_(detail::toDevice(config.part_eos, "part_eos")),
          part_model_(detail::toDevice(config.part_material_model, "part_material_model")),
          ghosts_(config.mirror_planes, config.periodic, config.comm) {
        if (config.part_eos.size() != config.part_material_model.size())
            throw std::invalid_argument("SpatialSolver: part_eos and part_material_model differ in size");
    }

    /// One rate evaluation at the current state: writes h, p, c, Ω and the rates dρ/dt,
    /// dv/dt, deint/dt of the Owned Particles, and rebuilds the ghosts.
    RateStats computeRates(Particles<D>& particles) {
        const ProfilingRegion region("sphiros::SpatialSolver::computeRates");
        // A host branch, once per evaluation: the gradient group's passes are separate instantiations,
        // so an Euler store runs exactly the device code it always did (G-02).
        if (particles.allocated(FieldGroup::Gradient)) return evaluate<true>(particles);
        return evaluate<false>(particles);
    }

    /// Fills temperature and void_fraction of the Owned Particles from their Parts' EOS (0 where an EOS
    /// knows neither), when the store has the thermo group: the output writes them right after. The
    /// store is const as the observers see it; the fields are written through their View handles.
    void fillThermoState(const Particles<D>& particles) const {
        const ProfilingRegion region("sphiros::SpatialSolver::fillThermoState");
        if (!particles.allocated(FieldGroup::Thermo)) return;
        Kokkos::parallel_for(
            "sphiros::SpatialSolver::thermo_state", static_cast<int>(particles.n_owned()),
            detail::ThermoStateStage{particles.rho, particles.eint, particles.part_id, particles.temperature,
                                     particles.void_fraction, part_eos_, config_.eos});
    }

    /// Forwards to each Part's material model. Inviscid has no projection, so this does
    /// nothing until a model with has_projection exists.
    void project(Particles<D>&, ProjectionMode) const {}

   private:
    /// The stages of computeRates; Gradient adds ∇v (passes A and 6), stage 7 and pass B's stress terms.
    template <bool Gradient>
    RateStats evaluate(Particles<D>& particles) {
        const int n_owned = static_cast<int>(particles.n_owned());
        detail::checkPartIds(particles.part_id, particles.n_owned(), config_.part_eos.size());

        Kokkos::parallel_for("sphiros::SpatialSolver::h_and_eos", n_owned,
                             detail::SmoothingLengthAndEOS<D>{particles.mass, particles.rho, particles.eint,
                                                              particles.part_id, particles.h, particles.p, particles.c,
                                                              part_eos_, config_.eos, config_.eta});

        ghosts_.haloPointOne(particles, Kernel::kappa);
        search_.build(particles, Kernel::kappa);

        {
            const ProfilingRegion pass_a("sphiros::SpatialSolver::computeRates::pass_a");
            Kokkos::deep_copy(Kokkos::subview(particles.omega, std::make_pair(0, n_owned)), 0);
            Kokkos::deep_copy(Kokkos::subview(particles.drhodt, std::make_pair(0, n_owned)), 0);
            if constexpr (Gradient)
                Kokkos::deep_copy(
                    Kokkos::subview(particles.grad_v, std::make_pair(0, n_owned), Kokkos::ALL, Kokkos::ALL), 0);
            search_.forEachPair(detail::PassA<D, Kernel, Disc, Gradient>{kernel_, particles.v, particles.h,
                                                                         particles.mass, particles.rho, particles.omega,
                                                                         particles.drhodt, particles.grad_v});

            if (vsig_.extent(0) < static_cast<std::size_t>(n_owned))
                Kokkos::realloc(Kokkos::view_alloc(Kokkos::WithoutInitializing), vsig_, n_owned);
            Kokkos::parallel_for("sphiros::SpatialSolver::finish_pass_a", n_owned,
                                 detail::FinishPassA<D, Disc, Gradient>{
                                     particles.mass, particles.rho, particles.h, particles.p, particles.omega,
                                     particles.drhodt, particles.deintdt, vsig_, particles.dvdt, particles.grad_v});
        }
        ghosts_.haloPointTwo(particles);

        if constexpr (Gradient) {
            const ProfilingRegion stress("sphiros::SpatialSolver::computeRates::stress");
            using Stage7 = detail::MaterialStress<D>;
            const Stage7 stage7{particles.rho,       particles.p,      particles.part_id,
                                particles.grad_v,    part_model_,      config_.material_models,
                                particles.sigma_dev, particles.deintdt};
            const int n_total = static_cast<int>(particles.size());
            Kokkos::parallel_for("sphiros::SpatialSolver::stress_owned",
                                 Kokkos::RangePolicy<typename Stage7::Owned>(0, n_owned), stage7);
            Kokkos::parallel_for("sphiros::SpatialSolver::stress_ghosts",
                                 Kokkos::RangePolicy<typename Stage7::Ghost>(n_owned, n_total), stage7);
        }

        {
            const ProfilingRegion pass_b("sphiros::SpatialSolver::computeRates::pass_b");
            search_.forEachPair(detail::PassB<D, Kernel, Disc, Gradient>{
                kernel_, particles.mass, particles.rho, particles.h, particles.p, particles.c, particles.eint,
                particles.omega, particles.v, particles.part_id, part_model_, config_.material_models,
                config_.dissipation, particles.dvdt, particles.deintdt, particles.drhodt, vsig_, particles.sigma_dev});
        }

        const ProfilingRegion dt_bounds("sphiros::SpatialSolver::computeRates::dt_bounds");
        RateStats stats{detail::minHOverVsig(particles.h, vsig_, n_owned)};
        if constexpr (Gradient)
            stats.viscous_dt = detail::minViscousDt(particles.h, particles.rho, particles.part_id, part_model_,
                                                    config_.material_models, n_owned);
        return stats;
    }

    SpatialSolverConfig<D> config_;            ///< the configuration it was built with
    Kernel kernel_;                            ///< the kernel, from config_.kernel_params
    Kokkos::View<const TypeRef*> part_eos_;    ///< per Part, its EOS instance (device)
    Kokkos::View<const TypeRef*> part_model_;  ///< per Part, its material model instance (device)
    GhostRefresh<D> ghosts_;                   ///< the ghost refresh
    Search<D> search_;                         ///< the neighbour search
    Kokkos::View<Real*> vsig_{"vsig", 0};      ///< per Owned Particle, its largest signal velocity
};

}  // namespace sphiros
