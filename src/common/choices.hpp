// One-per-Simulation choices that are template parameters of the Spatial solver and the integrator
// (spec §4), and the per-plane mirror rule: `input` parses them, the start-up dispatch turns them into template arguments, and the
// device-side modules use them without including `input`.
#pragma once

namespace sphiros {

/// The compressible formulation's discretisation (spec §4.4): it selects the matched density equation,
/// momentum equation and Ω mass factor together. Values are the Fortran `pa_sph` codes.
enum class Discretisation { mass = 1, volume = 2, number_density = 4 };

/// The time integrator (spec §4.5).
enum class Integrator { leapfrog };

/// When the integrator calls project(): after the predictor (clamp only), or after the update (clamp
/// and increment history) (spec §6.2, ticket 18). Shared by `time_integrators` and `material_models`.
enum class ProjectionMode { predict, update };

/// A mirror plane's velocity rule (spec §8): slip reflects the normal velocity, stick sets v_g = −v.
enum class MirrorType { slip, stick };

}  // namespace sphiros
