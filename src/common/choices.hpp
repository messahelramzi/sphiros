/// \file
/// One-per-Simulation choices that are template parameters of the Spatial solver and the integrator,
/// and the per-plane mirror rule: `input` parses them, the start-up dispatch turns them into template arguments, and
/// the device-side modules use them without including `input`.
#pragma once

namespace sphiros {

/// The compressible formulation's discretisation: it selects the matched density equation,
/// momentum equation and Ω mass factor together.
enum class Discretisation { number_density, mass, volume };

/// The time integrator.
enum class Integrator { leapfrog };

/// When the integrator calls project(): after the predictor (clamp only), or after the update (clamp
/// and increment history). Shared by `time_integrators` and `material_models`.
enum class ProjectionMode { predict, update };

/// A mirror plane's velocity rule: slip reflects the normal velocity, stick sets v_g = −v.
enum class MirrorType { slip, stick };

}  // namespace sphiros
