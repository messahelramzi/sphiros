/// \file
/// How two mirror planes meet (spec §8), shared by `input` (which rejects oblique pairs at start-up)
/// and `ghosts` (which combines orthogonal planes into corner, edge and vertex images).
#pragma once

namespace sphiros {

/// How two mirror planes meet, from the cosine of the angle between their unit normals. Mirror images
/// exist only for pairwise orthogonal or parallel planes (spec §8): `input` rejects the rest, and the
/// ghosts module combines only orthogonal planes into corner images.
enum class PlanePair { orthogonal, parallel, oblique };

/// Classifies two planes from the cosine of the angle between their unit normals, within 1e-9.
inline PlanePair planePair(double cosine) {
    constexpr double tol = 1e-9;  // normals are normalised by input; typed values need some slack
    const double c       = cosine < 0 ? -cosine : cosine;
    if (c < tol) return PlanePair::orthogonal;
    if (c > 1 - tol && c < 1 + tol) return PlanePair::parallel;
    return PlanePair::oblique;
}

}  // namespace sphiros
