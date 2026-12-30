// input::parse: the schema example parses into a resolved SimulationInput, and every class of input
// error is a start-up error whose message names the file, the entry and the key.
#include <gtest/gtest.h>

#include <string>

#include "input/simulation_input.hpp"
#include "kernels/kernel_types.hpp"

namespace {

using sphiros::Discretisation;
using sphiros::FieldId;
using sphiros::Real;
using sphiros::input::InputError;
using sphiros::input::parse;
using sphiros::input::SimulationInput;

// The schema example (examples/sod.yaml).
const std::string kSod = R"(
simulation:       {name: sod, dimension: 1, units: "SI"}
eos:              [ {name: gas, type: IdealGas, gamma: 1.4, pcutoff: 1.0e-6} ]
material_models:  [ {name: inviscid, type: Inviscid} ]
parts:            [ {name: left,  eos: gas, material_model: inviscid},
                    {name: right, eos: gas, material_model: inviscid} ]
particles:
  lattice:
    - {part: left,  box: [[0.0], [0.5]], spacing: 0.00125, state: {rho: 1.0,   eint: 2.5, v: [0.0]}}
    - {part: right, box: [[0.5], [1.0]], spacing: 0.01,    state: {rho: 0.125, eint: 2.0, v: [0.0]}}
solver:
  formulation:     compressible
  discretisation:  number_density
  kernel:          {type: gaussian, eta: 1.2}
  dissipation:     {alpha_rho: 0.5, beta_rho: 1.0, alpha_v: 1.0, beta_v: 2.0,
                    alpha_eint: 0.5, beta_eint: 1.0, conductivity_across_parts: true, viscosity: full}
  initial_density: {method: none}
time_integration: {scheme: leapfrog, cfl: 0.3, end_time: 0.2}
boundaries:
  mirror_planes:  [ {point: [0.0], normal: [-1.0], type: slip}, {point: [1.0], normal: [1.0], type: slip} ]
output:           {prefix: out/sod, every: {time: 0.01}, fields: [rho, p, eint, v, h]}
checkpoint:       {prefix: chk/sod, every: {steps: 500}, keep: 2}
)";

// kSod with the one occurrence of `from` replaced by `to`.
std::string withEdit(const std::string& from, const std::string& to) {
    std::string text = kSod;
    const auto pos   = text.find(from);
    EXPECT_NE(pos, std::string::npos) << from;
    EXPECT_EQ(text.find(from, pos + 1), std::string::npos) << "ambiguous edit: " << from;
    return text.replace(pos, from.size(), to);
}

// The InputError message parse() throws for `text`.
std::string errorFor(const std::string& text, const std::string& file = "sod.yaml") {
    try {
        parse(text, file);
    } catch (const InputError& e) {
        return e.what();
    }
    return "<no error>";
}

TEST(InputParse, TheSpecExampleParsesIntoAResolvedSetup) {
    const SimulationInput s = parse(kSod, "sod.yaml");
    EXPECT_EQ(s.simulation.name, "sod");
    EXPECT_EQ(s.simulation.dimension, 1);
    EXPECT_EQ(s.simulation.units, "SI");

    // One IdealGas instance; both Parts point at it, with dense part ids in input order.
    ASSERT_EQ(s.parts.size(), 2u);
    EXPECT_EQ(s.parts[0].name, "left");
    EXPECT_EQ(s.parts[1].name, "right");
    EXPECT_EQ(s.parts[0].eos.tag, (sphiros::kTagOf<sphiros::EOSTypes, sphiros::IdealGas>));
    EXPECT_EQ(s.parts[0].eos.slot, 0);
    EXPECT_EQ(s.parts[1].eos.slot, 0);
    EXPECT_EQ(s.eos.count<sphiros::IdealGas>(), 1);
    EXPECT_DOUBLE_EQ(s.eos.get<0>(0).gamma, 1.4);
    EXPECT_DOUBLE_EQ(s.eos.get<0>(0).pcutoff, 1.0e-6);
    EXPECT_EQ(s.parts[0].material_model.tag, (sphiros::kTagOf<sphiros::MaterialModelTypes, sphiros::Inviscid>));

    // Lattice states are density and internal energy.
    ASSERT_EQ(s.lattice.size(), 2u);
    EXPECT_EQ(s.lattice[1].part_id, 1);
    EXPECT_DOUBLE_EQ(s.lattice[0].eint, 2.5);
    EXPECT_DOUBLE_EQ(s.lattice[1].eint, 2.0);
    EXPECT_DOUBLE_EQ(s.lattice[1].spacing, 0.01);
    EXPECT_EQ(s.lattice[0].hi, std::vector<Real>{0.5});

    EXPECT_EQ(s.solver.discretisation, Discretisation::number_density);
    EXPECT_EQ(s.solver.kernel, (sphiros::kTagOf<sphiros::KernelTypes, sphiros::Gaussian>));
    EXPECT_DOUBLE_EQ(s.solver.eta, 1.2);
    EXPECT_DOUBLE_EQ(s.solver.dissipation.beta_v, 2.0);
    EXPECT_TRUE(s.solver.dissipation.conductivity_across_parts);
    EXPECT_EQ(s.solver.dissipation.viscosity, sphiros::Viscosity::full);

    EXPECT_FALSE(s.time.dt.has_value());
    EXPECT_DOUBLE_EQ(*s.time.cfl, 0.3);
    EXPECT_DOUBLE_EQ(s.time.end_time, 0.2);

    ASSERT_EQ(s.mirror_planes.size(), 2u);
    EXPECT_EQ(s.mirror_planes[0].normal, std::vector<Real>{-1.0});

    ASSERT_TRUE(s.output.has_value());
    EXPECT_DOUBLE_EQ(*s.output->every.time, 0.01);
    EXPECT_EQ(s.output->fields,
              (std::vector<FieldId>{FieldId::rho, FieldId::p, FieldId::eint, FieldId::v, FieldId::h}));
    ASSERT_TRUE(s.checkpoint.has_value());
    EXPECT_EQ(*s.checkpoint->every.steps, 500);
    EXPECT_EQ(s.checkpoint->keep, 2);
}

TEST(InputParse, OmittedOptionalKeysTakeTheirDefaults) {
    const SimulationInput s = parse(R"(
simulation:       {name: t, dimension: 2}
eos:              [ {name: gas, type: IdealGas, gamma: 1.4} ]
material_models:  [ {name: inv, type: Inviscid} ]
parts:            [ {name: a, eos: gas, material_model: inv} ]
particles:
  lattice: [ {part: a, box: [[0, 0], [1, 1]], spacing: 0.5, state: {rho: 1.0, eint: 3.0}} ]
solver:           {kernel: {type: cubic_spline}}
time_integration: {scheme: leapfrog, dt: 1.0e-3, end_time: 1.0}
)",
                                    "t.yaml");
    EXPECT_EQ(s.simulation.units, "");
    EXPECT_DOUBLE_EQ(s.eos.get<0>(0).pcutoff, 0.0);
    EXPECT_DOUBLE_EQ(s.lattice[0].eint, 3.0);
    EXPECT_EQ(s.lattice[0].v, (std::vector<Real>{0.0, 0.0}));
    EXPECT_EQ(s.solver.kernel, (sphiros::kTagOf<sphiros::KernelTypes, sphiros::CubicSpline>));
    EXPECT_EQ(s.solver.discretisation, Discretisation::number_density);
    EXPECT_DOUBLE_EQ(s.solver.eta, 1.2);
    EXPECT_DOUBLE_EQ(s.solver.dissipation.alpha_rho, 0.5);  // the defaults
    EXPECT_DOUBLE_EQ(s.solver.dissipation.beta_eint, 1.0);
    EXPECT_EQ(s.solver.dissipation.viscosity, sphiros::Viscosity::radial);  // energy-conserving
    EXPECT_EQ(s.solver.initial_density.method, sphiros::input::InitialDensityMethod::none);
    EXPECT_DOUBLE_EQ(*s.time.dt, 1.0e-3);
    EXPECT_EQ(s.time.dt_min, 1.0e-30);  // very low: only a collapsed or NaN dt stops a run
    EXPECT_TRUE(s.mirror_planes.empty());
    EXPECT_FALSE(s.output.has_value());
    EXPECT_FALSE(s.checkpoint.has_value());
}

TEST(InputParse, WaterPhaseChangeTakesTheReferenceWaterWhereKeysAreOmitted) {
    const SimulationInput s = parse(R"(
simulation:       {name: t, dimension: 1, units: SI}
eos:              [ {name: water, type: WaterPhaseChange, K0: 2.2e9, rhov_c6: -60.0} ]
material_models:  [ {name: inv, type: Inviscid} ]
parts:            [ {name: a, eos: water, material_model: inv} ]
particles:
  lattice: [ {part: a, box: [[0], [1]], spacing: 0.5, state: {rho: 1000.0, eint: 8.4e4}} ]
solver:           {kernel: {type: cubic_spline}}
time_integration: {scheme: leapfrog, dt: 1.0e-6, end_time: 1.0e-5}
)",
                                    "t.yaml");
    const auto& water       = s.eos.get<sphiros::kTagOf<sphiros::EOSTypes, sphiros::WaterPhaseChange>>(0);
    EXPECT_EQ(water.K0, 2.2e9);
    EXPECT_EQ(water.rhov_c[5], -60.0);
    EXPECT_EQ(water.gamma_l, 7.5);  // the defaults
    EXPECT_EQ(water.Tc, 647.096);
    EXPECT_EQ(water.psat_a[0], -7.85823);
    EXPECT_EQ(water.rhol_b[5], -6.75615e5);
}

// ---- One test per class of error, with the exact message -------------------------------------------

TEST(InputParse, AnUnknownKeyIsAnError) {
    EXPECT_EQ(errorFor(withEdit("gamma: 1.4, pcutoff", "gama: 1.4, pcutoff")),
              "sod.yaml: eos[0] 'gas': gama: unknown key (expected one of: name, type, gamma, pcutoff)");
    EXPECT_EQ(errorFor(withEdit("checkpoint:", "chekpoint:")),
              "sod.yaml: chekpoint: unknown section (expected one of: simulation, eos, material_models, parts, "
              "particles, solver, time_integration, boundaries, output, checkpoint)");
    EXPECT_EQ(errorFor(withEdit("{method: none}", "{method: none, shepard: true}")),
              "sod.yaml: solver.initial_density: shepard: unknown key (expected one of: method)");
}

TEST(InputParse, AKernelTakesItsOwnParametersOnly) {
    // sinc's exponent n: given, or its default 5.
    SimulationInput s = parse(withEdit("{type: gaussian, eta: 1.2}", "{type: sinc, n: 7.5, eta: 1.2}"), "sod.yaml");
    EXPECT_EQ(s.solver.kernel, (sphiros::kTagOf<sphiros::KernelTypes, sphiros::Sinc>));
    EXPECT_EQ(s.solver.kernel_params, (std::vector<Real>{7.5}));
    s = parse(withEdit("{type: gaussian, eta: 1.2}", "{type: sinc}"), "sod.yaml");
    EXPECT_EQ(s.solver.kernel_params, (std::vector<Real>{5.0}));
    // A kernel without parameters gives none, and refuses another kernel's.
    s = parse(withEdit("{type: gaussian, eta: 1.2}", "{type: wendland_c4}"), "sod.yaml");
    EXPECT_EQ(s.solver.kernel, (sphiros::kTagOf<sphiros::KernelTypes, sphiros::WendlandC4>));
    EXPECT_TRUE(s.solver.kernel_params.empty());
    // η left out: the kernel's own default (Wendland C4 1.8, C2 1.5); given, it wins.
    EXPECT_DOUBLE_EQ(s.solver.eta, 1.8);
    s = parse(withEdit("{type: gaussian, eta: 1.2}", "{type: wendland_c2}"), "sod.yaml");
    EXPECT_DOUBLE_EQ(s.solver.eta, 1.5);
    s = parse(withEdit("{type: gaussian, eta: 1.2}", "{type: wendland_c2, eta: 1.3}"), "sod.yaml");
    EXPECT_DOUBLE_EQ(s.solver.eta, 1.3);
    EXPECT_EQ(errorFor(withEdit("{type: gaussian, eta: 1.2}", "{type: gaussian, n: 3}")),
              "sod.yaml: solver.kernel: n: unknown key (expected one of: type, eta)");
    EXPECT_EQ(errorFor(withEdit("{type: gaussian, eta: 1.2}", "{type: sinc, n: 1.5}")),
              "sod.yaml: solver.kernel: n: must be at least 2, got 1.5");
}

TEST(InputParse, AMissingRequiredParameterIsAnError) {
    EXPECT_EQ(errorFor(withEdit("type: IdealGas, gamma: 1.4, ", "type: IdealGas, ")),
              "sod.yaml: eos[0] 'gas': gamma: missing required parameter");
    EXPECT_EQ(errorFor(withEdit("{name: sod, dimension: 1, units: \"SI\"}", "{name: sod}")),
              "sod.yaml: simulation: dimension: missing required key");
    EXPECT_EQ(errorFor(withEdit("cfl: 0.3, ", "")), "sod.yaml: time_integration: give exactly one of dt and cfl");
}

TEST(InputParse, AnUnknownTypeIsAnError) {
    EXPECT_EQ(errorFor(withEdit("type: IdealGas", "type: IdealGaz")),
              "sod.yaml: eos[0] 'gas': type: unknown EOS type 'IdealGaz' (known: IdealGas, StiffenedGas, Tait, JWL, "
              "JWLIsentropic, MieGruneisen, WaterPhaseChange)");
    EXPECT_EQ(errorFor(withEdit("type: Inviscid", "type: Elastic")),
              "sod.yaml: material_models[0] 'inviscid': type: unknown material-model type 'Elastic' (known: Inviscid, "
              "Newtonian)");
    EXPECT_EQ(errorFor(withEdit("type: gaussian", "type: quintic")),
              "sod.yaml: solver.kernel: type: unknown kernel 'quintic' (known: gaussian, cubic_spline, "
              "quartic_spline, quintic_spline, wendland_c2, wendland_c4, wendland_c6, sinc)");
    EXPECT_EQ(errorFor(withEdit("number_density", "density")),
              "sod.yaml: solver: discretisation: unknown value 'density' (known: number_density, mass, volume)");
    EXPECT_EQ(errorFor(withEdit("viscosity: full}", "viscosity: tensor}")),
              "sod.yaml: solver.dissipation: viscosity: unknown value 'tensor' (known: radial, full)");
}

TEST(InputParse, ADanglingNameIsAnError) {
    EXPECT_EQ(errorFor(withEdit("{name: right, eos: gas,", "{name: right, eos: air,")),
              "sod.yaml: parts[1] 'right': eos: no EOS named 'air'");
    EXPECT_EQ(errorFor(withEdit("{name: left,  eos: gas, material_model: inviscid}",
                                "{name: left,  eos: gas, material_model: viscous}")),
              "sod.yaml: parts[0] 'left': material_model: no material model named 'viscous'");
    EXPECT_EQ(errorFor(withEdit("{part: right,", "{part: middle,")),
              "sod.yaml: particles.lattice[1]: part: no Part named 'middle'");
    EXPECT_EQ(errorFor(withEdit("fields: [rho, p, eint, v, h]", "fields: [rho, pressure]")),
              "sod.yaml: output: fields: unknown output field 'pressure'");
}

TEST(InputParse, AStateIsDensityAndInternalEnergyNeverPressure) {
    EXPECT_EQ(errorFor(withEdit("state: {rho: 1.0,   eint: 2.5,", "state: {rho: 1.0,   p: 1.0,")),
              "sod.yaml: particles.lattice[0].state: p: unknown key (expected one of: rho, eint, v)");
    EXPECT_EQ(errorFor(withEdit("state: {rho: 1.0,   eint: 2.5,", "state: {rho: 1.0,")),
              "sod.yaml: particles.lattice[0].state: eint: missing required key");
    EXPECT_EQ(errorFor(withEdit("state: {rho: 1.0,   eint: 2.5,", "state: {rho: 1.0,   eint: .nan,")),
              "sod.yaml: particles.lattice[0].state: eint: is not finite");
}

TEST(InputParse, VectorsMustHaveDimensionComponents) {
    EXPECT_EQ(errorFor(withEdit("box: [[0.0], [0.5]]", "box: [[0.0, 0.0], [0.5, 1.0]]")),
              "sod.yaml: particles.lattice[0]: box: expected 1 component (dimension 1), got 2");
    EXPECT_EQ(errorFor(withEdit("normal: [-1.0]", "normal: [-1.0, 0.0]")),
              "sod.yaml: boundaries.mirror_planes[0]: normal: expected 1 component (dimension 1), got 2");
}

// Mirror ghosts need pairwise orthogonal or parallel planes: a wedge has no finite image set.
TEST(InputParse, MirrorPlanesMustBeOrthogonalOrParallel) {
    const auto with = [](const std::string& planes) {
        return R"(
simulation:       {name: t, dimension: 2}
eos:              [ {name: gas, type: IdealGas, gamma: 1.4} ]
material_models:  [ {name: inv, type: Inviscid} ]
parts:            [ {name: a, eos: gas, material_model: inv} ]
particles:
  lattice: [ {part: a, box: [[0, 0], [1, 1]], spacing: 0.5, state: {rho: 1.0, eint: 3.0}} ]
solver:           {kernel: {type: cubic_spline}}
time_integration: {scheme: leapfrog, dt: 1.0e-3, end_time: 1.0}
boundaries:
  mirror_planes: )" +
               planes + "\n";
    };
    EXPECT_NO_THROW(
        parse(with("[ {point: [0, 0], normal: [-1, 0], type: slip}, {point: [0, 0], normal: [0, -1], type: stick},"
                   " {point: [1, 1], normal: [2, 0], type: slip} ]"),
              "t.yaml"));
    EXPECT_EQ(
        errorFor(
            with("[ {point: [0, 0], normal: [-1, 0], type: slip}, {point: [0, 0], normal: [-1, -1], type: slip} ]"),
            "t.yaml"),
        "t.yaml: boundaries.mirror_planes[1]: normal: neither orthogonal nor parallel to mirror_planes[0]");
}

// ---- Navier–Stokes: the Newtonian model, moving walls, periodic axes --------------------

// A 2D input with a Newtonian fluid; `boundaries` replaced by the argument.
std::string viscous(const std::string& boundaries,
                    const std::string& model = "{name: water, type: Newtonian, mu: 1.0e-3}") {
    return R"(
simulation:       {name: t, dimension: 2}
eos:              [ {name: gas, type: IdealGas, gamma: 1.4} ]
material_models:  [ )" +
           model + R"( ]
parts:            [ {name: a, eos: gas, material_model: water} ]
particles:
  lattice: [ {part: a, box: [[0, 0], [1, 1]], spacing: 0.5, state: {rho: 1.0, eint: 3.0}} ]
solver:           {kernel: {type: cubic_spline}}
time_integration: {scheme: leapfrog, dt: 1.0e-3, end_time: 1.0}
boundaries:
)" + boundaries +
           "\n";
}

TEST(InputParse, ANewtonianFluidHasANonNegativeViscosity) {
    const SimulationInput s = parse(viscous("  mirror_planes: []"), "t.yaml");
    ASSERT_EQ(s.parts.size(), 1u);
    constexpr int kNewtonian   = sphiros::kTagOf<sphiros::MaterialModelTypes, sphiros::Newtonian>;
    const sphiros::TypeRef ref = s.parts[0].material_model;
    ASSERT_EQ(ref.tag, kNewtonian);
    EXPECT_EQ(s.material_models.template get<kNewtonian>(ref.slot).mu, 1.0e-3);
    EXPECT_NO_THROW(parse(viscous("  mirror_planes: []", "{name: water, type: Newtonian, mu: 0}"), "t.yaml"));
    EXPECT_EQ(errorFor(viscous("  mirror_planes: []", "{name: water, type: Newtonian, mu: -1}"), "t.yaml"),
              "t.yaml: material_models[0] 'water': mu: must be at least 0, got -1");
    EXPECT_EQ(errorFor(viscous("  mirror_planes: []", "{name: water, type: Newtonian}"), "t.yaml"),
              "t.yaml: material_models[0] 'water': mu: missing required parameter");
}

TEST(InputParse, AStickPlaneTakesATangentialVelocity) {
    const SimulationInput s =
        parse(viscous("  mirror_planes: [ {point: [0, 1], normal: [0, 1], type: stick, velocity: [0.5, 0]},"
                      " {point: [0, 0], normal: [0, -1], type: stick} ]"),
              "t.yaml");
    ASSERT_EQ(s.mirror_planes.size(), 2u);
    EXPECT_EQ(s.mirror_planes[0].velocity, (std::vector<Real>{0.5, 0.0}));
    EXPECT_EQ(s.mirror_planes[1].velocity, (std::vector<Real>{0.0, 0.0}));
    EXPECT_EQ(errorFor(viscous("  mirror_planes: [ {point: [0, 1], normal: [0, 1], type: slip, velocity: [0.5, 0]} ]"),
                       "t.yaml"),
              "t.yaml: boundaries.mirror_planes[0]: velocity: only a stick plane takes a velocity");
    EXPECT_EQ(
        errorFor(viscous("  mirror_planes: [ {point: [0, 1], normal: [0, 1], type: stick, velocity: [0.5, 0.1]} ]"),
                 "t.yaml"),
        "t.yaml: boundaries.mirror_planes[0]: velocity: must be tangential to the plane");
}

TEST(InputParse, PeriodicAxesNameAnAxisAndARange) {
    const SimulationInput s =
        parse(viscous("  periodic: [ {axis: x, range: [0, 1]}, {axis: y, range: [-0.5, 0.5]} ]"), "t.yaml");
    ASSERT_EQ(s.periodic.size(), 2u);
    EXPECT_EQ(s.periodic[0].axis, 0);
    EXPECT_EQ(s.periodic[0].lo, 0.0);
    EXPECT_EQ(s.periodic[0].hi, 1.0);
    EXPECT_EQ(s.periodic[1].axis, 1);
    EXPECT_EQ(s.periodic[1].lo, -0.5);
    EXPECT_NO_THROW(parse(viscous("  periodic: [ {axis: x, range: [0, 1]} ]\n"
                                  "  mirror_planes: [ {point: [0, 0], normal: [0, -1], type: stick} ]"),
                          "t.yaml"));
    EXPECT_EQ(errorFor(viscous("  periodic: [ {axis: z, range: [0, 1]} ]"), "t.yaml"),
              "t.yaml: boundaries.periodic[0]: axis: axis z is not one of the 2 dimensions");
    EXPECT_EQ(errorFor(viscous("  periodic: [ {axis: w, range: [0, 1]} ]"), "t.yaml"),
              "t.yaml: boundaries.periodic[0]: axis: unknown value 'w' (known: x, y, z)");
    EXPECT_EQ(errorFor(viscous("  periodic: [ {axis: x, range: [1, 1]} ]"), "t.yaml"),
              "t.yaml: boundaries.periodic[0]: range: hi must exceed lo");
    EXPECT_EQ(errorFor(viscous("  periodic: [ {axis: x, range: [0, 1]}, {axis: x, range: [0, 2]} ]"), "t.yaml"),
              "t.yaml: boundaries.periodic[1]: axis: axis x is periodic twice");
    EXPECT_EQ(errorFor(viscous("  periodic: [ {axis: x, range: [0, 1]} ]\n"
                               "  mirror_planes: [ {point: [0, 0], normal: [-1, 0], type: slip} ]"),
                       "t.yaml"),
              "t.yaml: boundaries.mirror_planes[0]: normal: crosses the periodic axis x");
}

TEST(InputParse, DuplicateNamesAndBadValuesAreErrors) {
    EXPECT_EQ(errorFor(withEdit("{name: right, eos: gas,", "{name: left, eos: gas,")),
              "sod.yaml: parts[1] 'left': name: duplicate Part name");
    EXPECT_EQ(errorFor(withEdit("dimension: 1", "dimension: 4")),
              "sod.yaml: simulation: dimension: must be 1, 2 or 3, got 4");
    EXPECT_EQ(errorFor(withEdit("gamma: 1.4", "gamma: fast")),
              "sod.yaml: eos[0] 'gas': gamma: expected a number, got 'fast'");
    EXPECT_EQ(errorFor(withEdit("spacing: 0.01,", "spacing: 0.03,")),
              "sod.yaml: particles.lattice[1]: spacing: the box length 0.5 along axis 0 is not a whole number of "
              "spacings 0.03");
    EXPECT_EQ(errorFor(withEdit("formulation:     compressible", "formulation:     incompressible")),
              "sod.yaml: solver: formulation: unknown value 'incompressible' (known: compressible)");
}

TEST(InputParse, DtMinIsAPositiveNumber) {
    EXPECT_EQ(parse(withEdit("cfl: 0.3, ", "cfl: 0.3, dt_min: 1.0e-9, "), "sod.yaml").time.dt_min, 1.0e-9);
    EXPECT_EQ(errorFor(withEdit("cfl: 0.3, ", "cfl: 0.3, dt_min: 0, ")),
              "sod.yaml: time_integration: dt_min: must be positive, got 0");
}

TEST(InputParse, AFilePartMapIsChecked) {
    const auto with = [&](const std::string& map) {
        return withEdit("particles:\n  lattice:",
                        "particles:\n  file: {path: c.vtkhdf, part_field: id, part_map: " + map + "}\n  lattice:");
    };
    EXPECT_EQ(errorFor(with("{1: {part: left, mass: 1.0}, 2: {part: left, mass: 2.0}}")),
              "sod.yaml: particles.file.part_map[2]: mass: differs from the mass of file id 1 for the same Part");
    EXPECT_EQ(errorFor(with("{1: {part: left, mass: 1.0}, 01: {part: right, mass: 1.0}}")),
              "sod.yaml: particles.file.part_map: 1: duplicate file Part id");
    EXPECT_EQ(errorFor(with("{1: {part: nowhere, mass: 1.0}}")),
              "sod.yaml: particles.file.part_map[1]: part: no Part named 'nowhere'");
}

TEST(InputParse, AYamlSyntaxErrorNamesTheFile) {
    EXPECT_EQ(errorFor("simulation: {name: sod"),
              "sod.yaml: invalid YAML: end of map flow not found (line 1, column 1)");
}

}  // namespace
