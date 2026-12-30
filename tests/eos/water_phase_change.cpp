// The water phase-change EOS per point. Expected values are printed by
// tests/validation/eos_models.py (WaterPhaseChange), an independent model: it solves T by bisection
// and takes the liquid and vapour sound speeds from the thermodynamic identity by complex step.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <initializer_list>
#include <utility>

#include "eos/water_phase_change.hpp"

namespace {

using sphiros::Real;
using sphiros::WaterPhaseChange;

// Water, every parameter at its default.
WaterPhaseChange water() {
    std::array<Real, WaterPhaseChange::params.size()> values{};
    for (std::size_t k = 0; k < values.size(); ++k) values[k] = WaterPhaseChange::params[k].default_value;
    return WaterPhaseChange(values);
}

struct Reference {
    Real rho, eint, p, c, T, alpha;
};

// Compressed liquid, a mixture of void fraction 0.3, one of 0.99 and vapour, at four temperatures.
constexpr Reference kStates[] = {
    {1008.0, 7.0e4, 23495598.87607649, 1622.54109277975, 289.72501194457715, 0.0},
    {700.0, 8.0e4, 2194.739899427627, 3.732272507432434, 292.1098575024731, 0.298858145217356},
    {10.0, 1.2e5, 3578.313489855409, 21.9125383613817, 300.18531631560086, 0.9899901205162235},
    {0.007, 2.53e6, 946.3710727800003, 423.5621751591849, 293.0557272469522, 1.0},
    {983.0, 3.2e5, 23531312.657364856, 1645.1728297350708, 349.4478977544195, 0.0},
    {680.0, 3.4e5, 49379.78511981616, 18.005697287388095, 354.1525911589796, 0.2998812807992524},
    {10.0, 5.0e5, 80668.42397169584, 104.63972510960654, 366.8586102590922, 0.9901097342365363},
    {0.13, 2.65e6, 22676.66278019999, 481.1199395427089, 378.11385029770327, 1.0},
    {899.0, 7.4e5, 25051169.427621823, 1725.606106639968, 449.7823459149546, 0.0},
    {625.0, 7.8e5, 1121010.4927868152, 93.65719144471882, 458.06007122658764, 0.29305760529062524},
    {13.7, 1.0e6, 465170.63193338993, 218.20362228493687, 422.28719376883265, 0.9877555679744022},
    {2.4, 2.8e6, 536366.082096, 544.5785032716403, 484.43650411114277, 1.0},
    {763.0, 1.17e6, 45867097.395651035, 1938.1653492913897, 552.5057095078835, 0.0},
    {540.0, 1.2e6, 6335559.7928820085, 262.2396762178032, 552.311168323304, 0.2946595245440081},
    {38.7, 1.5e6, 2414487.2003805316, 312.7748984046315, 495.2624009621548, 0.9677574566648968},
    {15.7, 2.92e6, 4124796.120377998, 590.4551009395886, 569.4946271618938, 1.0},
};

}  // namespace

TEST(WaterPhaseChange, PressureAndSoundSpeedMatchTheReferenceModelInEveryPhase) {
    const auto eos = water();
    for (const Reference& s : kStates) {
        const auto pc = eos.eval(s.rho, s.eint);
        EXPECT_NEAR(pc.p, s.p, 1e-9 * s.p) << "rho " << s.rho << " eint " << s.eint;
        EXPECT_NEAR(pc.c, s.c, 1e-7 * s.c) << "rho " << s.rho << " eint " << s.eint;
    }
}

TEST(WaterPhaseChange, TemperatureAndVoidFractionMatchTheReferenceModel) {
    const auto eos = water();
    for (const Reference& s : kStates) {
        const auto state = eos.thermoState(s.rho, s.eint);
        EXPECT_NEAR(state.T, s.T, 1e-9 * s.T) << "rho " << s.rho << " eint " << s.eint;
        EXPECT_NEAR(state.alpha, s.alpha, 1e-9) << "rho " << s.rho << " eint " << s.eint;
    }
}

TEST(WaterPhaseChange, SoundSpeedIsThermodynamicallyConsistentInTheLiquidAndTheVapour) {
    const auto eos = water();
    for (const Reference& s : kStates) {
        if (s.alpha != 0.0 && s.alpha != 1.0) continue;  // the mixture's is Wood's, not the identity
        const Real hr = 1e-6 * s.rho, hu = 1e-6 * s.eint;
        const Real dp_drho = (eos.eval(s.rho + hr, s.eint).p - eos.eval(s.rho - hr, s.eint).p) / (2 * hr);
        const Real dp_du   = (eos.eval(s.rho, s.eint + hu).p - eos.eval(s.rho, s.eint - hu).p) / (2 * hu);
        const auto pc      = eos.eval(s.rho, s.eint);
        EXPECT_NEAR(pc.c * pc.c, dp_drho + pc.p / (s.rho * s.rho) * dp_du, 1e-5 * pc.c * pc.c)
            << "rho " << s.rho << " eint " << s.eint;
    }
}

// States at a known T, from the reference model's balance: (ρ, eint, T). At each T: compressed liquid,
// mixtures of void fraction 0.1, 0.9 and 0.999, and vapour; then the hard cases (below).
struct Known {
    Real rho, eint, T;
};
constexpr Known kSweep[] = {
    {1019.8566800711629, 29291.100000000097, 280.0},
    {899.8743099978412, 29293.22060909139, 280.0},
    {99.9928678538028, 29462.857597855458, 280.0},
    {1.0075393884780621, 48212.18023728057, 280.0},
    {0.003843792899007017, 2511580.98, 280.0},
    {1009.165777020681, 196731.1000000001, 320.0},
    {890.4475593625003, 196750.18820879952, 320.0},
    {99.00233213951515, 198276.24986805377, 320.0},
    {1.0609852706707126, 356771.5111017492, 320.0},
    {0.03583936832099054, 2568012.98, 320.0},
    {986.7287903596289, 364171.1000000001, 360.0},
    {870.6808988662914, 364269.3542361365, 360.0},
    {97.07875364266978, 372102.11220236006, 360.0},
    {1.345488171246625, 999349.7688012049, 360.0},
    {0.189242744858549, 2624444.98, 360.0},
    {956.2421999121153, 531611.1000000001, 400.0},
    {843.8800078231169, 531959.7438221629, 400.0},
    {94.98124756793138, 559489.4657845049, 400.0},
    {2.3050259863521516, 1806734.84941997, 400.0},
    {0.6844512680165848, 2680876.98, 400.0},
    {918.6724106756551, 699051.1000000001, 440.0},
    {810.9765013857492, 700014.2056297921, 440.0},
    {93.51470325091861, 774221.1434546683, 440.0},
    {4.7288057317333285, 2349097.6917711324, 440.0},
    {1.915989242032395, 2737308.98, 440.0},
    {873.6969306896069, 866491.1000000001, 480.0},
    {771.8103505535996, 868741.67732521, 480.0},
    {93.7682083972443, 1033212.530814103, 480.0},
    {9.860493305395318, 2626323.7997437003, 480.0},
    {4.5064703138499365, 2793740.98, 480.0},
    {819.6993254958637, 1033931.1000000001, 520.0},
    {725.1540106296226, 1038664.5983926178, 520.0},
    {97.37177805198553, 1351195.9041504043, 520.0},
    {19.68372677050295, 2776021.339491879, 520.0},
    {9.449499489890451, 2850172.98, 520.0},
    {743.1172622891617, 1222301.1, 565.0},
    {659.726649150154, 1232645.5959105664, 565.0},
    {109.16915773050948, 1784922.0626866384, 565.0},
    {41.03766816732849, 2883632.1134490063, 565.0},
    {20.174735651526966, 2913658.98, 565.0},
    // Mixtures near the vapour boundary on which a Newton from the bracket's middle cycled across the
    // kink there (up to 5 % off after 16 iterations), and edges: compressed liquid to 1.5 ρ_l,
    // dilute vapour, void fractions 1e-6 and 1 − 1e-7.
    {3.9216612088315514, 2690497.8031251538, 440.0},
    {6.734171454826765, 2747025.181957778, 465.0},
    {13.606972745714984, 2764776.431793661, 500.0},
    {13.27970498017919, 2810239.0365337855, 500.0},
    {14.545253149370296, 2818477.2121142177, 505.0},
    {16.232463002123836, 2789611.805751234, 510.0},
    {19.291362875141886, 2812343.080661291, 520.0},
    {32.199095314923056, 2851810.081057855, 550.0},
    {31.8368487697079, 2871922.058364648, 550.0},
    {34.55528094276224, 2880966.0086882557, 555.0},
    {37.85012080127535, 2873355.972382347, 560.0},
    {40.693569735191204, 2898518.5954915523, 565.0},
    {1199.8313883190149, 29291.100000000097, 280.0},
    {1494.7584914778133, 113011.1000000001, 300.0},
    {1068.4240680514647, 740911.1000000001, 450.0},
    {793.766077287449, 1159511.1, 550.0},
    {2.5602295614475498e-05, 2539796.98, 300.0},
    {1.3197888038795238, 2821956.98, 500.0},
    {999.8584904140431, 29291.100019085614, 280.0},
    {1.4625148810650899, 2543106.0517968424, 400.0},
    {13.197969855736574, 2821945.1894872305, 500.0},
};

TEST(WaterPhaseChange, TheTemperatureConvergesOverTheRangeInEveryPhase) {
    const auto eos = water();
    for (const Known& s : kSweep) {
        EXPECT_NEAR(eos.thermoState(s.rho, s.eint).T, s.T, 1e-10 * s.T) << "rho " << s.rho << " eint " << s.eint;
    }
}

TEST(WaterPhaseChange, EnergyFromPressureInvertsEvalOverTheRange) {
    // eval's Newton temperature against energyFromPressure's bisection: two solvers of one model.
    const auto eos = water();
    for (const Known& s : kSweep) {
        const Real p = eos.eval(s.rho, s.eint).p;
        EXPECT_NEAR(eos.energyFromPressure(s.rho, p, 0.0), s.eint, 1e-9 * s.eint) << "rho " << s.rho << " T " << s.T;
    }
}

TEST(WaterPhaseChange, PressureIsContinuousIntoTheMixtureAndNearlySoIntoTheVapour) {
    // (ρ, eint, p) at 350 K just above and below ρ_l, then just above and below ρ_v: the reference model's
    // p, p_sat = 41689.675 Pa in the mixture. Into the vapour (γ_v − 1)ρC_v T is 0.8 % above p_sat.
    constexpr Real kEdges[][3] = {
        {973.6945668725898, 322311.1000000001, 41692.150079462044},
        {973.6945649252006, 322311.1000006118, 41689.675079257264},
        {0.26024912605003364, 2610336.9777113623, 41689.675079257264},
        {0.2602491255295354, 2610336.98, 42021.4009176995},
    };
    const auto eos = water();
    for (const auto& e : kEdges) EXPECT_NEAR(eos.eval(e[0], e[1]).p, e[2], 1e-9 * e[2]) << "rho " << e[0];
    EXPECT_NEAR(eos.eval(kEdges[0][0], kEdges[0][1]).p, eos.eval(kEdges[1][0], kEdges[1][1]).p, 1e-4 * kEdges[1][2]);
    EXPECT_NEAR(eos.eval(kEdges[3][0], kEdges[3][1]).p, eos.eval(kEdges[2][0], kEdges[2][1]).p, 1e-2 * kEdges[2][2]);
}

TEST(WaterPhaseChange, DeclaresTheReferenceValuesAsDefaults) {
    EXPECT_STREQ(WaterPhaseChange::name, "WaterPhaseChange");
    for (const auto& param : WaterPhaseChange::params) EXPECT_TRUE(param.has_default) << param.name;
    EXPECT_EQ(water().T0, 273.15);
    EXPECT_EQ(water().K0, 3.3e8);
    EXPECT_EQ(water().Tc, 647.096);
}
