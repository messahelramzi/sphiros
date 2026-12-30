"""The kernel validation cases: every smoothing kernel on the 1D Sod shock tube (cases_1d.py's "sod",
examples/sod.yaml), on its ladder and with its settings. Only solver.kernel changes: the kernel's type,
and η (ETA), which is 1.2 as in the other suites except for the Wendland kernels: with η = 1.2 their
contact converges at an order below 0.5 in ρ (0.43, 0.29 and 0.29 for C2, C4 and C6), at η = 1.8 at
0.76. C2's input default, 1.5, still gives 0.46. The gaussian rows are the 1D suite's runs.
"""

from dataclasses import dataclass

import cases_1d

# Every kernel of src/kernels/kernel_types.hpp, by its input name, in the type list's order, with the η
# it is validated at.
ETA = {
    "gaussian": 1.2,
    "cubic_spline": 1.2,
    "quartic_spline": 1.2,
    "quintic_spline": 1.2,
    "wendland_c2": 1.8,
    "wendland_c4": 1.8,
    "wendland_c6": 1.8,
    "sinc": 1.2,
}
KERNELS = tuple(ETA)

DEFAULT_KERNEL_LINE = "{type: gaussian, eta: 1.2}"


@dataclass(frozen=True)
class WithKernel:
    """A case of another suite run with another kernel and η: its input with solver.kernel substituted."""

    case: object
    kernel: str
    eta: float = 1.2

    @property
    def name(self):
        return f"{self.case.name}_{self.kernel}" + ("" if self.eta == 1.2 else f"_eta{self.eta!r}")

    @property
    def key(self):
        """The baseline key and report heading: "<case> <kernel>"."""
        return f"{self.case.name} {self.kernel}"

    def yaml(self, refinement, prefix, **options):
        text = self.case.yaml(refinement, prefix, **options)
        if text.count(DEFAULT_KERNEL_LINE) != 1:
            raise ValueError(f"{self.case.name}: expected one '{DEFAULT_KERNEL_LINE}' in its input")
        return text.replace(DEFAULT_KERNEL_LINE, f"{{type: {self.kernel}, eta: {self.eta!r}}}")

    def __getattr__(self, attribute):  # the case's ladder, exact solution, window, ...
        if attribute == "case":  # not yet set (copy, pickle): no recursion
            raise AttributeError(attribute)
        return getattr(self.case, attribute)


# The case, its L1 function's name in harness.py and the gated fields.
BASES = {"sod": (cases_1d.CASES["sod"], "errors", ("rho", "v", "p", "eint"))}

CASES = {
    (base, kernel): WithKernel(case, kernel, ETA[kernel]) for base, (case, _, _) in BASES.items() for kernel in KERNELS
}
