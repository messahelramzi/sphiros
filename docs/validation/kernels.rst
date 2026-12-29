Smoothing kernels
=================

Every kernel of :doc:`../theory/kernels` runs on the 1D Sod shock tube (``examples/sod.yaml``,
:doc:`one_d`): its ladder of N = 450, 900, 1800 and 3600 Particles (equal masses), its settings and
the initial density smoothing, to t = 0.2. Only :confval:`solver.kernel.type` and η change. η is
1.2, as in the other suites, except for the Wendland kernels, which run at η = 1.8: at η = 1.2
their contact converges at an order of 0.43 (C2), 0.29 (C4) and 0.29 (C6) in ρ, below the gate, and
C2 at its input default, 1.5, at 0.46 (:ref:`kernel-choice`). The case and gates are in
``tests/validation/cases_kernels.py`` and ``test_gates_kernels.py`` (the ``validation_kernel_gates``
test):

* every run reaches its end time;
* the observed order of convergence of ρ and p is at least 0.5;
* no L1 grows more than 5 % above ``tests/validation/baseline_kernels.json``.

The ``gaussian`` row is the 1D suite's run. The table gives the L1 at N = 3600 and the orders fitted
over the ladder.

.. include:: _generated/kernels_sod.rst

.. figure:: figures/kernels_sod.*
   :width: 95%

   Sod at t = 0.2, N = 3600, with each kernel (the Gaussian dashed) against the exact solution, near
   the contact (x ≈ 0.69) and the shock (x ≈ 0.85); elsewhere the kernels overlap. The pressure blip
   at the contact is the largest with ``sinc`` and the smallest with Wendland C2.

Every kernel converges at about first order in v and p, and at 0.71–0.77 in ρ, the cubic spline
apart: its contact converges at 0.51, and its ρ error at N = 3600 is the largest, 1.5 times the
Gaussian's. The Gaussian, the quartic and quintic splines and Wendland C6 (at η = 1.8) are within
3 % of one another in ρ; ``sinc`` (n = 5) has the smallest errors in every field, 14–36 % below
the Gaussian's. Wendland C2 and C4 at η = 1.8 smooth more, and their errors are 10–35 % above the
Gaussian's.
