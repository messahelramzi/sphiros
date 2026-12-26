Validation
==========

SPHiros is validated against **exact solutions**, not against another code: the exact Riemann
solution for shock tubes and the exact Sedov–Taylor solution for blast waves. The Fortran code it
replaces is a secondary check only: SPHiros must be no worse than it.

Every case runs on a resolution ladder, and four gates hold in CI:

* the L1 error of ρ, v, p and u is measured at the final time on every rung;
* the observed **order of convergence** of ρ and p is at least 0.5 (a shock-capturing scheme is
  first order at best at discontinuities, and SPH contacts converge slowly);
* on the Fortran cases, the pressure L1 is at most the Fortran's + 10 % on every rung;
* no L1 grows more than 5 % above the stored values, ``tests/validation/baseline_1d.json`` and
  ``baseline_2d.json``: a regression gate.

The tables and convergence plots in this chapter are generated from those stored values when the
documentation is built, so they are the numbers CI enforces. The profile figures come from the runs
(``docs/validation/make_figures.py``).

.. toctree::
   :maxdepth: 2

   one_d
   two_d
   exact
   reproducibility

Running the suite
-----------------

.. code-block:: bash

   cmake -S . -B build -DSPHIROS_TEST_PYTHON=$(which python3)   # a Python with numpy, h5py, pytest
   cmake --build build
   ctest --test-dir build -L validation --output-on-failure

The 1D ladder takes a few minutes, the 2D ladder about four minutes on 16 OpenMP threads. Each run
is cached in ``build/tests/validation/runs_1d`` and ``runs_2d`` (its input, log and output) and
repeated only if its input or the binary changes. Each suite also writes a report of every L1, the
ungated variants included (``validation_1d_report.md``, ``validation_2d_report.md``).

After a deliberate change of the numerics, rewrite the stored values and the figures, and commit
them with the change:

.. code-block:: bash

   SPHIROS_UPDATE_BASELINE=1 ctest --test-dir build -L validation
   SPHIROS_EXE=build/src/sphiros python3 docs/validation/make_figures.py build/tests/validation

The L1 error
------------

In 1D the error of a field f is weighted by each Particle's share of the domain [a, b],

.. math::

   L_1(f) = \frac{1}{b - a}\sum_i w_i\,\big|f_i - f_\text{exact}(x_i)\big|,

:math:`w_i` being the width of the cell between the midpoints to its neighbours (the same formula is
applied to the Fortran's archived profiles). In 2D it is weighted by the SPH volume,
:math:`L_1(f) = \sum_i V_i |f_i - f_\text{exact}(\mathbf{x}_i)| / \sum_i V_i` with
:math:`V_i = m_i/\rho_i`. The order is the slope of a least-squares line through
:math:`(\log N, -\log L_1)`.
