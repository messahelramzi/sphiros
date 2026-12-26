Departures from the Fortran code
================================

SPHiros reimplements the compressible path of the Fortran SPH code ``comp_sph_fortran``. The
Fortran is a reference for algorithms and a secondary "no worse than" check (:doc:`../validation/index`),
not a target for bit parity: the source state behind its shipped results is unknown, some cases carry
their own modified sources, and twelve defects are known. All twelve are fixed and none is
reproduced. What differs, and why:

The renormalised Gaussian (defect #4)
   The Fortran truncates the Gaussian at 3h but normalises it as if it were not, so it integrates to
   slightly less than one. SPHiros renormalises it over its support (:doc:`kernels`). This is the only
   defect fix that changes the Sod results.

Input velocities (defect #7)
   The Fortran zeroes the velocities after reading them; SPHiros keeps them.

∂W/∂h for the cubic spline (defect #3)
   The Fortran has ∂W/∂h for the Gaussian only, so Ω could not be computed with the cubic spline.
   SPHiros provides it for every kernel.

The ``pa_sph = 3`` momentum form (defect #1)
   It divides by a velocity and its intent is unknown: dropped. The other forms are the ``mass``,
   ``volume`` and ``number_density`` discretisations (``pa_sph`` 1, 2, 4); every example uses the
   last.

The compression work (defect #12)
   The energy equation's :math:`p/\rho^2\,\mathrm{d}\rho/\mathrm{d}t` uses the continuity rate
   *before* the artificial density diffusion is added, as the Fortran's compressible path does.

Other defects
   #2, #5 and #11 are in paths not ported (the weakly compressible solver among them), #6 in the
   XSPH option (out of scope), and #8–#10 disappear with the new design (closed type lists, VTKHDF
   output, the two-pass pipeline).

The viscosity's direction
   The one deliberate change of the numerics: the default ``viscosity: radial`` conserves energy in
   2D and 3D, where the Fortran's full-:math:`\mathbf{v}_{ij}` form does not
   (:ref:`theory-viscosity`). ``viscosity: fortran`` restores it; in 1D the two are identical.

The time step
   The Fortran runs at a fixed time step. SPHiros adds the CFL bound of :doc:`time_integration`
   (``cfl``), generalising the leapfrog to a variable step; at a fixed step the two schemes are the
   same.

Output
   VTKHDF through PDI only: no LS-DYNA d3plot and no XDMF. Observers see the state at
   :math:`t^n`; the Fortran writes the half-step state at :math:`t^n - \Delta t/2`.

Not ported
   The weakly compressible path, 2D axisymmetric runs, XSPH, phase change, and the JWL, Tait and
   Grüneisen equations of state (Fortran cases 04–07); some of these are planned.
