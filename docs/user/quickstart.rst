Quick start: the Sod shock tube
===============================

The Sod shock tube is a 1D Riemann problem: gas at rest with a high-pressure state on the left of
x = 0.5 and a low-pressure state on the right. When the membrane between them goes at t = 0, a shock
and a contact move right and a rarefaction moves left. Its exact solution is known, which makes it
the first test of any compressible code (:doc:`../validation/index`).

The input
---------

``examples/sod.yaml``:

.. literalinclude:: ../../examples/sod.yaml
   :language: yaml

Read it section by section (:doc:`input` has every key):

* **simulation**: a 1D run named ``sod``.
* **eos**: one ideal gas, γ = 1.4, shared by both Parts.
* **parts**: two Parts, ``left`` and ``right``, so the two states can be told apart in the output
  (``part_id``).
* **particles**: two lattice regions. The states are given as density and internal energy (``eint``):
  :math:`e_\text{int} = p/((\gamma-1)\rho)` gives 2.5 on the left (ρ = 1, p = 1) and 2.0 on the right
  (ρ = 0.125, p = 0.1). The spacings 0.00125 and 0.01 make every Particle's mass equal
  (ρ × spacing = 1.25e-3): 400 Particles on the left, 50 on the right.
* **solver**: the Gaussian kernel with η = 1.2 and the default dissipation, written out.
* **time_integration**: a variable time step at CFL 0.3, up to t = 0.2.
* **boundaries**: a slip wall at each end, x = 0 and x = 1.
* **output**: ρ, p, ``eint``, v and h every 0.01, to ``out/sod_*.vtkhdf``.
* **checkpoint**: a checkpoint every 500 steps, the two latest kept, in ``chk/``.

Running it
----------

.. code-block:: console

   $ cd examples
   $ mpiexec -n 2 ../build/src/sphiros sod.yaml
   sod: 1D, 450 Particles in 2 Parts on 2 ranks, kernel Gaussian, discretisation number_density, integrator leapfrog
     step        0  t = 0.000000e+00  last dt = 0.000e+00
     step      500  t = 8.621728e-02  last dt = 1.830e-04
     step     1000  t = 1.772222e-01  last dt = 1.853e-04
   sod: reached t = 2.000000e-01 after 1123 steps

It takes a few seconds. ``out/`` holds 21 files, t = 0, 0.01, …, 0.2, and the index
``out/sod.vtkhdf.series``; ``chk/`` holds the checkpoints of steps 500 and 1000.

Looking at it
-------------

Open ``out/sod.vtkhdf.series`` in ParaView 6 (:doc:`output`) and plot ``rho`` against the
x coordinate with *Plot Data* or *Plot Over Line*; or, in Python:

.. code-block:: python

   import h5py, matplotlib.pyplot as plt
   with h5py.File("out/sod_000020.vtkhdf") as f:
       x = f["VTKHDF/Points"][:, 0]
       rho = f["VTKHDF/PointData/rho"][:]
   plt.plot(x, rho, ".")
   plt.show()

The density at t = 0.2 against the exact solution:

.. figure:: ../validation/figures/sod_profiles.*
   :width: 90%

   Sod at t = 0.2 (``examples/sod.yaml``): density, velocity, pressure and internal energy of the
   Particles (dots) and the exact solution (line).

Continuing it
-------------

Restart from the last checkpoint, here on one rank: the result is the same as the uninterrupted
run, bit for bit in 1D (:doc:`checkpoint`).

.. code-block:: console

   $ mpiexec -n 1 ../build/src/sphiros sod.yaml --restart chk/sod_00001000.vtkhdf
   sod: 1D, 450 Particles in 2 Parts on 1 ranks, kernel Gaussian, discretisation number_density, integrator leapfrog
   restart from chk/sod_00001000.vtkhdf: step 1000, t = 1.772222e-01
   sod: reached t = 2.000000e-01 after 1123 steps
