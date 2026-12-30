Examples
========

Every input file in the repository is a working example. All but the shock–bubble cases are run by the
tests, so they stay valid as the code changes.

The examples
------------

``examples/sod.yaml``
   The 1D Sod shock tube, every section used: walked through in :doc:`quickstart`, validated in
   :doc:`../validation/one_d`.

``examples/sedov_2d.yaml``
   The 2D Sedov–Taylor blast wave on a quarter plane: symmetry planes on the axes, the explosion's
   energy in the 2 × 2 corner Particles, 100 × 100 Particles, eleven snapshots to t = 0.25 (about half a
   minute on 16 threads). It is the validation case ``sedov_2d`` at its n = 100 rung, without the
   initial density smoothing the validation starts with (:doc:`../validation/two_d`); the tests run it
   on 4 ranks and check its energy and shock radius.

   .. literalinclude:: ../../examples/sedov_2d.yaml
      :language: yaml

``examples/explosive_water.yaml``
   A detonation-products explosive (``JWL``) against water (``Tait``) in 1D, in g, cm and s: two EOS
   types with their own units, validated as case 05 in :doc:`../validation/one_d`. The rank tests run
   it on 2 and 4 ranks against 1.

``examples/shock_bubble/r22.yaml`` and ``helium.yaml``
   A Mach 1.22 shock in air hits a cylinder of refrigerant R22 or of helium, in 2D: the experiment of
   [Haas1987]_ in the set-up of [Quirk1996]_, on the upper half of the shock tube. The YAML describes the
   problem; the Particles come from a VTKHDF file (:confval:`particles.file`) that the script
   ``shock_bubble.py`` writes at the resolution you choose, together with the Parts' masses in the YAML:

   .. code-block:: bash

      cd examples/shock_bubble
      python3 shock_bubble.py helium.yaml --ny 100    # 100 Particles over the half height, 200 000 in all
      sphiros helium.yaml

   The script needs numpy, h5py and PyYAML.

   .. literalinclude:: ../../examples/shock_bubble/helium.yaml
      :language: yaml

Test inputs
-----------

``tests/io/end_to_end/small_tube.yaml``
   A 30-Particle 1D tube at a fixed time step, every field written: the output end-to-end test reads
   its files back (``read_output.py``).

``tests/io/end_to_end/restart_tube.yaml``
   A 1D tube with checkpoints every few steps: the restart end-to-end test runs it whole, stops it
   with ``max_steps`` and restarts it, and stops it with ``dt_min`` and restarts it, on 1, 2 and 4
   ranks, and compares every output file.

``tests/io/end_to_end/restart_sod_2d.yaml``
   Planar Sod in 2D on a strip of 50 × 5 Particles, slip mirror planes on all four sides, so the
   corner ghosts are exercised. The same restart checks in 2D:

   .. literalinclude:: ../../tests/io/end_to_end/restart_sod_2d.yaml
      :language: yaml

``tests/io/end_to_end/restart_sod_3d.yaml``
   The same in 3D, in a box with mirror planes on its six faces.

Validation inputs
-----------------

The validation cases (:doc:`../validation/index`) are generated per resolution by
``tests/validation/cases_1d.py`` and ``cases_2d.py``. After ``ctest -L validation``, each run
directory under ``build/tests/validation/runs_1d`` and ``runs_2d`` holds its ``input.yaml``, its log
and its output: for instance ``runs_2d/sedov_2d_10000/input.yaml``, the 2D Sedov–Taylor blast at
100 × 100 Particles, which shows a multi-region lattice, a disabled density diffusion and mirror
symmetry planes (the hot corner's ``eint`` = (E/4)/(4 m) = 625):

.. code-block:: yaml

   simulation:       {name: sedov_2d, dimension: 2, units: SI}
   eos:              [ {name: gas, type: IdealGas, gamma: 1.4} ]
   material_models:  [ {name: inviscid, type: Inviscid} ]
   parts:            [ {name: gas, eos: gas, material_model: inviscid} ]
   particles:
     lattice:
       - {part: gas, box: [[0.0, 0.0], [0.02, 0.02]], spacing: 0.01, state: {rho: 1.0, eint: 625.0}}
       - {part: gas, box: [[0.02, 0.0], [1.0, 0.02]], spacing: 0.01, state: {rho: 1.0, eint: 2.5000000000000008e-05}}
       - {part: gas, box: [[0.0, 0.02], [1.0, 1.0]], spacing: 0.01, state: {rho: 1.0, eint: 2.5000000000000008e-05}}
   solver:           {discretisation: number_density, kernel: {type: gaussian, eta: 1.2}, dissipation: {alpha_rho: 0.0}}
   time_integration: {scheme: leapfrog, cfl: 0.3, end_time: 0.25}
   boundaries:
     mirror_planes:  [ {point: [0.0, 0.0], normal: [-1.0, 0.0], type: slip}, {point: [1.0, 0.0], normal: [1.0, 0.0], type: slip},
                       {point: [0.0, 0.0], normal: [0.0, -1.0], type: slip}, {point: [0.0, 1.0], normal: [0.0, 1.0], type: slip} ]
   output:           {prefix: out/run, every: {time: 0.25}, fields: [rho, p, eint, v, mass]}
