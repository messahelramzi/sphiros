Extending SPHIROS
=================

Adding an equation of state
---------------------------

An EOS is a small trivially copyable struct. ``src/eos/stiffened_gas.hpp`` is a complete example:

.. literalinclude:: ../../src/eos/stiffened_gas.hpp
   :language: cpp
   :lines: 10-

To add one, say ``Murnaghan`` (``src/eos/tait.hpp`` is a short complete example):

1. **Write the type** in ``src/eos/murnaghan.hpp``: derive from ``EOSBase<Murnaghan>``; declare
   ``static constexpr const char* name`` (the name users write in ``eos[].type``) and its scalar
   parameters, ``params``, each ``required("...")`` or ``optional("...", default)``; a constructor
   from ``std::array<Real, params.size()>`` taking them in that order; and two ``KOKKOS_FUNCTION``
   members, ``evalImpl(rho, eint)`` returning ``{p, c}`` and ``energyFromPressureImpl(rho, p, eint)``,
   which returns the current ``eint`` unchanged where p does not depend on it (a barotropic EOS).
   Optionally, ``thermoStateImpl(rho, eint)`` returning ``{T, alpha}`` gives the output fields
   ``temperature`` and ``void_fraction`` (``src/eos/water_phase_change.hpp``); without it both are 0.
   End with ``static_assert(EOSType<Murnaghan>);``.
2. **Register it**: add it to ``EOSTypes`` in ``src/eos/eos_types.hpp``. Its index there is its tag.
3. **Test it** in ``tests/eos/``: values against an independent source (worked by hand, or the
   complex-step model of ``tests/validation/eos_models.py``), the sound speed against the
   thermodynamic identity (``expectThermodynamicallyConsistent``), the round trip
   ``energyFromPressure`` ∘ ``eval``, and dispatch through the table with mixed types.
4. **Document it**: add the type and its parameters to :doc:`../user/input` (the test
   ``docs_input_reference`` fails until you do).

The parser needs no change: it reads ``name`` and ``params`` from the type list.

Device-code rules apply (:doc:`../standards/device-code`): no branches where arithmetic will do, no exceptions or
I/O in device functions, every member trivially copyable.

Adding a material model or a kernel
-----------------------------------

The same pattern: a type with ``name`` and ``params``, a CRTP base (``MaterialModelBase``,
``KernelBase``), a concept (``MaterialModelType``, ``KernelType``) and a type list
(``material_model_types.hpp``, ``kernel_types.hpp``). A kernel provides ``W``, ``gradWFactor`` and
``dWdh`` for each D, all exactly zero for r ≥ κh; a support factor ``kappa``; the η an input that
leaves :confval:`solver.kernel.eta` out takes, ``default_eta``; and the normalisation ``sigma<D>()``
(static, or a member when it depends on the kernel's parameters, as for ``Sinc``). A
kernel given by a radial shape derives from ``RadialKernel`` (``radial_kernel.hpp``) and supplies
only f(q), f′(q)/q and σ\ :sub:`D`. The templated kernel test in ``tests/kernels/`` then checks its
normalisation, support and derivatives. Its parameters are read from ``solver.kernel`` and reach it
through ``makeKernel``. Kernels are one per Simulation, so the start-up dispatch instantiates the
solver for the new one: add it to ``SPHIROS_ALL_KERNELS`` in ``CMakeLists.txt`` too (``startup.hpp``
checks the two lists agree at compile time).

Adding an input key
-------------------

``src/input/parse.cpp`` accepts only the keys each ``checkKeys`` call lists. Add the key there and
to the parsed structure (``simulation_input.hpp``), test the parse and its refusals in
``tests/input/``, and add a ``.. confval::`` entry to :doc:`../user/input`.

Adding an output field
----------------------

Add the field to ``Particles<D>`` and a descriptor in ``particles/field_descriptors.hpp`` with its
output flag; output, checkpoints and the halo follow the descriptor. Mention it in
:confval:`output.fields`.
