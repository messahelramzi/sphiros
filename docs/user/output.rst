Output and visualisation
========================

Files
-----

With an :confval:`output` section, every output time writes one file,
``<prefix>_NNNNNN.vtkhdf``, NNNNNN counting the outputs from 0. After each, rank 0 rewrites
``<prefix>.vtkhdf.series``, the index ParaView reads as a time series:

.. code-block:: text

   {
     "file-series-version" : "1.0",
     "files" : [
       { "name" : "sod_000000.vtkhdf", "time" : 0 },
       { "name" : "sod_000001.vtkhdf", "time" : 0.01 },
       ...

Each file holds the state at one time, every field at that time.

Layout
------

The files are `VTKHDF <https://docs.vtk.org/en/latest/design_documents/VTKFileFormats.html#vtkhdf-file-format>`_
``UnstructuredGrid`` (version 2.0), HDF5 files that VTK and ParaView read natively. Each Particle is
one ``VTK_VERTEX`` cell; each MPI rank writes one piece. The groups and datasets:

=================================  =====================================================================
``/VTKHDF``                        attributes ``Type`` = ``UnstructuredGrid``, ``Version`` = (2, 0), ``Units``
``/VTKHDF/Points``                 (N, 3) positions; components beyond D are 0
``/VTKHDF/PointData/<field>``      the selected fields (:confval:`output.fields`), plus ``global_id``,
                                   ``part_id`` and ``rank``; vectors have 3 components, symmetric
                                   tensors 6
``/VTKHDF/FieldData/TimeValue``    the time
``/VTKHDF/FieldData/Step``         the step number
``NumberOfPoints``, ``Offsets``,   the per-piece VTK cell structure
``Connectivity``, ``Types``, …
=================================  =====================================================================

``global_id`` is a Particle's identity: it never changes, whatever the rank count, so it matches a
Particle across files. Rows are not in ``global_id`` order (each rank writes its own Particles in its
own order); sort by it to compare files. ``part_id`` is the index of the Particle's Part in
:confval:`parts`. ``rank`` is the MPI rank that owned the Particle at that step, the same for every
row of a piece; it shows the domain decomposition and changes as Particles move between ranks.

ParaView
--------

ParaView **6.1** or later opens ``<prefix>.vtkhdf.series`` as one time series (older versions, such
as 5.11, have no reader for ``.vtkhdf``).

* Points are drawn as *Points* or *Point Gaussian*; colour by ``rho``, ``p``…
* In 1D, *Plot Data* (or *Plot Over Line*) plots a field against x.
* *Threshold* on ``part_id`` separates the Parts.
* Colour by ``rank`` to see the domain decomposition.

Python
------

h5py reads the files directly; concatenate nothing, every dataset already holds every piece:

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("out/sod_000020.vtkhdf") as f:
       g = f["VTKHDF"]
       t = g["FieldData/TimeValue"][0]
       x = g["Points"][:, 0]
       order = np.argsort(g["PointData/global_id"][:])
       rho = g["PointData/rho"][:][order]

``tests/validation/harness.py`` (:doc:`../developer/testing`) has a reader that returns a run's
fields as arrays.
