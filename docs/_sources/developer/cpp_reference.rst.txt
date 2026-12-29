C++ reference
=============

The sources are documented in two complementary references, both generated from the comments in
``src/`` at every documentation build.

**The API pages** (:doc:`../api/index`) are part of this manual: one page per module, with the public
classes, concepts, functions, aliases and constants of each header and their members. They are the
place to start when using a module from another.

**The Doxygen reference** is the complete one, for working inside a module: every entity, the
internals included (``detail`` and anonymous namespaces, private members, file-local helpers), each
file's description, the annotated sources, and graphs drawn by Graphviz (inheritance, collaboration,
includes, directory dependencies, calls and callers).

.. only:: html

   Open it at `doxygen/index.html <../doxygen/index.html>`_, or go straight to:

   * `Classes <../doxygen/annotated.html>`_: every class, struct and concept, with its members;
   * `Class hierarchy <../doxygen/hierarchy.html>`_ and its
     `graphical form <../doxygen/inherits.html>`_: the CRTP bases and what derives from them;
   * `Files <../doxygen/files.html>`_: the source tree by module, each file with its description,
     include graphs and annotated listing;
   * `Namespaces <../doxygen/namespaces.html>`_ and their
     `members <../doxygen/namespacemembers.html>`_: the free functions, aliases and constants;
   * `Class members <../doxygen/functions.html>`_: every member function and field, by name;
   * `Graph legend <../doxygen/graph_legend.html>`_: how to read the graphs.

   Its search box (top right) finds any entity by name.

.. only:: latex

   It is HTML only: in the documentation site, under ``doxygen/`` (``<build>/docs/html/doxygen/``
   after ``cmake --build <build> --target doc``).

Writing the comments
--------------------

Both references read the same comments, so a ``///`` comment on a declaration appears in both. The
conventions are in :doc:`documentation`; in short:

* every file opens with a ``/// \file`` block saying what it holds and why;
* every class, struct, concept, function, alias, constant and member gets a ``///`` comment above it
  or a ``///<`` comment after it, one per declaration (``Real a, b;  ///<`` documents only ``b``);
* comments say what a thing is or guarantees, not how the code does it.

Doxygen runs with warnings as errors, so malformed documentation (an unknown command, a ``\param``
naming no parameter) fails the build.
