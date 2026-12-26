Writing documentation
=====================

This documentation is Sphinx (reStructuredText, plus Markdown through MyST for the ADRs, the coding
standard and the glossary), with the C++ reference from Doxygen through Breathe. Build it with
``cmake --build build --target doc`` (:doc:`../user/install`); warnings are errors in both tools.

``docs/``
   ``conf.py``, the pages (``user/``, ``theory/``, ``validation/``, ``developer/``, ``api/``) and
   ``Doxyfile.in``. The ADRs (``docs/adr/``) and ``docs/standards/device-code.md`` are pages as they
   stand; ``GLOSSARY.md`` and ``CONTRIBUTING.md`` are included from the repository root.

``docs/_ext/``
   Two extensions run when the build starts: ``sphiros_validation`` writes the validation tables and
   convergence plots from the baselines, and ``sphiros_api`` writes one API page per module of
   ``src/`` (a new module must be given a summary there).

Code comments
   Doxygen reads ``///`` comments in ``src/``: a brief first sentence, then details. Undocumented
   members are not warnings, but malformed comments are errors. Symbols Doxygen cannot place (such
   as specialisations of ArborX traits) are fenced with ``/// \cond`` … ``/// \endcond``.

The input reference
   Each key is a ``.. confval::`` entry with its path, ``:type:`` and ``:default:``; refer to one
   with ``:confval:`solver.kernel.eta```. ``ctest -R docs_input_reference`` checks the page
   against the parser.

Maths
   ``:math:`` and ``.. math::`` are rendered to SVG by LaTeX at build time, so pages need no network.

Figures
   Generated figures are vector (SVG for HTML, PDF for LaTeX), included as ``name.*`` so each
   builder takes its format.
