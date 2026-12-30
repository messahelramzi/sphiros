Writing documentation
=====================

This documentation is Sphinx (reStructuredText, plus Markdown through MyST for the coding
standard and the glossary), with the C++ reference from Doxygen, through Breathe and as Doxygen's own HTML. Build it with
``cmake --build build --target doc`` (:doc:`../user/install`); warnings are errors in both tools.

``docs/``
   ``conf.py``, the pages (``user/``, ``theory/``, ``validation/``, ``developer/``, ``api/``) and
   ``Doxyfile.in``, ``doxygen_mainpage.md`` (the Doxygen reference's front page) and
   ``check_doc_coverage.py``. ``docs/standards/device-code.md`` is a page as it
   stands; ``GLOSSARY.md`` and ``CONTRIBUTING.md`` are included from the repository root.

``docs/_ext/``
   Two extensions run when the build starts: ``sphiros_validation`` writes the validation tables and
   convergence plots from the baselines, and ``sphiros_api`` writes one API page per module of
   ``src/`` (a new module must be given a summary there).

Code comments
   Doxygen reads ``///`` comments in ``src/``: a brief first sentence, then details. Every file opens
   with a ``/// \file`` block, and every class, member, function, alias and constant has a comment:
   ``docs/check_doc_coverage.py`` fails the build on any that has none, internals (``detail``
   namespaces, private members) included. Malformed comments are errors too. Symbols Doxygen cannot
   place (such as specialisations of ArborX traits) are fenced with ``/// \cond`` …
   ``/// \endcond``. Both C++ references read these comments (:doc:`cpp_reference`).

The input reference
   Each key is a ``.. confval::`` entry with its path, ``:type:`` and ``:default:``; refer to one
   with ``:confval:`solver.kernel.eta```. ``ctest -R docs_input_reference`` checks the page
   against the parser.

Maths
   ``:math:`` and ``.. math::`` are rendered to SVG by LaTeX at build time, so pages need no network.

Figures
   Generated figures are vector (SVG for HTML, PDF for LaTeX), included as ``name.*`` so each
   builder takes its format. An animation is an MP4 in ``_static/``, in a ``<video>`` under
   ``.. only:: html``, with a still figure on the same page for the PDF.
   The scripts are ``docs/theory/scripts/`` for the theory manual (one per figure; ``common.py`` holds
   the style, the output paths and what they need) and ``docs/validation/make_figures.py`` for the
   validation chapter. Their outputs are committed: rerun the script after changing it.
