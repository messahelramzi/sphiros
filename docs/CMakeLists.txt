# The documentation (build ticket 16): Doxygen of src/ (XML for the API pages, and the complete
# standalone C++ reference in HTML), then Sphinx with Breathe and MyST, warnings as errors. Targets:
#   doc       HTML in <build>/docs/html (index.html), the Doxygen reference in its doxygen/, and the
#             coverage report SPHIROS_COVERAGE_REPORT in its coverage/ when there is one (target
#             coverage, cmake/SPHirosCoverage.cmake; CI passes the Debug build's); docs is the same
#   doc_pdf   the PDF manual in <build>/docs/latex/sphiros.pdf (needs LaTeX and latexmk)
# Needs Doxygen and sphinx-build from a Python with sphinx_rtd_theme, breathe, myst_parser, matplotlib,
# numpy and h5py; maths is rendered by latex and dvisvgm (sphinx.ext.imgmath). Graphviz's dot, when
# found, draws the Doxygen reference's graphs.
find_package(Doxygen)
find_package(Python3 COMPONENTS Interpreter)
find_program(SPHIROS_SPHINX_BUILD sphinx-build)
if(NOT DOXYGEN_FOUND OR NOT SPHIROS_SPHINX_BUILD OR NOT Python3_Interpreter_FOUND)
  message(STATUS "SPHIROS: documentation targets skipped (needs Doxygen, Python 3 and sphinx-build)")
  return()
endif()

set(SPHIROS_DOXYGEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/doxygen)
if(DOXYGEN_DOT_FOUND)
  set(SPHIROS_DOXYGEN_HAVE_DOT YES)
else()
  set(SPHIROS_DOXYGEN_HAVE_DOT NO)
  message(STATUS "SPHIROS: Graphviz not found, the Doxygen reference has no graphs")
endif()
configure_file(Doxyfile.in ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile @ONLY)
set(sphinx ${CMAKE_COMMAND} -E env SPHIROS_DOXYGEN_XML=${SPHIROS_DOXYGEN_DIR}/xml SPHIROS_VERSION=${PROJECT_VERSION}
           ${SPHIROS_SPHINX_BUILD} -W --keep-going -q)

add_custom_target(doc_doxygen
  COMMAND ${CMAKE_COMMAND} -E make_directory ${SPHIROS_DOXYGEN_DIR}
  COMMAND ${DOXYGEN_EXECUTABLE} ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile
  # Every file, class and member, internals included, must be documented.
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_doc_coverage.py ${SPHIROS_DOXYGEN_DIR}/xml
  COMMENT "Doxygen of src/: XML for the API pages, the HTML reference"
  VERBATIM)
add_custom_target(doc
  COMMAND ${sphinx} -b html ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}/html
  COMMAND ${CMAKE_COMMAND} -E rm -rf ${CMAKE_CURRENT_BINARY_DIR}/html/doxygen
  COMMAND ${CMAKE_COMMAND} -E copy_directory ${SPHIROS_DOXYGEN_DIR}/html ${CMAKE_CURRENT_BINARY_DIR}/html/doxygen
  COMMAND ${CMAKE_COMMAND} -DSRC=${SPHIROS_COVERAGE_REPORT} -DDST=${CMAKE_CURRENT_BINARY_DIR}/html/coverage
          -P ${CMAKE_CURRENT_SOURCE_DIR}/copy_coverage.cmake
  COMMENT "Sphinx HTML in ${CMAKE_CURRENT_BINARY_DIR}/html, the Doxygen reference in its doxygen/"
  VERBATIM)
add_dependencies(doc doc_doxygen)
add_custom_target(docs DEPENDS doc)  # the ticket's name for it; CI uses doc

find_program(SPHIROS_LATEXMK latexmk)
if(SPHIROS_LATEXMK)
  add_custom_target(doc_pdf
    COMMAND ${sphinx} -b latex ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}/latex
    COMMAND ${SPHIROS_LATEXMK} -pdfxe -interaction=nonstopmode -halt-on-error -quiet -cd
            ${CMAKE_CURRENT_BINARY_DIR}/latex/sphiros.tex
    COMMENT "PDF manual in ${CMAKE_CURRENT_BINARY_DIR}/latex/sphiros.pdf"
    VERBATIM)
  add_dependencies(doc_pdf doc_doxygen)
endif()
