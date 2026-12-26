# The documentation (build ticket 16): Doxygen XML of src/ for the API reference, then Sphinx with
# Breathe and MyST, warnings as errors. Targets:
#   doc       HTML in <build>/docs/html (index.html); docs is the same
#   doc_pdf   the PDF manual in <build>/docs/latex/sphiros.pdf (needs LaTeX and latexmk)
# Needs Doxygen and sphinx-build from a Python with sphinx_rtd_theme, breathe, myst_parser, matplotlib,
# numpy and h5py; maths is rendered by latex and dvisvgm (sphinx.ext.imgmath).
find_package(Doxygen)
find_program(SPHIROS_SPHINX_BUILD sphinx-build)
if(NOT DOXYGEN_FOUND OR NOT SPHIROS_SPHINX_BUILD)
  message(STATUS "SPHiros: documentation targets skipped (needs Doxygen and sphinx-build)")
  return()
endif()

set(SPHIROS_DOXYGEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/doxygen)
configure_file(Doxyfile.in ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile @ONLY)
set(sphinx ${CMAKE_COMMAND} -E env SPHIROS_DOXYGEN_XML=${SPHIROS_DOXYGEN_DIR}/xml SPHIROS_VERSION=${PROJECT_VERSION}
           ${SPHIROS_SPHINX_BUILD} -W --keep-going -q)

add_custom_target(doc_doxygen
  COMMAND ${CMAKE_COMMAND} -E make_directory ${SPHIROS_DOXYGEN_DIR}
  COMMAND ${DOXYGEN_EXECUTABLE} ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile
  COMMENT "Doxygen XML of src/ for the API reference"
  VERBATIM)
add_custom_target(doc
  COMMAND ${sphinx} -b html ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}/html
  COMMENT "Sphinx HTML in ${CMAKE_CURRENT_BINARY_DIR}/html"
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
