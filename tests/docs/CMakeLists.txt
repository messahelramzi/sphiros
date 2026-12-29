# The input reference documents every key the parser accepts, and only those (build ticket 16):
# a standard-library Python check over src/ and docs/user/input.rst, so it runs without the doc tools.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME docs_input_reference
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_input_reference.py ${PROJECT_SOURCE_DIR})
else()
  message(STATUS "SPHIROS: docs_input_reference skipped (no Python 3)")
endif()
