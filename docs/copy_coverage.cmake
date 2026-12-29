# cmake -DSRC=<report> -DDST=<html>/coverage -P copy_coverage.cmake: the coverage report into the
# documentation's HTML, when SRC has one (target coverage); otherwise a note, and no coverage/.
file(REMOVE_RECURSE "${DST}")
if(EXISTS "${SRC}/index.html")
  file(COPY "${SRC}/" DESTINATION "${DST}")
  message(STATUS "Coverage report published in ${DST}")
else()
  message(STATUS "No coverage report in ${SRC} (target coverage): the documentation links to none")
endif()
