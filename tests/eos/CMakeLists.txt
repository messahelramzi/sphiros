function(add_eos_test target_name source_file)
  add_executable(${target_name} ${source_file})
  target_link_libraries(${target_name} PRIVATE sphiros_kokkos_gtest_main SPHiros::eos)
  gtest_discover_tests(${target_name})
endfunction()

add_eos_test(eos_point eos_point.cpp)
add_eos_test(eos_dispatch eos_dispatch.cpp)
add_eos_test(eos_concept eos_concept.cpp)
