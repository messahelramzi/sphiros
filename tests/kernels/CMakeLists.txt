function(add_kernel_test target_name source_file)
  add_executable(${target_name} ${source_file})
  target_link_libraries(${target_name} PRIVATE sphiros_kokkos_gtest_main SPHiros::kernels)
  gtest_discover_tests(${target_name})
endfunction()

add_kernel_test(kernel_properties kernel_properties.cpp)
add_kernel_test(kernel_reference_values kernel_reference_values.cpp)
add_kernel_test(kernel_concept kernel_concept.cpp)
