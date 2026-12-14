# The five independent acceleration kernels used by caelab_mesher.
# Sources are listed explicitly; nothing else in this folder is compiled.
add_library(caelab_mesher_kernels SHARED
  corner_scores.cpp
  facet_pairs.cpp
  numeric_rows.cpp
  size_field.cpp
  tet_penalty.cpp
  version.cpp)
target_include_directories(caelab_mesher_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CAELAB_MESHER_INCLUDE})
target_compile_features(caelab_mesher_kernels PRIVATE cxx_std_20)
target_compile_definitions(caelab_mesher_kernels PRIVATE CAELAB_MESHER_VERSION="${CAELAB_MESHER_VERSION}")
set_target_properties(caelab_mesher_kernels PROPERTIES CXX_VISIBILITY_PRESET hidden)
if(MSVC)
  target_compile_options(caelab_mesher_kernels PRIVATE /W4 /O2 /fp:precise)
else()
  # IEEE results must match the NumPy reference implementations.
  target_compile_options(caelab_mesher_kernels PRIVATE -Wall -Wextra -O3 -fno-fast-math -ffp-contract=off)
endif()
install(TARGETS caelab_mesher_kernels LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
