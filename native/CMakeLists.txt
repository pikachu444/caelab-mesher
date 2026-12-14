# caelab-mesher native components.
#
#   reconstruction/  caelab_mesher_kernels shared library (no third-party deps)
#   medial/          medial_distance shared library        (needs Open CASCADE)
#   assembly/        occt_volume, precise_brep, radial_bounds tools (Open CASCADE)
#
# Build with:  python tools/build_native.py [--occt]
cmake_minimum_required(VERSION 3.20)
project(caelab_mesher_native VERSION 0.1.0 LANGUAGES CXX)
set(CAELAB_MESHER_VERSION ${PROJECT_VERSION})
set(CAELAB_MESHER_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/include)
option(CAELAB_MESHER_WITH_OCCT "Build the Open CASCADE tools and medial library" OFF)

add_subdirectory(reconstruction)

if(CAELAB_MESHER_WITH_OCCT)
  find_package(OpenCASCADE REQUIRED COMPONENTS FoundationClasses ModelingData ModelingAlgorithms)
  add_subdirectory(assembly)
  add_subdirectory(medial)
endif()
