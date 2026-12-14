// Version reported by every caelab-mesher native library and tool.
// CMake defines CAELAB_MESHER_VERSION from project(VERSION ...).
#pragma once

#ifndef CAELAB_MESHER_VERSION
#define CAELAB_MESHER_VERSION "0.1.0"
#endif

#include <cstring>

namespace caelab::mesher {
inline bool version_requested(int argc, char** argv) {
  return argc == 2 && (std::strcmp(argv[1], "--version") == 0 || std::strcmp(argv[1], "-V") == 0);
}
}  // namespace caelab::mesher
