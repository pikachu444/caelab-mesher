// Version of the kernel library, queried by caelab_mesher through ctypes.
#include "common.hpp"

CAELAB_EXPORT const char* caelab_mesher_kernels_version() noexcept { return CAELAB_MESHER_VERSION; }
