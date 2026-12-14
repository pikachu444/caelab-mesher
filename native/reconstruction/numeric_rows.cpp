// Bounded ASCII numeric records for solver and mesh file writers.
#include "common.hpp"
#include <charconv>
#include <system_error>
#include <type_traits>

namespace {
template <typename Value>
size_t rows(const int64_t* ids, const Value* values, size_t n, size_t width,
            char* buffer, size_t capacity, bool spaces) noexcept {
  if (!ids || !values || !buffer || width < 1 || width > 32 ||
      n > capacity / (22 * (width + 1))) return 0;
  char* dest = buffer;
  for (size_t i = 0; i < n; ++i) {
    auto id = std::to_chars(dest, dest + 20, ids[i]);
    if (id.ec != std::errc{}) return 0;
    dest = id.ptr;
    for (size_t j = 0; j < width; ++j) {
      *dest++ = ',';
      if (spaces) *dest++ = ' ';
      const auto value = values[i * width + j];
      if constexpr (std::is_integral_v<Value>) {
        auto field = std::to_chars(dest, dest + 20, value);
        if (field.ec != std::errc{}) return 0;
        dest = field.ptr;
      } else {
        if (!std::isfinite(value)) return 0;
        bool fits = false;
        for (int digits = 17; digits > 0; --digits) {
          auto field = std::to_chars(dest, dest + 20, value, std::chars_format::general, digits);
          if (field.ec == std::errc{}) {
            dest = field.ptr;
            fits = true;
            break;
          }
        }
        if (!fits) return 0;
      }
    }
    *dest++ = '\n';
  }
  return dest - buffer;
}
}

CAELAB_EXPORT size_t caelab_int_rows(const int64_t* ids, const int64_t* values, size_t n,
                                     size_t width, char* buffer, size_t capacity, int spaces) noexcept {
  return rows(ids, values, n, width, buffer, capacity, spaces != 0);
}

CAELAB_EXPORT size_t caelab_real_rows(const int64_t* ids, const double* values, size_t n,
                                      size_t width, char* buffer, size_t capacity, int spaces) noexcept {
  return rows(ids, values, n, width, buffer, capacity, spaces != 0);
}
