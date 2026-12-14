// Minimum of the scaled triple products specified by the caller's corner table.
#include "common.hpp"
#include <limits>

CAELAB_EXPORT int caelab_corner_scores(const double* points, size_t cells, size_t width,
                                       const int32_t* corners, size_t count, double* out) noexcept {
  using namespace caelab::reconstruction;
  if (!points || !corners || !out || width < 4 || width > 32 || !count || count > width ||
      cells > std::numeric_limits<size_t>::max() / (width * 3)) return 0;
  for (size_t i = 0; i < count * 4; ++i) {
    if (corners[i] < 0 || static_cast<size_t>(corners[i]) >= width) return 0;
  }
  for (size_t row = 0; row < cells; ++row, points += 3 * width) {
    auto vertex = [points](int32_t i) {
      return Vec3{points[3*i], points[3*i+1], points[3*i+2]};
    };
    double least = std::numeric_limits<double>::infinity();
    for (size_t c = 0; c < count; ++c) {
      const int32_t* ids = corners + 4*c;
      const Vec3 base = vertex(ids[0]);
      Vec3 edges[3];
      for (int j = 0; j < 3; ++j) {
        const Vec3 v = vertex(ids[j+1]) - base;
        const double length = norm(v);
        if (!(length > 0) || !std::isfinite(length)) return 0;
        // Match the NumPy reference's per-component division and reduction order.
        edges[j] = {v.x / length, v.y / length, v.z / length};
      }
      const double score = dot(cross(edges[0], edges[1]), edges[2]);
      if (!std::isfinite(score)) return 0;
      least = std::min(least, score);
    }
    out[row] = least;
  }
  return 1;
}
