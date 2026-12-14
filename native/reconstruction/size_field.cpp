// Lower envelope of piecewise linear size ramps around segments and points.
// Each field is immutable during meshing, including concurrent queries.
#include "common.hpp"
#include <limits>
#include <memory>

namespace {
using namespace caelab::reconstruction;
constexpr double inf = std::numeric_limits<double>::infinity();
struct Source {
  Vec3 a, b;
  double pitch, slope;
  double center(int axis) const {
    if (axis == 0) return a.x + b.x;
    if (axis == 1) return a.y + b.y;
    return a.z + b.z;
  }
  double size(Vec3 p) const {
    Vec3 edge = b - a;
    double n = dot(edge, edge);
    double t = n > 0 ? std::clamp(dot(p - a, edge) / n, 0., 1.) : 0.;
    double dist = norm((p - a) - edge * t);
    return pitch + slope * std::max(0., dist - pitch);
  }
};
struct Box {
  Vec3 lo{inf, inf, inf}, hi{-inf, -inf, -inf};
  double pitch = inf, slope = inf, intercept = inf;
  size_t first, end, left = 0, right = 0;
  void include(Vec3 p) {
    lo = {std::min(lo.x,p.x), std::min(lo.y,p.y), std::min(lo.z,p.z)};
    hi = {std::max(hi.x,p.x), std::max(hi.y,p.y), std::max(hi.z,p.z)};
  }
  // Each ramp is max(pitch, intercept + distance * slope). Independent
  // minima give a lower bound even when the steepest slope exceeds one.
  double lower(Vec3 p) const {
    Vec3 a = lo - p, b = p - hi;
    Vec3 gap{std::max({0.,a.x,b.x}), std::max({0.,a.y,b.y}), std::max({0.,a.z,b.z})};
    return std::max(pitch, intercept + slope * norm(gap));
  }
};
struct Field {
  std::vector<Source> sources;
  std::vector<Box> nodes;
  size_t build(size_t first, size_t end) {
    Box box;
    box.first = first;
    box.end = end;
    for (size_t i = first; i < end; ++i) {
      const auto &s = sources[i];
      box.include(s.a);
      box.include(s.b);
      box.pitch = std::min(box.pitch, s.pitch);
      box.slope = std::min(box.slope, s.slope);
      box.intercept = std::min(box.intercept, s.pitch * (1 - s.slope));
    }
    size_t index = nodes.size();
    nodes.push_back(box);
    if (end - first > 8) {
      Vec3 d = box.hi - box.lo;
      int axis = d.x >= d.y && d.x >= d.z ? 0 : d.y >= d.z ? 1 : 2;
      size_t mid = first + (end - first) / 2;
      auto it = sources.begin();
      std::nth_element(it + first, it + mid, it + end, [axis](const Source &a, const Source &b) {
        return a.center(axis) < b.center(axis);
      });
      size_t left = build(first, mid), right = build(mid, end);
      nodes[index].left = left;
      nodes[index].right = right;
    }
    return index;
  }
  double query(size_t index, Vec3 p, double best) const {
    const auto &box = nodes[index];
    if (!box.left) {
      for (size_t i = box.first; i < box.end; ++i) {
        if (sources[i].pitch < best) best = std::min(best, sources[i].size(p));
      }
      return best;
    }
    size_t i = box.left, j = box.right;
    double a = nodes[i].lower(p), b = nodes[j].lower(p);
    if (a > b) {
      std::swap(i,j);
      std::swap(a,b);
    }
    if (a < best) best = query(i, p, best);
    if (b < best) best = query(j, p, best);
    return best;
  }
};
} // namespace

CAELAB_EXPORT void *caelab_size_field_create(const double *data, size_t count) noexcept {
  if (!data || !count) return nullptr;
  try {
    auto field = std::make_unique<Field>();
    field->sources.reserve(count);
    for (size_t i = 0; i < count; ++i, data += 8) {
      Source s{{data[0],data[1],data[2]}, {data[3],data[4],data[5]}, data[6], data[7]};
      if (!finite(s.a) || !finite(s.b) || !std::isfinite(s.pitch) || !std::isfinite(s.slope)
          || s.pitch <= 0 || s.slope <= 0) return nullptr;
      field->sources.push_back(s);
    }
    field->build(0, count);
    return field.release();
  } catch (...) {
    return nullptr;
  }
}

CAELAB_EXPORT double caelab_size_field_query(int, int, double x, double y, double z,
                                             double limit, void *context) noexcept {
  auto *field = static_cast<const Field *>(context);
  return field ? field->query(0, {x,y,z}, limit) : limit;
}

CAELAB_EXPORT void caelab_size_field_destroy(void *context) noexcept {
  delete static_cast<Field *>(context);
}
