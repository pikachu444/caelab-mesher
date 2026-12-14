// Squared hinge loss and assembled gradient for four corner Jacobians and
// regular-reference SICN. These values nominate positions, never certify them.
#include "common.hpp"
#include <limits>

using namespace caelab::reconstruction;

CAELAB_EXPORT double caelab_tet_penalty(const double *xyz, size_t nodes,
                                        const int32_t *t, size_t count,
                                        double sj, double sicn, double *gradient) noexcept {
  constexpr double invalid = std::numeric_limits<double>::infinity();
  if (!xyz || !t || !gradient || !(sj > 0 && sicn > 0) ||
      !std::isfinite(sj) || !std::isfinite(sicn)) return invalid;
  std::fill(gradient, gradient + 3 * nodes, 0.);
  double loss = 0;
  for (size_t j = 0; j < count; ++j, t += 4) {
    Vec3 a[4], grad[4]{};
    double length2[4][4]{}, sum = 0., prod[4] = {1, 1, 1, 1}, area = 0.;
    for (int i = 0; i < 4; ++i) {
      if (t[i] < 0 || static_cast<size_t>(t[i]) >= nodes) return invalid;
      auto p = xyz + 3 * static_cast<size_t>(t[i]);
      a[i] = {p[0], p[1], p[2]};
    }
    for (int i = 0; i < 4; ++i) {
      for (int k = i+1; k < 4; ++k) {
        Vec3 d = a[k] - a[i];
        double e = dot(d,d);
        if (!(e > 0)) return invalid;
        sum += e;
        length2[i][k] = length2[k][i] = e;
        prod[i] *= e;
        prod[k] *= e;
      }
    }
    Vec3 normal[4];
    for (int i = 0; i < 4; ++i) {
      normal[i] = cross(a[(i+1)%4] - a[i], a[(i+2)%4] - a[i]);
      area += dot(normal[i], normal[i]);
    }
    // For the regular reference, ||J||^2=sum/2, ||cof J||^2=area
    // and det J=sqrt(2)*det. 'area' sums squared double areas.
    if (!(area > 0 && std::isfinite(sum * area))) return invalid;
    double det = dot(normal[0], a[3] - a[0]);
    double factor = 6. / std::sqrt(sum * area) / sicn;
    double shape = det * factor;
    if (shape >= 1 && det*det >= sj*sj*std::max({prod[0],prod[1],prod[2],prod[3]}))
      continue;

    double weight = 0;
    for (int i = 0; i < 4; ++i) {
      double f = 1. / std::sqrt(prod[i]) / sj, q = det * f;
      if (q >= 1) continue;
      double w = q - 1;
      loss += .5 * w * w;
      weight += w * f;
      for (int k = 0; k < 4; ++k) {
        if (i == k) continue;
        auto v = (a[k] - a[i]) * (w * q / length2[i][k]);
        grad[i] += v;
        grad[k] = grad[k] - v;
      }
    }
    if (shape < 1) {
      double w = shape - 1;
      loss += .5 * w * w;
      weight += w * factor;
      for (int i = 0; i < 4; ++i) {
        for (int k = i+1; k < 4; ++k) {
          auto v = (a[k] - a[i]) * (w * shape / sum);
          grad[i] += v;
          grad[k] = grad[k] - v;
        }
        int b = (i+1)%4, c = (i+2)%4;
        auto u = cross(a[c] - a[i], normal[i]) * (w * shape / area);
        auto v = cross(normal[i], a[b] - a[i]) * (w * shape / area);
        grad[i] += u + v;
        grad[b] = grad[b] - u;
        grad[c] = grad[c] - v;
      }
    }
    grad[3] += normal[0] * weight;
    grad[0] = grad[0] - normal[1] * weight;
    grad[1] += normal[2] * weight;
    grad[2] = grad[2] - normal[3] * weight;
    for (int i = 0; i < 4; ++i) {
      if (!finite(grad[i])) return invalid;
      auto row = gradient + 3 * static_cast<size_t>(t[i]);
      row[0] += grad[i].x;
      row[1] += grad[i].y;
      row[2] += grad[i].z;
    }
  }
  return loss;
}
