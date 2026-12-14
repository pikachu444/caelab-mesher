// Full cyclic facet keys for discrete Tet4/Hex8/Wedge6 and their CAD skin.
// Group by the smallest corner first to avoid a permutation of unrelated rows.
#include "common.hpp"
#include <limits>

namespace {
struct Block {
  const int32_t* cells;
  const int32_t* sides;
  size_t count, columns, sideCount;
  int32_t family;
};

template<size_t N> struct Face {
  std::array<int32_t, N> key;
  int32_t owner;
};

template<size_t N>
int match(const Block* blocks, size_t n, uint64_t* transitions) {
  constexpr size_t buckets = 1 << 15;
  size_t count = 0;
  for (size_t i = 0; i < n; ++i) {
    const Block& b = blocks[i];
    if (!b.cells || !b.sides || b.columns < N || b.columns > 8 ||
        !b.sideCount || b.sideCount > 6 || b.count > SIZE_MAX / b.columns ||
        b.count > (SIZE_MAX - count) / b.sideCount ||
        (b.family != 1 && b.family != 4 && b.family != 5 && b.family != 6)) return -1;
    for (size_t k = 0; k < N*b.sideCount; ++k)
      if (b.sides[k] < 0 || size_t(b.sides[k]) >= b.columns) return -1;
    count += b.count*b.sideCount;
  }
  if (count % 2) return 1;
  // One row per facet occurrence, including the skin. Retain exact node
  // numbers even if many different keys fall into the same bucket.
  std::vector<size_t> offsets(buckets+1), ends;
  std::vector<Face<N>> faces(count);
  for (int pass = 0; pass < 2; ++pass) {
    for (size_t i = 0; i < n; ++i) {
      const Block& b = blocks[i];
      for (size_t side = 0; side < b.sideCount; ++side) {
        const int32_t* s = b.sides + N*side;
        const int32_t* row = b.cells;
        for (size_t j = 0; j < b.count; ++j, row += b.columns) {
          size_t start = 0;
          for (size_t k = 1; k < N; ++k)
            if (row[s[k]] < row[s[start]]) start = k;
          const auto bucket = uint32_t(row[s[start]]) % buckets;
          if (!pass) {
            ++offsets[bucket+1];
            continue;
          }
          // Reject a changed bucket count before accessing a row. The
          // host may retain writable references while the GIL is released.
          if (offsets[bucket] >= ends[bucket+1]) return 7;
          auto& face = faces[offsets[bucket]++];
          const bool forward = row[s[(start+1)%N]] < row[s[(start+N-1)%N]];
          face.owner = forward ? b.family : -b.family;
          for (size_t k = 0; k < N; ++k)
            face.key[k] = row[s[(start+(forward ? k : N-k))%N]];
        }
      }
    }
    if (!pass) {
      for (size_t k = 1; k <= buckets; ++k) offsets[k] += offsets[k-1];
      ends = offsets;
    }
  }

  size_t begin = 0;
  for (size_t k = 0; k < buckets; ++k) {
    const size_t end = offsets[k];
    if ((end-begin) % 2) return 2;
    std::sort(faces.begin()+begin, faces.begin()+end, [](const Face<N>& a, const Face<N>& b) {
      return a.key < b.key;
    });
    for (size_t i = begin; i < end; i += 2) {
      const auto& a = faces[i];
      const auto& b = faces[i+1];
      if (a.key != b.key) return 2;
      if (i+2 < end && a.key == faces[i+2].key) return 3;
      const bool skinA = std::abs(a.owner) == 1, skinB = std::abs(b.owner) == 1;
      if (skinA && skinB) return 4;
      const int product = a.owner*b.owner;
      if (!skinA && !skinB && product > 0) return 5;
      if ((skinA || skinB) && product < 0) return 6;
      if (product == (N == 3 ? -24 : -30)) ++*transitions;
    }
    begin = end;
  }
  return 0;
}
} // namespace

CAELAB_EXPORT int caelab_facet_pairs(const Block* blocks, size_t n, size_t width,
                                     uint64_t* transitions) noexcept {
  if (!blocks || !n || n > 4 || !transitions || (width != 3 && width != 4)) return -1;
  *transitions = 0;
  try {
    return width == 3 ? match<3>(blocks, n, transitions) : match<4>(blocks, n, transitions);
  } catch (...) {
    return -1;
  }
}
