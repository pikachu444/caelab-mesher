// Optional OCCT helper for repeated queries on the same original wall.
// Sampled extrema supply starts only. All distances use the exact surface
// or the original curve on that surface, never the tessellated CAD skin.
#include <BRepAdaptor_Curve.hxx>
#include <BRepAdaptor_Surface.hxx>
#include <BRepTopAdaptor_FClass2d.hxx>
#include <BRepTools.hxx>
#include <BRep_Tool.hxx>
#include <BRep_Builder.hxx>
#include <BndLib_AddSurface.hxx>
#include <Bnd_Box.hxx>
#include <BndLib_Add3dCurve.hxx>
#include <NCollection_Array1.hxx>
#include <TopExp_Explorer.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Iterator.hxx>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "caelab_mesher_version.hpp"

namespace {
struct Best {
    const gp_Pnt target;
    gp_Pnt point;
    double distance = std::numeric_limits<double>::infinity();
    int index = -1;

    void offer(const gp_Pnt& candidate, int owner) {
        const double d = target.SquareDistance(candidate);
        if (d < distance) {
            point = candidate;
            distance = d;
            index = owner;
        }
    }
};

std::vector<double> grid(const NCollection_Array1<double>& breaks, int n) {
    std::vector<double> values;
    for (int i = 1; i < breaks.Upper(); ++i) {
        double a = breaks(i), b = breaks(i+1);
        if (!std::isfinite(a) || !std::isfinite(b) || a > b)
            throw std::invalid_argument("Invalid parameter range");
        if (a == b) continue;
        for (int j = 0; j < n; ++j) values.push_back(a + (b-a)*j/n);
    }
    values.push_back(breaks(breaks.Upper()));
    return values;
}

struct Boundary {
    BRepAdaptor_Curve curve;
    Bnd_Box bounds;
    struct Sample { double t; gp_Pnt point; gp_Vec tangent; };
    std::vector<Sample> samples;

    Boundary(const TopoDS_Edge& edge, const TopoDS_Face& face) : curve(edge, face) { sample(); }
    explicit Boundary(const TopoDS_Edge& edge) : curve(edge) { sample(); }

    void sample() {
        BndLib_Add3dCurve::Add(curve, 1e-8, bounds);
        NCollection_Array1<double> breaks(1, curve.NbIntervals(GeomAbs_CN)+1);
        curve.Intervals(breaks, GeomAbs_CN);
        for (double t : grid(breaks, 32)) {
            Sample s;
            s.t = t;
            curve.D1(t, s.point, s.tangent);
            samples.push_back(s);
        }
    }

    void project(Best& best, int owner) {
        // A change of sign brackets a distance minimum. Include the knots
        // themselves in case a nonsmooth minimum lies on a span boundary.
        double previous = 0, lower = 0;
        for (const auto& s : samples) {
            best.offer(s.point, owner);
            const double slope = gp_Vec(best.target, s.point).Dot(s.tangent);
            if (previous < 0 && slope > 0) {
                double upper = s.t;
                double t = lower + (upper-lower)*(-previous)/(slope-previous);
                for (int i = 0; i < 48; ++i) {
                    gp_Pnt point;
                    gp_Vec d1, d2;
                    curve.D2(t, point, d1, d2);
                    best.offer(point, owner);
                    const gp_Vec delta(best.target, point);
                    const double value = delta.Dot(d1);
                    if (value == 0) break;
                    if (value < 0) lower = t;
                    else upper = t;
                    double deriv = d1.SquareMagnitude()+delta.Dot(d2);
                    double next = deriv > 0 ? t-value/deriv : (lower+upper)/2;
                    if (std::abs(next-t)*d1.Magnitude() < 1e-11) break;
                    t = next > lower && next < upper ? next : (lower+upper)/2;
                }
            }
            previous = slope;
            lower = s.t;
        }
    }
};

struct Face {
    TopoDS_Face face;
    BRepAdaptor_Surface surface;
    BRepTopAdaptor_FClass2d classifier;
    Bnd_Box bounds;
    std::vector<Boundary> edges;
    std::vector<gp_Pnt> vertices;
    std::vector<double> u, v, distances;
    std::vector<gp_Pnt> points;

    Face(const TopoDS_Face& input, int density)
        : face(input), surface(input, true), classifier(input, 1e-9) {
        BndLib_AddSurface::Add(surface, 1e-9, bounds);
        for (TopExp_Explorer it(face, TopAbs_EDGE); it.More(); it.Next())
            edges.emplace_back(TopoDS::Edge(it.Current()), face);
        NCollection_Array1<double> us(1, surface.NbUIntervals(GeomAbs_CN)+1);
        NCollection_Array1<double> vs(1, surface.NbVIntervals(GeomAbs_CN)+1);
        surface.UIntervals(us, GeomAbs_CN);
        surface.VIntervals(vs, GeomAbs_CN);
        u = grid(us, density);
        v = grid(vs, density);
        if (u.size() > 1000000/v.size()) throw std::length_error("Wall sample budget");
        for (double a : u) for (double b : v) points.push_back(surface.Value(a, b));
        distances.resize(points.size());
    }

    void useSpatialEdges() {
        // The supporting surface and trim classifier stay unchanged. Each
        // face now competes with its actual 3D curves and explicit vertices.
        edges.clear();
        vertices.clear();
        for (TopExp_Explorer it(face, TopAbs_EDGE); it.More(); it.Next()) {
            auto edge = TopoDS::Edge(it.Current());
            if (BRep_Tool::Degenerated(edge)) throw std::invalid_argument("Degenerate spatial edge");
            edges.emplace_back(edge);
            bounds.Add(edges.back().bounds);
        }
        for (TopExp_Explorer it(face, TopAbs_VERTEX); it.More(); it.Next()) {
            vertices.push_back(BRep_Tool::Pnt(TopoDS::Vertex(it.Current())));
            bounds.Add(vertices.back());
        }
        if (edges.empty() || vertices.empty()) throw std::invalid_argument("Missing spatial boundary");
    }

    void project(Best& best, int owner) {
        if (std::isfinite(best.distance)) {
            Bnd_Box box;
            box.Add(best.target);
            if (bounds.Distance(box) > std::sqrt(best.distance)) return;
        }

        for (const auto& vertex : vertices) best.offer(vertex, owner);
        for (size_t i = 0; i < points.size(); ++i)
            distances[i] = points[i].SquareDistance(best.target);
        // Several local minima can occur on a single face. Search each
        // valley separately, including starts near the UV rectangle sides.
        size_t n = v.size();
        for (size_t i = 0; i < distances.size(); ++i) {
            double d = distances[i];
            if ((i >= n && distances[i-n] < d) || (i+n < distances.size() && distances[i+n] < d)
                || (i%n && distances[i-1] < d) || (i%n+1 < n && distances[i+1] < d)) continue;
            double a = u[i/n], b = v[i%n];
            // Minimise squared distance on the smooth surface. The pcurves
            // are solved separately, including nonrectangular trim edges.
            for (int k = 0; k < 16; ++k) {
                gp_Pnt point;
                gp_Vec du, dv, duu, dvv, duv;
                surface.D2(a,b,point,du,dv,duu,dvv,duv);
                gp_Vec delta(best.target, point);
                double uu = du.SquareMagnitude()+delta.Dot(duu);
                double vv = dv.SquareMagnitude()+delta.Dot(dvv);
                double uv = du.Dot(dv)+delta.Dot(duv);
                double det = uu*vv-uv*uv;
                const bool gaussNewton = uu <= 0 || det <= 0;
                if (gaussNewton) {
                    // An indefinite Hessian at a sampled start does not
                    // exclude a minimum nearby. Use the positive surface
                    // metric as a descent model until Newton is available.
                    uu = du.SquareMagnitude();
                    vv = dv.SquareMagnitude();
                    uv = du.Dot(dv);
                    det = uu*vv-uv*uv;
                    if (uu <= 0 || det <= 0) break;
                }
                double da = (delta.Dot(du)*vv-delta.Dot(dv)*uv)/det;
                double db = (delta.Dot(dv)*uu-delta.Dot(du)*uv)/det;
                if (gaussNewton) {
                    // Near a saddle, the descent vector can be arbitrarily
                    // short. Expand sub-cell steps to the local spacing,
                    // then backtrack to a sufficient decrease.
                    auto spacing = [](const std::vector<double>& axis, size_t k) {
                        if (axis.size() < 2) return 0.;
                        return k ? axis[k]-axis[k-1] : axis[1]-axis[0];
                    };
                    const double su = spacing(u, i/n), sv = spacing(v, i%n);
                    if (su > 0 && sv > 0) {
                        const double step = std::max(std::abs(da)/su, std::abs(db)/sv);
                        if (step > 0 && step < 1) {
                            da /= step;
                            db /= step;
                        }
                    }
                }
                if (std::abs(da)*du.Magnitude()+std::abs(db)*dv.Magnitude() < 1e-10) {
                    if (!gaussNewton && delta.SquareMagnitude() < best.distance) {
                        auto state = classifier.Perform(gp_Pnt2d(a,b));
                        if (state == TopAbs_IN || state == TopAbs_ON) best.offer(point, owner);
                    }
                    break;
                }
                double nextU = a-da, nextV = b-db;
                if (!std::isfinite(nextU) || !std::isfinite(nextV)) break;
                if (gaussNewton || nextU < u.front() || nextU > u.back() || nextV < v.front() || nextV > v.back()) {
                    // A full Newton step may overshoot a nearby interior
                    // minimum across a UV limit. Backtrack on the projected
                    // step. Only a converged, trim-checked point is offered.
                    nextU = std::clamp(nextU, u.front(), u.back());
                    nextV = std::clamp(nextV, v.front(), v.back());
                    bool decrease = false;
                    for (int trial = 0; trial < 8 && (nextU != a || nextV != b); ++trial) {
                        double predicted = 2*((a-nextU)*delta.Dot(du)+(b-nextV)*delta.Dot(dv));
                        if (best.target.SquareDistance(surface.Value(nextU, nextV))
                            < delta.SquareMagnitude()-1e-4*std::max(0., predicted)) {
                            decrease = true;
                            break;
                        }
                        nextU = (a+nextU)/2;
                        nextV = (b+nextV)/2;
                    }
                    if (!decrease) break;
                }
                a = nextU;
                b = nextV;
            }
        }
        Bnd_Box box;
        box.Add(best.target);
        for (auto& edge : edges) {
            if (edge.bounds.Distance(box) <= std::sqrt(best.distance)) edge.project(best, owner);
        }
    }
};
struct Wall : std::vector<std::unique_ptr<Face>> {
    int last = 0;
};
}

extern "C" void* medial_open(const char* path, int count, int density) {
    try {
        TopoDS_Shape shape;
        if (density < 2 || density > 64 || !BRepTools::Read(shape, path, BRep_Builder())) return nullptr;
        auto wall = std::make_unique<Wall>();
        for (TopoDS_Iterator it(shape); it.More(); it.Next())
            wall->push_back(std::make_unique<Face>(TopoDS::Face(it.Value()), density));
        if (count != int(wall->size())) return nullptr;
        return wall.release();
    } catch (...) { return nullptr; }
}

extern "C" int medial_use_spatial_edges(void* handle) {
    if (!handle) return 0;
    try {
        auto& wall = *static_cast<Wall*>(handle);
        for (auto& face : wall) face->useSpatialEdges();
        return 1;
    } catch (...) { return 0; }
}

extern "C" void medial_close(void* wall) { delete static_cast<Wall*>(wall); }

extern "C" int medial_project(void* handle, double x, double y, double z, double* result) {
    try {
        auto& wall = *static_cast<Wall*>(handle);
        Best best{gp_Pnt(x,y,z)};
        wall[wall.last]->project(best, wall.last);
        for (int i = 0; i < int(wall.size()); ++i)
            if (i != wall.last) wall[i]->project(best, i);
        if (best.index >= 0) wall.last = best.index;
        best.point.Coord(result[0], result[1], result[2]);
        return best.index;
    } catch (...) { return -1; }
}

extern "C" const char* medial_distance_version() { return CAELAB_MESHER_VERSION; }
