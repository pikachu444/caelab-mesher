// Optional OCCT helper for the original, independently indexed CAD faces.
// Only provably separated pairs may skip the original OCC distance query.
#include <BinTools.hxx>
#include <BRepAdaptor_Curve.hxx>
#include <BRepAdaptor_Surface.hxx>
#include <BRepBndLib.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRep_Tool.hxx>
#include <Bnd_Box.hxx>
#include <Precision.hxx>
#include <Standard_Version.hxx>
#include "caelab_mesher_version.hpp"
#include <TopExp_Explorer.hxx>
#include <TopoDS.hxx>
#include <gp_Circ.hxx>
#include <gp_Cylinder.hxx>
#include <gp_Cone.hxx>
#include <BRepTools.hxx>
#include <gp_Elips.hxx>
#include <gp_Pln.hxx>
#include <Geom_BSplineCurve.hxx>
#include <Geom_BSplineSurface.hxx>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <string>
#include <vector>

namespace {
// A k-DOP encloses a shape between parallel planes in each direction.
// Opposite normals share one interval. Skip multiples of primitive vectors.
const auto normals = [] {
    std::vector<gp_XYZ> result;
    for (int x = 0; x <= 2; ++x) {
        for (int y = x ? -2 : 0; y <= 2; ++y) {
            for (int z = x || y ? -2 : 1; z <= 2; ++z) {
                if (!(x % 2 || y % 2 || z % 2)) continue;
                gp_XYZ n(x, y, z);
                result.push_back(n / n.Modulus());
            }
        }
    }
    return result;
}();

struct Interval {
    double low = std::numeric_limits<double>::infinity();
    double high = -std::numeric_limits<double>::infinity();
    void include(double p) {
        low = std::min(low, p);
        high = std::max(high, p);
    }
};

struct Envelope {
    std::vector<Interval> ranges = std::vector<Interval>(normals.size());
    Bnd_Box box;

    void add(const gp_Pnt& p) {
        box.Add(p);
        for (size_t i = 0; i < normals.size(); ++i) ranges[i].include(p.XYZ().Dot(normals[i]));
    }

    // Each projection has form center + a*cos(t) + b*sin(t).
    // Include both endpoints and every interior stationary value, including
    // extrema across a periodic seam. For large parameters use a full turn.
    void arc(const gp_Ax2& pos, double rx, double ry, double first, double last) {
        const double pi = std::acos(-1.);
        auto contains = [&](double angle) {
            if (last-first >= 2.*pi || std::max(std::abs(first), std::abs(last)) > 100.) return true;
            const double turn = std::ceil((first-angle-1.e-10)/(2.*pi));
            return angle + turn*(2.*pi) <= last + 1.e-10;
        };
        for (size_t i = 0; i < normals.size(); ++i) {
            const auto& n = normals[i];
            const double a = rx * n.Dot(pos.XDirection().XYZ());
            const double b = ry * n.Dot(pos.YDirection().XYZ());
            const double center = n.Dot(pos.Location().XYZ()), radius = std::hypot(a, b);
            const double angle = std::atan2(b, a);
            if (contains(angle)) ranges[i].include(center+radius);
            if (contains(angle+pi)) ranges[i].include(center-radius);
        }
    }
};

struct Face {
    TopoDS_Face shape;
    bool checked = false;
    bool valid = false;
    bool plane = false;
    bool revolved = false;
    bool bounded = false;
    gp_XYZ origin, axis;
    double minRadius = 0., maxRadius = 0.;
    double pad = 0.;
    std::array<gp_XYZ, 8> corners;
    std::vector<Interval> ranges;

    bool verified() {
        // Check only would-be exclusions. Exact curve-on-surface checking
        // requires same-parameter edges, verified below.
        if (!checked) {
            checked = true;
            try {
                valid = BRepCheck_Analyzer(shape, true, false, true).IsValid();
            } catch (const Standard_Failure&) {
                valid = false;
            }
        }
        return valid;
    }
};

bool finitePoint(const gp_XYZ& p) {
    return std::isfinite(p.X()) && std::isfinite(p.Y()) && std::isfinite(p.Z());
}

// For a bounded plane, cylinder or cone the projection onto any direction
// varies linearly along a ruling. Its extrema occur on the boundary. Use
// entire conics for radial boxes and trimmed extrema for directional bounds.
bool addEdge(const TopoDS_Edge& edge, Envelope& env) {
    if (!BRep_Tool::IsGeometric(edge)) return false;
    BRepAdaptor_Curve c(edge);
    if (c.GetType() == GeomAbs_Line) {
        const auto first = c.FirstParameter(), last = c.LastParameter();
        if (!(first <= last) || Precision::IsInfinite(first) || Precision::IsInfinite(last)) return false;
        const auto a = c.Value(first), b = c.Value(last);
        if (!finitePoint(a.XYZ()) || !finitePoint(b.XYZ())) return false;
        env.add(a);
        env.add(b);
        return true;
    }
    if (c.GetType() == GeomAbs_BSplineCurve) {
        // Nonnegative rational basis functions form a partition of unity.
        const auto spline = c.BSpline();
        if (!spline->IsPeriodic() && !(c.FirstParameter() >= spline->FirstParameter() &&
                                      c.LastParameter() <= spline->LastParameter())) return false;
        for (int k = 1; k <= spline->NbPoles(); ++k) {
            const auto w = spline->Weight(k);
            const auto point = spline->Pole(k);
            if (!finitePoint(point.XYZ()) || !(w > 0.) || !std::isfinite(w)) return false;
            env.add(point);
        }
        return true;
    }
    if (c.GetType() != GeomAbs_Circle && c.GetType() != GeomAbs_Ellipse) return false;
    const bool circle = c.GetType() == GeomAbs_Circle;
    const auto pos = circle ? c.Circle().Position() : c.Ellipse().Position();
    const auto rx = circle ? c.Circle().Radius() : c.Ellipse().MajorRadius();
    const auto ry = circle ? rx : c.Ellipse().MinorRadius();
    const double first = c.FirstParameter(), last = c.LastParameter();
    if (!(first <= last) || Precision::IsInfinite(first) || Precision::IsInfinite(last)) return false;
    const auto a = c.Value(first), b = c.Value(last);
    if (!finitePoint(a.XYZ()) || !finitePoint(b.XYZ())) return false;
    env.add(a);
    env.add(b);
    env.arc(pos, rx, ry, first, last);
    gp_XYZ width;
    for (int k = 1; k <= 3; ++k) {
        width.SetCoord(k, std::hypot(rx * pos.XDirection().Coord(k), ry * pos.YDirection().Coord(k)));
    }
    if (!finitePoint(width) || !finitePoint(pos.Location().XYZ())) return false;
    env.box.Add(gp_Pnt(pos.Location().XYZ() - width));
    env.box.Add(gp_Pnt(pos.Location().XYZ() + width));
    return true;
}

Face describe(const TopoDS_Face& face, double scale) {
    Face result;
    BRepAdaptor_Surface surface(face, false);
    const auto type = surface.GetType();
    Envelope env;
    auto& box = env.box;
    if (type == GeomAbs_BSplineSurface) {
        // Use the entire control net. Boundary curves alone do not bound
        // interior extrema of a general spline surface.
        const auto spline = surface.BSpline();
        double u0, u1, v0, v1, a, b, c, d;
        spline->Bounds(u0, u1, v0, v1);
        BRepTools::UVBounds(face, a, b, c, d);
        if ((!spline->IsUPeriodic() && !(a >= u0 && b <= u1)) ||
            (!spline->IsVPeriodic() && !(c >= v0 && d <= v1))) return {};
        for (int i = 1; i <= spline->NbUPoles(); ++i) {
            for (int j = 1; j <= spline->NbVPoles(); ++j) {
                const auto w = spline->Weight(i, j);
                const auto point = spline->Pole(i, j);
                if (!finitePoint(point.XYZ()) || !(w > 0.) || !std::isfinite(w)) return {};
                env.add(point);
            }
        }
    } else if (type == GeomAbs_Plane) {
        const auto plane = surface.Plane();
        result.origin = plane.Location().XYZ();
        result.axis = plane.Axis().Direction().XYZ();
        if (!finitePoint(result.origin) || !finitePoint(result.axis)) return {};
        scale = std::max(scale, result.origin.Modulus());
        result.plane = true;
    } else if (type != GeomAbs_Cylinder && type != GeomAbs_Cone) return {};
    if (type == GeomAbs_Cylinder) {
        const auto cylinder = surface.Cylinder();
        result.origin = cylinder.Location().XYZ();
        result.axis = cylinder.Axis().Direction().XYZ();
        result.minRadius = result.maxRadius = cylinder.Radius();
        if (!finitePoint(result.origin) || !finitePoint(result.axis) ||
            !(result.maxRadius > 0.) || !std::isfinite(result.maxRadius)) return {};
        scale = std::max({scale, result.maxRadius, result.origin.Modulus()});
        result.revolved = true;
    }
    double slope = 0.;
    if (type == GeomAbs_Cone) {
        const auto cone = surface.Cone();
        result.origin = cone.Location().XYZ();
        result.axis = cone.Axis().Direction().XYZ();
        result.maxRadius = cone.RefRadius();
        slope = std::tan(cone.SemiAngle());
        if (!finitePoint(result.origin) || !finitePoint(result.axis) || !std::isfinite(result.maxRadius)
            || !std::isfinite(slope) || std::abs(slope) > 1e4) return {};
        scale = std::max({scale, result.maxRadius, result.origin.Modulus()});
    }
    TopExp_Explorer wires(face, TopAbs_WIRE);
    if (!wires.More()) return {};
    for (; wires.More(); wires.Next()) {
        if (!BRep_Tool::IsClosed(wires.Current())) return {};
    }
    double vertexTol = 0., edgeTol = 0.;
    TopExp_Explorer vertices(face, TopAbs_VERTEX);
    if (!vertices.More()) return {};
    for (; vertices.More(); vertices.Next()) {
        const auto& vertex = TopoDS::Vertex(vertices.Current());
        auto p = BRep_Tool::Pnt(vertex);
        if (!finitePoint(p.XYZ())) return {};
        vertexTol = std::max(vertexTol, BRep_Tool::Tolerance(vertex));
        env.add(p);
    }
    bool supported = true;
    int curves = 0;
    for (TopExp_Explorer it(face, TopAbs_EDGE); it.More(); it.Next()) {
        const auto& edge = TopoDS::Edge(it.Current());
        edgeTol = std::max(edgeTol, BRep_Tool::Tolerance(edge));
        if (!BRep_Tool::Degenerated(edge)) {
            if (!BRep_Tool::SameParameter(edge) || !BRep_Tool::SameRange(edge)) return {};
            ++curves;
            supported = supported && addEdge(edge, env);
        }
    }
    if (!curves || box.IsOpen() || box.IsVoid()) return {};
    const auto a = box.CornerMin().XYZ(), b = box.CornerMax().XYZ();
    scale = std::max({scale, a.Modulus(), b.Modulus()});
    result.pad = BRep_Tool::Tolerance(face) + vertexTol + edgeTol +
                 10. * Precision::Confusion() + 256. * std::numeric_limits<double>::epsilon() * scale;
    if (!std::isfinite(result.pad) || result.pad <= 0.) return {};
    // A cylinder's radius does not depend on how its surface is trimmed.
    // An unsupported trim prevents its use as a bounded target.
    result.bounded = supported;
    if (supported) result.ranges = std::move(env.ranges);
    if (result.revolved || result.plane || result.bounded) result.shape = face;
    for (int k = 0; k < 8; ++k) {
        result.corners[k] = gp_XYZ(k & 1 ? b.X() : a.X(), k & 2 ? b.Y() : a.Y(), k & 4 ? b.Z() : a.Z());
    }
    if (type == GeomAbs_Cone && supported) {
        // The signed radius is affine in axial height. Include the apex
        // when the interval straddles zero, even on a trimmed cone.
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (const auto& point : result.corners) {
            const double h = (point - result.origin).Dot(result.axis);
            if (!std::isfinite(h)) return {};
            lo = std::min(lo, h);
            hi = std::max(hi, h);
        }
        const double x = result.maxRadius + (lo - result.pad) * slope;
        const double y = result.maxRadius + (hi + result.pad) * slope;
        if (!std::isfinite(x) || !std::isfinite(y)) return {};
        result.minRadius = x * y <= 0. ? 0. : std::min(std::abs(x), std::abs(y));
        result.maxRadius = std::max(std::abs(x), std::abs(y));
        result.revolved = true;
    }
    return result;
}

double projectedGap(const Face& a, const Face& b) {
    if (!a.bounded || !b.bounded) return 0.;
    double gap = 0.;
    for (size_t i = 0; i < normals.size(); ++i) {
        const auto& x = a.ranges[i];
        const auto& y = b.ranges[i];
        const double d = std::max(x.low-y.high, y.low-x.high);
        if (std::isfinite(d)) gap = std::max(gap, d);
    }
    return std::max(0., gap-a.pad-b.pad);
}

// Signed distance to a plane and unsigned distance to an axis are
// 1-Lipschitz. All bounds use the larger, untrimmed reference support.
double supportGap(const Face& a, const Face& b) {
    if ((!a.revolved && !a.plane) || !b.bounded) return 0.;
    const double pad = a.pad + b.pad;
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    if (a.plane) {
        for (const auto& p : b.corners) {
            const double x = (p - a.origin).Dot(a.axis);
            if (!std::isfinite(x)) return 0.;
            lo = std::min(lo, x);
            hi = std::max(hi, x);
        }
        return std::max(0., std::max(lo, -hi) - pad);
    }

    // Project the box onto a unit direction perpendicular to the axis.
    // The minimum projection is a lower bound on the radial distance.
    // The maximum radius occurs at a corner by convexity.
    const auto center = (b.corners.front() + b.corners.back()) * .5;
    const auto normal = (center - a.origin).Crossed(a.axis);
    const double length = normal.Modulus();
    const auto radial = length > pad ? a.axis.Crossed(normal / length) : gp_XYZ(0., 0., 0.);
    double lowRadius = lo, highRadius = 0.;
    for (const auto& p : b.corners) {
        const auto v = p - a.origin;
        const double x = v.Dot(radial), r = v.Crossed(a.axis).Modulus();
        if (!std::isfinite(x) || !std::isfinite(r)) return 0.;
        lowRadius = std::min(lowRadius, x);
        highRadius = std::max(highRadius, r);
        if (b.revolved) {
            const double h = (p - b.origin).Dot(b.axis);
            if (!std::isfinite(h)) return 0.;
            lo = std::min(lo, h);
            hi = std::max(hi, h);
        }
    }
    if (b.revolved) {
        // Enclose the entire second axis segment, including any offset
        // and tilt. Its perpendicular circles project to ellipses with
        // semiaxes r and r*abs(dot), even when the axes are not parallel.
        const auto offset = b.origin - a.origin;
        const double drift = std::max((offset + b.axis * (lo - b.pad)).Crossed(a.axis).Modulus(),
                                      (offset + b.axis * (hi + b.pad)).Crossed(a.axis).Modulus());
        const double dot = std::min(1., std::abs(a.axis.Dot(b.axis)));
        if (!std::isfinite(drift)) return 0.;
        lowRadius = std::max(lowRadius, b.minRadius * dot - drift);
        highRadius = std::min(highRadius, b.maxRadius + drift);
    }
    return std::max(0., std::max(a.minRadius - highRadius, lowRadius - a.maxRadius) - pad);
}
} // namespace

int main(int argc, char** argv) {
    if (caelab::mesher::version_requested(argc, argv)) {
        std::cout << "radial_bounds " << CAELAB_MESHER_VERSION << " (OCCT " << OCC_VERSION_COMPLETE << ")\n";
        return 0;
    }
    if (argc != 1) return 1;
    std::cin.imbue(std::locale::classic());
    std::cout.imbue(std::locale::classic());
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    std::string version;
    int count;
    if (!(std::cin >> version >> count) || version != "radial-1" || count <= 0) return 1;
    std::cout << version << ' ' << OCC_VERSION_COMPLETE << ' ' << count << '\n';
    std::vector<Face> faces;
    for (int i = 0; i < count; ++i) {
        TopoDS_Shape shape;
        const auto path = std::to_string(i) + ".brep";
        if (!BinTools::Read(shape, path.c_str()) || shape.IsNull() || shape.ShapeType() != TopAbs_FACE) return 2;
        Bnd_Box box;
        BRepBndLib::Add(shape, box, true);
        if (box.IsVoid() || box.IsOpen()) return 3;
        const auto a = box.CornerMin().XYZ(), b = box.CornerMax().XYZ();
        if (!finitePoint(a) || !finitePoint(b)) return 3;
        std::cout << i << ' ' << a.X() << ' ' << a.Y() << ' ' << a.Z()
                  << ' ' << b.X() << ' ' << b.Y() << ' ' << b.Z() << '\n';
        try {
            faces.push_back(describe(TopoDS::Face(shape), std::max(a.Modulus(), b.Modulus())));
        } catch (const Standard_Failure&) {
            faces.emplace_back();
        }
    }
    int left, right;
    while (std::cin >> left >> right) {
        if (left == -1 && right == -1) return std::cout.flush() ? 0 : 5;
        if (left < 0 || left >= count || right < 0 || right >= count || left == right) return 4;
        auto& a = faces[left];
        auto& b = faces[right];
        double lower = std::max({supportGap(a, b), supportGap(b, a), projectedGap(a, b)});
        if (lower > 0. && !(a.verified() && b.verified())) lower = 0.;
        std::cout << left << ' ' << right << ' ' << lower << '\n';
    }
    return 4;
}
