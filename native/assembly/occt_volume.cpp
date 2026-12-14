// Cross-check the volume of one original OCCT BREP. No mesh input.
#include <BRepAdaptor_Surface.hxx>
#include <BRepGProp.hxx>
#include <BRepTools.hxx>
#include <BRep_Builder.hxx>
#include <BRep_Tool.hxx>
#include <GProp_GProps.hxx>
#include <Geom2d_Curve.hxx>
#include <Standard_Version.hxx>
#include "caelab_mesher_version.hpp"
#include <TopExp.hxx>
#include <TopExp_Explorer.hxx>
#include <TopTools_IndexedMapOfShape.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Edge.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Vertex.hxx>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
// Keep every nested location. Only the placement of a single solid root
// may differ. An identical serialized shape is required, not just equal mass.
std::string localSolid(const char* path, gp_Trsf& placement) {
    TopoDS_Shape shape;
    BRep_Builder builder;
    if (!BRepTools::Read(shape, path, builder) || shape.ShapeType() != TopAbs_SOLID)
        throw std::runtime_error("Expected a single BREP solid root");
    placement = shape.Location().Transformation();
    if (placement.IsNegative() || std::abs(placement.ScaleFactor()-1.) > 1.e-13)
        throw std::runtime_error("Expected a proper rigid placement");
    shape.Location(TopLoc_Location());
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    stream << std::setprecision(std::numeric_limits<double>::max_digits10);
    BRepTools::Write(shape, stream, false, false, TopTools_FormatVersion_CURRENT);
    if (!stream || stream.str().empty()) throw std::runtime_error("Failed to serialize solid");
    return stream.str();
}

int matchPlacement(const char* first, const char* second) {
    gp_Trsf donor, target;
    if (localSolid(first, donor) != localSolid(second, target)) return 7;
    const gp_Trsf move = target.Multiplied(donor.Inverted());
    std::cout << "placement-1 " << OCC_VERSION_COMPLETE << '\n';
    for (int i=1; i<=3; ++i) {
        for (int j=1; j<=4; ++j) std::cout << move.Value(i, j) << ' ';
        std::cout << '\n';
    }
    return 0;
}

// Separate integration of the oriented surface flux. Green's theorem on
// the UV domain turns the integral of (S-O).(Su x Sv)/3 into a sum over
// oriented pcurves of an antiderivative in u, multiplied by dv. Fixed
// 8-point Gauss-Legendre panels are independent of BRepGProp's adaptivity.
constexpr double nodes[] = {.18343464249564980, .52553240991632899, .79666647741362674, .96028985649753623};
constexpr double weights[] = {.36268378337836198, .31370664587788729, .22238103445337447, .10122853629037626};

double flux(const TopoDS_Face& face, const gp_XYZ& origin, int panels) {
    BRepAdaptor_Surface surface(face);
    const double u0 = .5*(surface.FirstUParameter()+surface.LastUParameter());
    long double sum = 0.;
    for (TopExp_Explorer it(face, TopAbs_EDGE); it.More(); it.Next()) {
        const auto& edge = TopoDS::Edge(it.Current());
        if (edge.Orientation() != TopAbs_FORWARD && edge.Orientation() != TopAbs_REVERSED)
            throw std::runtime_error("Unsupported internal edge");
        double a, b;
        auto curve = BRep_Tool::CurveOnSurface(edge, face, a, b);
        if (curve.IsNull() || !(a < b)) throw std::runtime_error("Invalid pcurve");
        const double dt = .5*(b-a)/panels;
        const double signedDt = edge.Orientation() == TopAbs_FORWARD ? dt : -dt;
        for (int i=0; i<panels; ++i) for (int k=0; k<4; ++k) for (int s : {-1, 1}) {
            gp_Pnt2d uv;
            gp_Vec2d tangent;
            curve->D1(a+(2*i+1+s*nodes[k])*dt, uv, tangent);
            if (tangent.Y() == 0.) continue;
            constexpr int m = 3;
            const double du = .5*(uv.X()-u0)/m;
            long double inner = 0.;
            for (int j=0; j<m; ++j) for (int r=0; r<4; ++r) for (int z : {-1, 1}) {
                gp_Pnt point;
                gp_Vec pu, pv;
                surface.D1(u0+(2*j+1+z*nodes[r])*du, uv.Y(), point, pu, pv);
                inner += weights[r]*(point.XYZ()-origin).Dot(pu.Crossed(pv).XYZ())/3.;
            }
            sum += inner*weights[k]*signedDt*du*tangent.Y();
        }
    }
    return static_cast<double>(sum);
}

int measure(const char* path) {
    TopoDS_Shape shape;
    BRep_Builder builder;
    if (!BRepTools::Read(shape, path, builder)) return 2;
    TopTools_IndexedMapOfShape solids, vertices, faces;
    TopExp::MapShapes(shape, TopAbs_SOLID, solids);
    if (solids.Extent() != 1) return 3;
    TopExp::MapShapes(solids(1), TopAbs_VERTEX, vertices);
    TopExp::MapShapes(solids(1), TopAbs_FACE, faces);
    if (vertices.IsEmpty() || faces.IsEmpty()) return 4;
    for (TopExp_Explorer it(solids(1), TopAbs_SHELL); it.More(); it.Next())
        if (!BRep_Tool::IsClosed(it.Current())) return 5;
    std::cout << "volume-1 " << OCC_VERSION_COMPLETE << ' ' << solids.Extent() << ' '
              << faces.Extent() << ' ' << vertices.Extent() << '\n';
    gp_XYZ center(0., 0., 0.);
    // Index loops: range iteration over OCCT maps needs OCCT 7.8 or newer.
    for (int i = 1; i <= vertices.Extent(); ++i) {
        const auto p = BRep_Tool::Pnt(TopoDS::Vertex(vertices(i)));
        center += p.XYZ();
        std::cout << p.X() << ' ' << p.Y() << ' ' << p.Z() << '\n';
    }
    center.Divide(vertices.Extent());
    GProp_GProps stock, adaptive;
    BRepGProp::VolumeProperties(solids(1), stock, true);
    double error = BRepGProp::VolumeProperties(solids(1), adaptive, 1e-8, true);
    std::cout << stock.Mass() << ' ' << adaptive.Mass() << ' ' << error << '\n';
    if (std::abs(stock.Mass()-adaptive.Mass()) <= .001*adaptive.Mass()) return 0;
    for (double tolerance : {1e-6, 1e-8}) {
        GProp_GProps checked;
        error = BRepGProp::VolumePropertiesGK(solids(1), checked, tolerance, true, true);
        std::cout << checked.Mass() << ' ' << error << '\n';
    }
    for (int panels : {128, 256}) {
        long double value = 0.;
        for (int i = 1; i <= faces.Extent(); ++i) value += flux(TopoDS::Face(faces(i)), center, panels);
        std::cout << static_cast<double>(value) << '\n';
    }
    return 0;
}
}

int main(int argc, char** argv) {
    if (caelab::mesher::version_requested(argc, argv)) {
        std::cout << "occt_volume " << CAELAB_MESHER_VERSION << " (OCCT " << OCC_VERSION_COMPLETE << ")\n";
        return 0;
    }
    std::cout.imbue(std::locale::classic());
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    try {
        if (argc == 4 && std::string(argv[1]) == "--placement")
            return matchPlacement(argv[2], argv[3]);
        if (argc != 2) return 1;
        return measure(argv[1]);
    } catch (...) {
        return 6;
    }
}
