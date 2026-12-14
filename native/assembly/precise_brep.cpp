// Optional OCCT helper. Convert an exact binary transfer into a text BREP
// that consumers of BRepTools (including Gmsh) can open without BinTools.
#include <BinTools.hxx>
#include <Standard_Version.hxx>
#include "caelab_mesher_version.hpp"
#include <BRepTools.hxx>
#include <TopoDS_Shape.hxx>
#include <fstream>
#include <iostream>
#include <limits>
#include <locale>

namespace {
// OCCT can set precision(15) inside individual sections. Restore round-trip
// precision at the separator before each field, without changing the locale,
// whitespace, section layout or any shape data in the OCCT writer.
class PrecisionBuffer final : public std::streambuf {
    std::streambuf& sink;
    std::ostream& writer;

    int_type overflow(int_type value) override {
        writer.precision(std::numeric_limits<double>::max_digits10);
        if (traits_type::eq_int_type(value, traits_type::eof()))
            return traits_type::not_eof(value);
        return sink.sputc(traits_type::to_char_type(value));
    }

    std::streamsize xsputn(const char* data, std::streamsize size) override {
        writer.precision(std::numeric_limits<double>::max_digits10);
        return sink.sputn(data, size);
    }

public:
    PrecisionBuffer(std::streambuf& target, std::ostream& stream)
        : sink(target), writer(stream) {}
};
}

int main(int argc, char** argv) {
    if (caelab::mesher::version_requested(argc, argv)) {
        std::cout << "precise_brep " << CAELAB_MESHER_VERSION << " (OCCT " << OCC_VERSION_COMPLETE << ")\n";
        return 0;
    }
    if (argc != 2) return 1;
    TopoDS_Shape shape;
    if (!BinTools::Read(shape, argv[1]) || shape.IsNull()) return 2;
    std::ostream output(nullptr);
    PrecisionBuffer buffer(*std::cout.rdbuf(), output);
    output.rdbuf(&buffer);
    output.imbue(std::locale::classic());
    output << "DBRep_DrawableShape\n";
    BRepTools::Write(shape, output, false, false, TopTools_FormatVersion_CURRENT);
    std::cout.flush();
    return output && std::cout ? 0 : 3;
}
