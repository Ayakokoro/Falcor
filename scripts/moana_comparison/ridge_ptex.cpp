// Extract one mip level of each successive Mountain B quad, v-major RGB.
// Non-square or lower-resolution faces are sampled at texel centres.
#include <Ptexture.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) try
{
    if (argc != 5) throw std::runtime_error("Expected input.ptx, face count, tile side and output.rgb8");
    const int count = std::stoi(argv[2]);
    const int side = std::stoi(argv[3]);
    if (side < 1 || side > 16 || !std::has_single_bit(unsigned(side)))
        throw std::runtime_error("Expected a power of two from 1 to 16");
    Ptex::String error;
    Ptex::PtexPtr<PtexTexture> texture(PtexTexture::open(argv[1], error));
    if (!texture) throw std::runtime_error(error.c_str());
    if (texture->numFaces() != count || texture->meshType() != Ptex::mt_quad || texture->numChannels() != 3)
        throw std::runtime_error("Unexpected Ptex face count, mesh type, or number of channels");
    std::ofstream out(argv[4], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    int logSide = std::countr_zero(unsigned(side));
    for (int face = 0; face < count; ++face)
    {
        auto res = texture->getFaceInfo(face).res;
        res.ulog2 = std::min<int>(res.ulog2, logSide);
        res.vlog2 = std::min<int>(res.vlog2, logSide);
        for (int v = 0; v < side; ++v)
            for (int u = 0; u < side; ++u)
            {
                float rgb[3]{};
                texture->getPixel(face, u * res.u() / side, v * res.v() / side, rgb, 0, 3, res);
                for (float color : rgb)
                {
                    if (!std::isfinite(color)) throw std::runtime_error("Non-finite Ptex value");
                    out.put(char(uint8_t(std::clamp(color * 255.f + 0.5f, 0.f, 255.f))));
                }
            }
    }
    out.close();
    std::cout << argv[1] << " " << count << " quads, " << side << "x" << side << "\n";
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << "\n";
    return 1;
}
