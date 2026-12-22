#pragma once
#include <cstdint>

// Little-endian, X fastest. FileHeader, then objectCount repetitions of ObjectHeader
// and three independently sampled grids (mean, sigma, ell). Each grid consists of
// consecutive Z slabs: uint32 compressedBytes followed by the Blosc frame.
// A parameter axis of size 1 broadcasts exactly along that axis.
namespace TabulatedFormat
{
constexpr uint32_t kMagic = 0x31535047; // GPS1
// JGP1 has one ObjectHeader with identical XYZ dimensions for every channel.
// JointHeader is followed by three arrays in length-prefixed Blosc frames of
// at most kJointChunk records apiece. Page, geometry and material arrays are
// kept separate so visibility tests never fetch the 36 material coefficients.
constexpr uint32_t kJointMagic = 0x3150474a; // JGP1
constexpr uint32_t kJointChunk = 131072;
struct JointHeader
{
    uint32_t active;
    float band, backgroundSigma, minEllShort, minEllLong;
};
struct JointPage
{
    uint32_t first, mask[2], interior[2]; // 4^3 nodes, bit x + 4*y + 16*z.
};
struct JointGeometry
{
    float mean, sigma, angle, minLength; // sigma * (cos(angle), sin(angle)), signed angle in [-pi/2, pi/2]
    float shortQ[4], longQ[4]; // xx yy zz xy
    float cross[4]; // short xz yz, long xz yz
};
struct JointMaterial
{
    uint16_t half[36]; // linear RGB, intercept, 8 RGB columns, 6 Cholesky entries
};
static_assert(sizeof(JointHeader) == 20 && sizeof(JointPage) == 20);
static_assert(sizeof(JointGeometry) == 64 && sizeof(JointMaterial) == 72);
// Optional trailer after all objects: tag followed by float[3] per object.
// The valid ray domain ends inside the final cell of a padded LOD.
constexpr uint32_t kDomainTag = 0x50494c43; // CLIP
// Alternative optional trailer for one stationary pleated sheet. The header
// is followed by a single length-prefixed Blosc frame containing two
// side-by-side width x height RGBA8 sRGB panels.
constexpr uint32_t kWeaveTag = 0x3156574c; // LWV1
struct WeaveHeader
{
    uint32_t width, height;
    float shortEll, longEll, shortVarianceFraction;
    float transverseScale, foldSlope, gateSharpness;
};
static_assert(sizeof(WeaveHeader) == 32);
constexpr uint32_t kSlabDepth = 8;
struct FileHeader
{
    uint32_t magic = kMagic;
    uint32_t objectCount = 0;
    float groundY = 0.f;
};
struct ObjectHeader
{
    uint32_t size[3][3]; // grid, axis. Mean FP16, sigma and ell FP32.
    float origin[3], voxelWidth;
    float minEll, maxEll;
    float color[3], roughness, metallic;
    uint32_t material; // 0 uniform, 1 mug, 2 sandstone, 3 rust
};
static_assert(sizeof(FileHeader) == 12 && sizeof(ObjectHeader) == 84);
}

