#pragma once
#include <cstdint>

// Little-endian, X fastest. FileHeader, then objectCount repetitions of ObjectHeader
// and three independently sampled grids (mean, sigma, ell). Each grid consists of
// consecutive Z slabs: uint32 compressedBytes followed by the Blosc frame.
// A parameter axis of size 1 broadcasts exactly along that axis.
namespace TabulatedFormat
{
constexpr uint32_t kMagic = 0x31535047; // GPS1
// Optional trailer after all objects: tag followed by float[3] per object.
// The valid ray domain ends inside the final cell of a padded LOD.
constexpr uint32_t kDomainTag = 0x50494c43; // CLIP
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

