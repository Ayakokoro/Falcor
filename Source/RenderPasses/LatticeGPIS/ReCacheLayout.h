#pragma once
#include "Falcor.h"

class TabulatedGPIS;

/** Static, camera-independent ReCache data. All per-realization writes live in the render pass. */
class ReCacheLayout
{
public:
    ReCacheLayout(Falcor::ref<Falcor::Device> device, Falcor::RenderContext* ctx,
                  const TabulatedGPIS& field, float kappa, float band);

    Falcor::ref<Falcor::Buffer> tiles;      // RCTile, one record per occupied tile
    Falcor::ref<Falcor::Buffer> tileMap;    // int, -1 for empty tiles
    Falcor::ref<Falcor::Buffer> intervals;  // FP16 min/max of original half data, FP32 mean slope
    Falcor::ref<Falcor::Buffer> chunks;     // uint2(tile, first local corner), groups of 256 corners
    uint32_t tileCount = 0, cornerCount = 0, voxelCount = 0, chunkCount = 0;
    Falcor::uint4 dims[2] = {}; // tile map dimensions and first index per object
    Falcor::float2 widths = {}; // tile width in world units
};
