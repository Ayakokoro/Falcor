#pragma once
#include <filesystem>

namespace MountainGPIS
{
/** Bake a grid of signed distances and a statistically filtered, twice-coarser GP in the same world frame. */
void bake(const std::filesystem::path& mesh, const std::filesystem::path& output, float fineVoxelSize, float sigma, float ell,
          float latticeSpacingInEll = 0.5f, float kernelRadiusInEll = 3.f);
}
