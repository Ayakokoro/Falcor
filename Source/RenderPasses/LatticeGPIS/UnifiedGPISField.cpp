#include "UnifiedGPISField.h"
#include "DensityGridUtils.h"
#include "MeshDistanceField.h"
#include <algorithm>
#include <cmath>
#include <iterator>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4146 4244 4267 4275 4456 4996)
#endif
#include <openvdb/tools/Interpolation.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

using namespace Falcor;

bool UnifiedGPISParameters::operator==(const UnifiedGPISParameters& rhs) const
{
    return surfaceAmplitude == rhs.surfaceAmplitude && surfaceLength == rhs.surfaceLength &&
           cloudAmplitude == rhs.cloudAmplitude && cloudLength == rhs.cloudLength &&
           extinctionScale == rhs.extinctionScale && densityWorldScale == rhs.densityWorldScale &&
           all(densityTranslation == rhs.densityTranslation) && blendWidth == rhs.blendWidth &&
           surfaceEnabled == rhs.surfaceEnabled && cloudEnabled == rhs.cloudEnabled && densityFirst == rhs.densityFirst &&
           cloudStationaryLUT == rhs.cloudStationaryLUT;
}

namespace
{
#include "StationaryCloudLUT.inl"

// target = sqrt(2*pi) * extinction * ell. Index the fitted curve by the
// monotone Rice mean so the original dilute tail and vacuum stay unchanged.
float cloudNormalizedMean(double target, bool stationary)
{
    const float u = GPISDensity::normalizedMean(target);
    if (!stationary) return u;

    constexpr size_t last = std::size(kCloudLutValues) - 1;
    constexpr float maxU = kCloudLutMinU + float(last) * kCloudLutStep;
    static_assert(last > 0 && kCloudLutValues[last] == maxU);
    if (u >= maxU) return u;
    if (u <= kCloudLutMinU)
    {
        // Fade the fitted offset over two more standard deviations. This
        // also joins the unmodified large-target asymptote in DensityFirst.
        const float t = std::max(0.f, 1.f + .5f * (u - kCloudLutMinU));
        return u + t * t * (3.f - 2.f * t) * (kCloudLutValues[0] - kCloudLutMinU);
    }
    const float x = (u - kCloudLutMinU) / kCloudLutStep;
    const size_t i = std::min(size_t(x), last - 1);
    return kCloudLutValues[i] + (x - float(i)) * (kCloudLutValues[i + 1] - kCloudLutValues[i]);
}

// phi(5)/Phi(5). Below this extinction the cloud lies at least five standard deviations
// above zero. Keep exact vacuum values, including immediately outside the VDB's support.
constexpr double kVacuumTarget = 1.4867199409049055e-6;

float4 fieldNode(float distance, double target, const UnifiedGPISParameters& p)
{
    const float vacuumMean = p.cloudAmplitude > 0.f ? GPISDensity::kVacuumMean * p.cloudAmplitude : 1.f;
    const float4 background = p.surfaceEnabled ? float4(distance, p.surfaceAmplitude, p.surfaceLength, 0.f)
                                               : float4(vacuumMean, 0.f, p.cloudLength, 1.f);
    if (target <= kVacuumTarget) return background;

    const float u = cloudNormalizedMean(target, p.cloudStationaryLUT);
    // Fade out the extremely dilute tail between three and five standard deviations.
    const double t = std::clamp((5.0 - u) * 0.5, 0.0, 1.0);
    const double coverage = t * t * (3.0 - 2.0 * t);
    const double cloudMean = double(p.cloudAmplitude) * u;
    if (!p.surfaceEnabled)
        return float4(float((1.0 - coverage) * vacuumMean + coverage * cloudMean),
                      float(coverage * p.cloudAmplitude), p.cloudLength, 1.f);

    // Polynomial smooth minimum of two means expressed in world-distance units. Its
    // derivative w.r.t. the cloud mean supplies the same local mixture for the kernel and albedo.
    const double h = std::clamp(0.5 + 0.5 * (distance - cloudMean) / p.blendWidth, 0.0, 1.0);
    const double weight = coverage * h;
    const double mean = (1.0 - weight) * distance + weight * (cloudMean - p.blendWidth * (1.0 - h));
    return float4(float(mean), float((1.0 - weight) * p.surfaceAmplitude + weight * p.cloudAmplitude),
                  float((1.0 - weight) * p.surfaceLength + weight * p.cloudLength), float(weight));
}
}

ref<Buffer> UnifiedGPISField::createMeanTable(ref<Device> device, bool cloudStationaryLUT)
{
    // Uniform samples in log2(target), from -20 (below the vacuum threshold) to +5.
    // Compose the same conversion as the CPU node bake once, before dispatch.
    std::vector<float> values(25 * 256 + 1);
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = cloudNormalizedMean(std::exp2(double(i) / 256.0 - 20.0), cloudStationaryLUT);
    return device->createStructuredBuffer(sizeof(float), uint32_t(values.size()), ResourceBindFlags::ShaderResource,
                                          MemoryType::DeviceLocal, values.data());
}

std::unique_ptr<MeshClipmap> UnifiedGPISField::create(ref<Device> device, std::shared_ptr<const MeshDistanceField> mesh,
    const std::filesystem::path& densityFile, const std::string& gridName,
    uint32_t resolution, uint32_t levelCount, const UnifiedGPISParameters& p)
{
    FALCOR_CHECK(mesh && p.surfaceAmplitude >= 0.f && p.cloudAmplitude >= 0.f && p.surfaceLength > 0.f && p.cloudLength > 0.f &&
                 std::isfinite(p.surfaceAmplitude) && std::isfinite(p.cloudAmplitude * GPISDensity::kVacuumMean) &&
                 std::isfinite(p.surfaceLength) && std::isfinite(p.cloudLength) && p.blendWidth > 0.f && std::isfinite(p.blendWidth),
                 "Unified GPIS requires a mesh, nonnegative finite amplitudes, and positive finite correlation lengths and blend width.");
    FALCOR_CHECK(p.extinctionScale >= 0.f && std::isfinite(p.extinctionScale) && p.densityWorldScale > 0.f &&
                 std::isfinite(p.densityWorldScale) && all(isfinite(p.densityTranslation)), "Invalid unified GPIS density placement or extinction.");

    auto grid = GPISDensity::readFloatGrid(densityFile, gridName);
    const float maxDensity = GPISDensity::validateDensity(*grid);
    const double factor = GPISDensity::kSqrtTwoPi * p.cloudLength * p.extinctionScale;
    const double maxTarget = factor * maxDensity;
    const double maxFloat = std::numeric_limits<float>::max();
    FALCOR_CHECK(maxTarget <= maxFloat && maxTarget * p.cloudAmplitude + p.blendWidth <= maxFloat,
                 "Unified GPIS density or blend width exceeds representable mean values.");
    AABB bounds = mesh->getBounds();
    // Include the noisy mountain's narrow exterior and the full interpolation halo of the placed fog.
    bounds.minPoint -= float3(6.f * p.surfaceAmplitude);
    bounds.maxPoint += float3(6.f * p.surfaceAmplitude);
    openvdb::Vec3d indexLo(0.0), indexHi(0.0);
    if (maxDensity > 0.f)
    {
        const auto box = grid->evalActiveVoxelBoundingBox();
        indexLo = box.min().asVec3d() - openvdb::Vec3d(1.0);
        indexHi = box.max().asVec3d() + openvdb::Vec3d(1.0);
        for (int axis = 0; axis < 3; ++axis)
            FALCOR_CHECK(indexLo[axis] >= INT32_MIN && indexHi[axis] <= INT32_MAX, "Unified GPIS density halo exceeds VDB coordinates.");
        const AABB fog = GPISDensity::transformBox(grid->transform(), indexLo, indexHi);
        bounds.include(fog.minPoint * p.densityWorldScale + p.densityTranslation);
        bounds.include(fog.maxPoint * p.densityWorldScale + p.densityTranslation);
    }
    FALCOR_CHECK(all(isfinite(bounds.minPoint)) && all(isfinite(bounds.maxPoint)), "Unified GPIS world bounds are not representable.");
    const bool sampleCloud = p.cloudEnabled && (p.densityFirst || (p.cloudAmplitude > 0.f && maxTarget > kVacuumTarget));
    auto row = [mesh = std::move(mesh), grid = std::move(grid), p, indexLo, indexHi, factor, maxDensity, sampleCloud](
        float3 origin, float spacing, int firstX, int count, float4* dst)
    {
        std::vector<float> distances(size_t(count), 0.f);
        if (p.surfaceEnabled) mesh->sampleRow(origin, spacing, count, distances.data(), firstX);
        // The immutable VDB is shared; each parallel row keeps its own accessor cache.
        openvdb::tree::ValueAccessor<const openvdb::FloatTree, false> accessor(grid->constTree());
        for (int i = 0; i < count; ++i)
        {
            float density = 0.f;
            if (sampleCloud)
            {
                const float x = origin.x + float(firstX + i) * spacing;
                const openvdb::Vec3d local((double(x) - p.densityTranslation.x) / p.densityWorldScale,
                    (double(origin.y) - p.densityTranslation.y) / p.densityWorldScale,
                    (double(origin.z) - p.densityTranslation.z) / p.densityWorldScale);
                const auto index = grid->worldToIndex(local);
                if (index.x() > indexLo.x() && index.y() > indexLo.y() && index.z() > indexLo.z() &&
                    index.x() < indexHi.x() && index.y() < indexHi.y() && index.z() < indexHi.z())
                    density = std::clamp(openvdb::tools::BoxSampler::sample(accessor, index), 0.f, maxDensity);
            }
            dst[i] = p.densityFirst ? float4(distances[i], density, 0.f, 0.f) : fieldNode(distances[i], factor * density, p);
        }
    };
    return std::make_unique<MeshClipmap>(device, resolution, levelCount, bounds, std::move(row));
}
