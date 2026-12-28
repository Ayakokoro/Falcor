#include "FCCField.h"
#include <cmath>
#include <vector>

using namespace Falcor;

FCCField::FCCField(ref<Device> device, RenderContext* context, const TabulatedGPIS& field,
                   bool cached, bool compact, const FCCSparseOptions& sparse)
{
    // Both stencils use the phase-averaged normalization from
    // tools/GlobalLattice/covariance.py. The Cartesian pitch is the nearest
    // neighbour distance divided by sqrt(2). The compact fit has its own pitch.
    const double pitch = compact ? .68 : .5 / std::sqrt(2.);
    const double amplitude = compact ? .49910881686846637 : .24172165221923209;
    const int maxR2 = compact ? 2 : 32; // 12 neighbours, or R = 2 ell.
    const int extent = compact ? 1 : 5;
    std::vector<float4> taps;
    for (int z = -extent; z <= extent; ++z)
        for (int y = -extent; y <= extent; ++y)
            for (int x = -extent; x <= extent; ++x)
            {
                int r2 = x*x + y*y + z*z;
                if ((r2 & 1) || r2 > maxR2) continue;
                double w = compact ? (r2 == 0 ? 1. : .72) : std::exp(-r2 * pitch * pitch / (1. - 2.*pitch*pitch/3.));
                taps.emplace_back(float(x), float(y), float(z), float(amplitude*w));
            }
    FALCOR_CHECK(taps.size() == (compact ? 13u : 381u), "Invalid FCC filter.");
    mTaps = device->createStructuredBuffer(sizeof(float4), uint32_t(taps.size()), ResourceBindFlags::ShaderResource,
                                           MemoryType::DeviceLocal, taps.data());
    uint64_t total = 0;
    uint32_t scratch[2] = {};
    for (uint32_t id = 0; id < field.objectCount(); ++id)
    {
        const auto& h = field.header(id);
        mPitch[id] = float(pitch * h.minEll);
        FALCOR_CHECK(std::isnormal(mPitch[id]), "Invalid FCC grid spacing.");
        // Compare the actual dyadic endpoints, avoiding a spurious extra
        // octave from log2 roundoff at an exact power of two.
        for (uint32_t level = 0; ; ++level)
        {
            double ell = std::ldexp(double(h.minEll), int(level));
            double step = std::ldexp(double(mPitch[id]), int(level));
            FALCOR_CHECK(level < 128 && std::isfinite(float(ell)) && std::isfinite(float(step)),
                         "FCC scale range exceeds single precision.");
            ++mLevels[id];
            uint3 n;
            for (int a = 0; a < 3; ++a)
            {
                double cells = std::ceil(double(field.validCells(id)[a]) * h.voxelWidth / step);
                FALCOR_CHECK(cells <= (1u << 22), "Insufficient float precision for the FCC domain.");
                // Parent taps for site j are within two coordinates of
                // (j-e_x)/2. Include both padding sites even on shifted grids.
                n[a] = uint32_t(cells) + 5;
            }
            if (cached && !sparse.tileSize)
            {
                n.x = (n.x + 1u) / 2u;
                uint64_t plane = uint64_t(n.x) * n.y;
                FALCOR_CHECK(plane <= (1ull << 30) && plane * n.z <= (1ull << 30),
                             "FCC level exceeds 4 GiB. Use direct evaluation.");
                uint32_t count = uint32_t(plane * n.z);
                mLayouts[id].emplace_back(n, level == 0 ? uint32_t(total) : 0u);
                if (level == 0)
                    total += count;
                else
                    scratch[(level - 1) & 1] = std::max(scratch[(level - 1) & 1], count);
            }
            if (ell >= double(h.maxEll)) break;
        }
    }
    if (cached)
    {
        if (sparse.tileSize)
        {
            mSparse = std::make_unique<FCCSparseLayout>(device, context, field, mPitch, mLevels, sparse);
            total = mSparse->slots;
        }
        FALCOR_CHECK(total + scratch[0] + scratch[1] <= (1ull << 30),
                     "FCC coefficients and temporary storage exceed 4 GiB. Use direct evaluation.");
        mCache = device->createStructuredBuffer(sizeof(float), uint32_t(total));
        DefineList defines;
        if (mSparse) mSparse->addDefines(defines);
        if (multilevel() || mSparse)
        {
            defines.add("RC_FCC_MULTILEVEL", "1");
            for (uint32_t i = 0; i < 2; ++i)
                if (scratch[i]) mScratch[i] = device->createStructuredBuffer(sizeof(float), scratch[i]);
        }
        mGenerate = ComputePass::create(device, "RenderPasses/LatticeGPIS/FCCGenerate.cs.slang", "main", defines);
    }
    logInfo("FCC {}: {} taps, levels [{}, {}], {} cached scalar slots ({:.3f} MiB), {} scratch slots.",
            cached ? "cached" : "direct", taps.size(), mLevels.x, mLevels.y, total,
            double(total * sizeof(float)) / (1u << 20), scratchCount());
}

uint32_t FCCField::scratchCount() const
{
    uint32_t count = 0;
    for (const auto& b : mScratch) if (b) count += b->getElementCount();
    return count;
}

void FCCField::generate(RenderContext* context, const TabulatedGPIS& field, ref<Sampler> sampler, uint32_t seed)
{
    auto r = mGenerate->getRootVar();
    field.bind(r["gField"]);
    r["gLinear"] = sampler;
    r["gFccPitch"] = mPitch;
    r["gFccTaps"] = mTaps;
    r["gFccTapCount"] = mTaps->getElementCount();
    r["gFccSeed"] = seed;
    if (mSparse)
    {
        r["gFccOutput"] = mCache;
        mSparse->generate(context, mGenerate.get(), mCache.get());
        return;
    }
    for (uint32_t id = 0; id < field.objectCount(); ++id)
    {
        r["gFccObject"] = id;
        // Alternate two temporary buffers from coarse to fine. Reading
        // the previous UAV as an SRV orders dispatches through Falcor.
        for (uint32_t remaining = mLevels[id]; remaining > 0; --remaining)
        {
            uint32_t level = remaining - 1;
            uint4 n = mLayouts[id][level];
            uint32_t count = n.x * n.y * n.z;
            uint32_t row = std::min(65535u * 128u, count);
            r["gFccLayout"] = n;
            r["gFccRow"] = row;
            r["gFccOutput"] = level == 0 ? mCache : mScratch[(level - 1) & 1];
            if (multilevel())
            {
                bool hasParent = remaining < mLevels[id];
                r["gFccLevel"] = level;
                r["gFccParentLayout"] = hasParent ? mLayouts[id][remaining] : uint4(0);
                // For the coarsest dispatch supply a distinct, unused SRV.
                r["gFccParent"] = hasParent || level == 0 ? mScratch[level & 1] : mCache;
            }
            mGenerate->execute(context, uint3(row, (count + row - 1u)/row, 1));
        }
    }
}

void FCCField::bind(const ShaderVar& root) const
{
    root["gFccPitch"] = mPitch;
    if (mCache)
    {
        root["gFccCache"] = mCache;
        if (mSparse)
        {
            mSparse->bind(root);
            if (auto pieces = mSparse->pieces()) pieces->bind(root);
            return;
        }
        for (uint32_t i = 0; i < 2; ++i)
            root["gFccDims"][i] = mLayouts[i].empty() ? uint4(0) : mLayouts[i][0];
    }
    else
    {
        if (multilevel()) root["gFccLevels"] = mLevels;
        root["gFccTaps"] = mTaps;
        root["gFccTapCount"] = mTaps->getElementCount();
    }
}
