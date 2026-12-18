#include "TabulatedGPIS.h"
#include "GPISOctree.h"
#include <blosc.h>
#include <slang-gfx.h>
#include <algorithm>
#include <bitset>
#include <cmath>
#include <fstream>
#include <limits>
#include <type_traits>
#include <vector>

using namespace Falcor;

namespace
{
using namespace TabulatedFormat;

void readExact(std::ifstream& input, void* dest, size_t bytes)
{
    FALCOR_CHECK(input.read(static_cast<char*>(dest), std::streamsize(bytes)), "Truncated tabulated GPIS file.");
}

void validateObject(const ObjectHeader& h, uint32_t maxDim)
{
    float3 origin(h.origin[0], h.origin[1], h.origin[2]);
    float3 end;
    FALCOR_CHECK(std::isfinite(h.voxelWidth) && h.voxelWidth > 0.f && h.minEll > 0.f &&
                 h.maxEll >= h.minEll && std::isfinite(h.maxEll), "Invalid tabulated GPIS voxel width or kernel bounds.");
    for (int axis = 0; axis < 3; ++axis)
    {
        uint32_t n = h.size[0][axis];
        FALCOR_CHECK(n >= 2 && n <= maxDim, "Invalid tabulated GPIS mean dimension {} on axis {}.", n, axis);
        for (int grid = 1; grid < 3; ++grid)
            FALCOR_CHECK(h.size[grid][axis] == n || h.size[grid][axis] == 1,
                         "Tabulated GPIS parameter grid {} is incompatible on axis {}.", grid, axis);
        end[axis] = origin[axis] + float(n - 1) * h.voxelWidth;
        FALCOR_CHECK(std::isfinite(origin[axis]) && std::isfinite(end[axis]) && end[axis] > origin[axis],
                     "Invalid tabulated GPIS world bounds on axis {}.", axis);
        FALCOR_CHECK(h.color[axis] >= 0.f && h.color[axis] <= 1.f, "Invalid tabulated GPIS color.");
    }
    FALCOR_CHECK(h.material <= 3 && h.roughness >= 0.f && h.roughness <= 1.f && h.metallic >= 0.f && h.metallic <= 1.f,
                 "Invalid tabulated GPIS material.");
}

// A regular updateSubresourceData() uses the current frame's transient heap.
// Keep uploads in a private heap so staging storage can be recycled after each
// slab, without advancing the render graph's frame or resetting its resources.
class SlabUploader
{
public:
    explicit SlabUploader(Device* device) : mpDevice(device)
    {
        gfx::ITransientResourceHeap::Desc desc = {};
        desc.flags = gfx::ITransientResourceHeap::Flags::AllowResizing;
        desc.constantBufferSize = 65536;
        desc.samplerDescriptorCount = 16;
        desc.srvDescriptorCount = desc.uavDescriptorCount = desc.constantBufferDescriptorCount = 16;
        FALCOR_CHECK(SLANG_SUCCEEDED(device->getGfxDevice()->createTransientResourceHeap(desc, mpHeap.writeRef())) &&
                     SLANG_SUCCEEDED(mpHeap->synchronizeAndReset()),
                     "Could not allocate the GPIS texture upload heap.");
    }

    void readFrame(std::ifstream& input, void* dst, size_t bytes, int channel, uint32_t z)
    {
        uint32_t packedBytes;
        readExact(input, &packedBytes, sizeof(packedBytes));
        FALCOR_CHECK(packedBytes >= BLOSC_MIN_HEADER_LENGTH && packedBytes <= bytes + BLOSC_MAX_OVERHEAD,
                     "Invalid GPIS slab size in grid {} at z={}.", channel, z);
        mPacked.resize(packedBytes);
        readExact(input, mPacked.data(), packedBytes);
        size_t decodedBytes = 0;
        FALCOR_CHECK(blosc_cbuffer_validate(mPacked.data(), packedBytes, &decodedBytes) == 0 && decodedBytes == bytes,
                     "Invalid GPIS Blosc frame in grid {} at z={}.", channel, z);
        FALCOR_CHECK(blosc_decompress_ctx(mPacked.data(), dst, bytes, 4) == int(bytes),
                     "Cannot decode GPIS grid {} at z={}.", channel, z);
    }

    template<typename T>
    ref<Texture> readGrid(std::ifstream& input, const ObjectHeader& header, int channel,
                          float* maxEllSlope = nullptr, bool* mayHaveConstantEll = nullptr, bool* positiveSigma = nullptr)
    {
        const uint32_t* size = header.size[channel];
        const size_t slice = size_t(size[0]) * size[1];
        const size_t slab = slice * std::min(kSlabDepth, size[2]);
        FALCOR_CHECK(slab <= BLOSC_MAX_BUFFERSIZE / sizeof(T), "Tabulated GPIS slab exceeds the Blosc limit.");
        const auto format = channel == 0 ? ResourceFormat::R16Float : ResourceFormat::R32Float;
        auto texture = mpDevice->createTexture3D(size[0], size[1], size[2], format, 1, nullptr, ResourceBindFlags::ShaderResource);
        auto context = mpDevice->getRenderContext();
        context->resourceBarrier(texture.get(), Resource::State::CopyDest);
        context->submit();

        std::vector<T> samples(slab);
        float previous = 0.f;
        const int axes = int(size[0] > 1) + int(size[1] > 1) + int(size[2] > 1);
        if (mayHaveConstantEll) *mayHaveConstantEll = axes != 1;
        if (maxEllSlope && axes > 1)
        {
            *maxEllSlope = std::numeric_limits<float>::infinity();
            maxEllSlope = nullptr;
        }
        for (uint32_t z = 0; z < size[2]; z += kSlabDepth)
        {
            const uint32_t depth = std::min(kSlabDepth, size[2] - z);
            const size_t count = slice * depth;
            const size_t bytes = count * sizeof(T);
            readFrame(input, samples.data(), bytes, channel, z);
            const auto valid = [&](T x)
            {
                if constexpr (std::is_same_v<T, uint16_t>) return (x & 0x7c00u) != 0x7c00u; // finite FP16
                else return channel == 1 ? x >= 0.f && std::isfinite(x) : x >= header.minEll && x <= header.maxEll;
            };
            FALCOR_CHECK(std::all_of(samples.data(), samples.data() + count, valid),
                         "Invalid tabulated GPIS samples in grid {} at z={}.", channel, z);
            if (positiveSigma && *positiveSigma)
                *positiveSigma = std::all_of(samples.data(), samples.data() + count, [](T x) { return x > 1.001e-12f; });
            if (maxEllSlope)
            {
                if (!z) previous = float(samples[0]);
                for (size_t k = 0; k < count; ++k)
                {
                    float ell = float(samples[k]);
                    // With one varying axis, every cell spans two adjacent
                    // values. A strictly varying profile cannot use a plateau.
                    if ((z || k) && ell == previous && mayHaveConstantEll) *mayHaveConstantEll = true;
                    *maxEllSlope = std::max(*maxEllSlope, std::abs(ell - previous) / header.voxelWidth);
                    previous = ell;
                }
            }
            upload(texture.get(), samples.data(), size, z, depth, sizeof(T));
        }
        return texture;
    }

private:
    void upload(Texture* texture, const void* data, const uint32_t* size, uint32_t z, uint32_t depth, size_t texelBytes)
    {
        auto commands = mpHeap->createCommandBuffer();
        FALCOR_CHECK(commands, "Could not create GPIS upload command buffer.");
        auto encoder = commands->encodeResourceCommands();
        gfx::SubresourceRange range = {};
        range.mipLevelCount = range.layerCount = 1;
        gfx::ITextureResource::SubresourceData src = {data, texelBytes * size[0], texelBytes * size[0] * size[1]};
        encoder->uploadTextureData(texture->getGfxTextureResource(), range, {0, 0, int(z)},
                                   {int(size[0]), int(size[1]), int(depth)}, &src, 1);
        encoder->endEncoding();
        commands->close();
        mpDevice->getGfxCommandQueue()->executeCommandBuffer(commands.get());
        FALCOR_CHECK(SLANG_SUCCEEDED(mpHeap->finish()) && SLANG_SUCCEEDED(mpHeap->synchronizeAndReset()),
                     "Could not complete GPIS texture upload.");
    }

    Device* mpDevice;
    Slang::ComPtr<gfx::ITransientResourceHeap> mpHeap;
    std::vector<uint8_t> mPacked;
};

// Read one bounded frame at a time. The GPU layout is identical to the
// uncompressed stream, except that the material shader addresses uint pairs.
template<typename T, typename Validate>
ref<Buffer> readJointArray(Device* device, SlabUploader& uploader, std::ifstream& input,
                           uint32_t count, int channel, Validate validate)
{
    constexpr uint32_t stride = std::is_same_v<T, JointMaterial> ? 4 : sizeof(T);
    FALCOR_CHECK(count > 0 && uint64_t(count) * sizeof(T) <= UINT32_MAX, "Joint GPIS buffer is too large.");
    auto buffer = device->createStructuredBuffer(stride, count * (sizeof(T) / stride), ResourceBindFlags::ShaderResource);
    std::vector<T> frame(std::min(count, kJointChunk));
    for (uint32_t start = 0; start < count; start += kJointChunk)
    {
        const uint32_t size = std::min(count - start, kJointChunk);
        uploader.readFrame(input, frame.data(), sizeof(T) * size, channel, start);
        for (uint32_t i = 0; i < size; ++i)
            FALCOR_CHECK(validate(frame[i]), "Invalid sparse GPIS record {} in stream {}.", start + i, channel);
        buffer->setBlob(frame.data(), sizeof(T) * start, sizeof(T) * size);
    }
    return buffer;
}

// Test Q - I/maxEll^2 and I/minEll^2 - Q. The writer rounds the
// length bounds outwards, so both shifted matrices are strictly SPD.
bool boundedPrecision(const float* q, const float* xzYZ, double minEll, double maxEll)
{
    const double xy = q[3], xz = xzYZ[0], yz = xzYZ[1];
    auto positive = [&](double shift, double sign)
    {
        double a = sign * (q[0] - shift), b = sign * (q[1] - shift), c = sign * (q[2] - shift);
        return a > 0. && a*b > xy*xy && a*b*c + 2.*sign*xy*xz*yz > a*yz*yz + b*xz*xz + c*xy*xy;
    };
    return positive(1./(maxEll*maxEll), 1.) && positive(1./(minEll*minEll), -1.);
}

int4 axisMask(const uint32_t* size)
{
    return int4(size[0] == 1 ? 0 : -1, size[1] == 1 ? 0 : -1, size[2] == 1 ? 0 : -1, 0);
}
}

TabulatedGPIS::TabulatedGPIS(ref<Device> device, const std::filesystem::path& path)
{
    std::ifstream input(path, std::ios::binary);
    FALCOR_CHECK(input, "Cannot open tabulated GPIS '{}'.", path);
    readExact(input, &mHeader, sizeof(mHeader));
    const bool joint = mHeader.magic == TabulatedFormat::kJointMagic && mHeader.objectCount == 1;
    FALCOR_CHECK((joint || mHeader.magic == TabulatedFormat::kMagic) && mHeader.objectCount >= 1 && mHeader.objectCount <= 2 &&
                 std::isfinite(mHeader.groundY), "Invalid tabulated GPIS header in '{}'.", path);

    SlabUploader uploader(device.get());
    const uint32_t maxDim = device->getGfxDevice()->getDeviceInfo().limits.maxTextureDimension3D;
    for (uint32_t i = 0; i < mHeader.objectCount; ++i)
    {
        auto& object = mObjects[i];
        auto& h = object.header;
        readExact(input, &h, sizeof(h));
        validateObject(h, maxDim);
        for (int c = 1; c <= 2; ++c)
        {
            const auto* size = h.size[c];
            int axes = int(size[0] > 1) + int(size[1] > 1) + int(size[2] > 1);
            mLinearProfiles &= axes <= 1;
        }
        for (int a = 0; a < 3; ++a) object.validCells[a] = float(h.size[0][a] - 1);
        mMaxEll = std::max(mMaxEll, h.maxEll);
        if (joint)
        {
            using namespace TabulatedFormat;
            readExact(input, &mJoint, sizeof(mJoint));
            const auto& j = mJoint;
            uint64_t pages = 1, nodes = 1;
            for (int axis = 0; axis < 3; ++axis)
            {
                uint32_t n = h.size[0][axis];
                FALCOR_CHECK(h.size[1][axis] == n && h.size[2][axis] == n, "Joint GPIS channels must share one layout.");
                nodes *= n;
                pages *= (n + 3u) / 4u;
            }
            FALCOR_CHECK(h.material == 0 && pages <= UINT32_MAX && j.active && j.active <= nodes &&
                         j.band > 0.f && std::isfinite(j.band) && j.backgroundSigma > 1.001e-12f &&
                         std::isfinite((j.band + 1.f) * j.backgroundSigma) &&
                         j.minEllShort >= h.minEll && j.minEllLong >= h.minEll &&
                         j.minEllShort <= h.maxEll && j.minEllLong <= h.maxEll &&
                         std::isnormal(h.minEll * h.minEll) && std::isnormal(h.maxEll * h.maxEll),
                         "Invalid joint GPIS header in '{}'.", path);
            uint64_t rank = 0;
            uint32_t pageIndex = 0;
            const auto* shape = h.size[0];
            const uint32_t nx = (shape[0]+3)/4, ny = (shape[1]+3)/4;
            mpJointPages = readJointArray<JointPage>(device.get(), uploader, input, uint32_t(pages), 0, [&](const JointPage& page)
            {
                if (page.first != rank || (page.mask[0] & page.interior[0]) || (page.mask[1] & page.interior[1])) return false;
                // A partial page must not consume records for padding nodes.
                const uint32_t dx = std::min(4u, shape[0] - 4 * (pageIndex % nx));
                const uint32_t dy = std::min(4u, shape[1] - 4 * (pageIndex / nx % ny));
                const uint32_t dz = std::min(4u, shape[2] - 4 * (pageIndex / (nx * ny)));
                ++pageIndex;
                if (dx != 4 || dy != 4 || dz != 4)
                {
                    const uint64_t bits = (page.mask[0] | page.interior[0]) | (uint64_t(page.mask[1] | page.interior[1]) << 32);
                    const uint64_t columns = 0x1111111111111111ull * ((1u << dx) - 1);
                    const uint64_t rows = 0x0001000100010001ull * ((1u << (4 * dy)) - 1);
                    const uint64_t planes = UINT64_MAX >> (16 * (4 - dz));
                    if (bits & ~(columns & rows & planes)) return false;
                }
                rank += std::bitset<32>(page.mask[0]).count() + std::bitset<32>(page.mask[1]).count();
                return rank <= j.active;
            });
            FALCOR_CHECK(rank == j.active, "Joint GPIS page counts disagree with the parameter buffers.");
            mpJointGeometry = readJointArray<JointGeometry>(device.get(), uploader, input, j.active, 1, [&](const JointGeometry& p)
            {
                for (int k = 0; k < 4; ++k)
                {
                    mJointMaxQ[0][k] = std::max(mJointMaxQ[0][k], std::abs(p.shortQ[k]));
                    mJointMaxQ[1][k] = std::max(mJointMaxQ[1][k], std::abs(p.longQ[k]));
                    mJointMaxQ[2][k] = std::max(mJointMaxQ[2][k], std::abs(p.cross[k]));
                }
                return std::isfinite(p.mean) && std::isfinite(p.sigma) && p.sigma > 1.001e-12f &&
                       p.angle >= 0.f && p.angle <= 1.5707964f && p.minLength >= h.minEll && p.minLength <= h.maxEll &&
                       boundedPrecision(p.shortQ, p.cross, std::max(p.minLength, j.minEllShort), h.maxEll) &&
                       boundedPrecision(p.longQ, p.cross + 2, std::max(p.minLength, j.minEllLong), h.maxEll);
            });
            mpJointMaterial = readJointArray<JointMaterial>(device.get(), uploader, input, j.active, 2, [](const JointMaterial& p)
            {
                for (uint16_t v : p.half)
                    if ((v & 0x7c00u) == 0x7c00u) return false;
                for (int k = 0; k < 3; ++k)
                    if ((p.half[k] > 0x3c00u && p.half[k] != 0x8000u) || p.half[30+k] > 0x8000u) return false;
                return true;
            });
            FALCOR_CHECK(input.peek() == std::char_traits<char>::eof(), "Unexpected trailing data in joint GPIS file.");
            mLinearProfiles = false;
            mMaxEllSlope = std::numeric_limits<float>::infinity();
            logInfo("Joint GPIS: {} / {} nodes, {:.2f} MiB of pages, geometry and material.",
                    j.active, nodes, (pages * sizeof(JointPage) + double(j.active) * (sizeof(JointGeometry) + sizeof(JointMaterial))) / 1048576.);
            continue;
        }
        object.mean = uploader.readGrid<uint16_t>(input, h, 0);
        object.sigma = uploader.readGrid<float>(input, h, 1, nullptr, nullptr, &mPositiveSigma);
        object.ell = uploader.readGrid<float>(input, h, 2, &mMaxEllSlope, &object.mayHaveConstantEll);
    }
    if (input.peek() != std::char_traits<char>::eof())
    {
        uint32_t tag;
        readExact(input, &tag, sizeof(tag));
        if (tag == kWeaveTag)
        {
            const auto& h = mObjects[0].header;
            FALCOR_CHECK(mHeader.objectCount == 1 && mPositiveSigma && h.minEll == h.maxEll && h.material == 0,
                         "A lenticular sheet requires one stationary GPIS with positive amplitude.");
            for (int a = 0; a < 3; ++a)
                FALCOR_CHECK(h.size[1][a] == 1 && h.size[2][a] == 1, "Expected constant weave parameters.");
            auto& w = mWeave;
            readExact(input, &w, sizeof(w));
            FALCOR_CHECK(w.width > 0 && w.width <= 4096 && w.height > 0 && w.height <= 4096 &&
                         w.shortEll > 0.f && w.longEll >= w.shortEll &&
                         w.shortVarianceFraction >= 0.f && w.shortVarianceFraction < 1.f &&
                         std::isnormal(w.transverseScale * w.transverseScale) && w.transverseScale > 0.f &&
                         w.transverseScale <= 1.f && std::isfinite(w.longEll / w.transverseScale) &&
                         w.foldSlope > 0.f && std::isfinite(w.foldSlope) && w.gateSharpness > 0.f && std::isfinite(w.gateSharpness),
                         "Invalid lenticular sheet parameters in '{}'.", path);
            const double s = double(h.minEll) / w.shortEll, l = double(h.minEll) / w.longEll;
            FALCOR_CHECK(std::abs(w.shortVarianceFraction * s*s + (1. - w.shortVarianceFraction) * l*l - 1.) < 1.e-5,
                         "The single and dual weave kernels must have equal gradient variance.");
            std::vector<uint8_t> pixels(size_t(w.width) * w.height * 8);
            uploader.readFrame(input, pixels.data(), pixels.size(), 3, 0);
            mpWeaveAtlas = device->createTexture2D(2 * w.width, w.height, ResourceFormat::RGBA8UnormSrgb, 1, 1,
                                                   pixels.data(), ResourceBindFlags::ShaderResource);
        }
        else
        {
            FALCOR_CHECK(tag == kDomainTag, "Invalid GPIS domain trailer in '{}'.", path);
            for (uint32_t i = 0; i < mHeader.objectCount; ++i)
                readExact(input, mObjects[i].validCells, sizeof(mObjects[i].validCells));
        }
        FALCOR_CHECK(input.peek() == std::char_traits<char>::eof(), "Unexpected trailing data in '{}'.", path);
    }
    FALCOR_CHECK(!input.bad(), "Cannot read GPIS domain in '{}'.", path);
    for (uint32_t i = 0; i < mHeader.objectCount; ++i)
    {
        const auto& obj = mObjects[i];
        const auto& h = obj.header;
        float3 lo, hi;
        for (int a = 0; a < 3; ++a)
        {
            const float cells = float(h.size[0][a] - 1);
            lo[a] = h.origin[a];
            hi[a] = lo[a] + obj.validCells[a] * h.voxelWidth;
            FALCOR_CHECK(obj.validCells[a] > cells - 1.f && obj.validCells[a] <= cells && hi[a] > lo[a],
                         "Invalid clipped GPIS extent in '{}'.", path);
        }
        mBounds.include(AABB(lo, hi));
    }
}

void TabulatedGPIS::bindJointGeometry(const ShaderVar& root) const
{
    const auto* n = mObjects[0].header.size[0];
    root["gJointShape"] = uint3(n[0], n[1], n[2]);
    root["gJointBackground"] = float3((mJoint.band + 1.f) * mJoint.backgroundSigma, mJoint.backgroundSigma, mMaxEll);
    root["gJointMinLength"] = float2(mJoint.minEllShort, mJoint.minEllLong);
    root["gJointPages"] = mpJointPages;
    root["gJointGeometry"] = mpJointGeometry;
}

void TabulatedGPIS::bindJoint(const ShaderVar& root, uint32_t materialMode) const
{
    bindJointGeometry(root);
    root["gJointMaterial"] = mpJointMaterial;
    root["gJointMaterialMode"] = materialMode;
}

void TabulatedGPIS::bindJointSpacing(const ShaderVar& root, bool directional) const
{
    root["gJointRaySpacing"] = uint32_t(directional);
    for (int i = 0; i < 3; ++i) root["gJointMaxQ"][i] = mJointMaxQ[i];
}

bool TabulatedGPIS::editJoint(Gui::Widgets& w, uint32_t& mode) const
{
    const auto* n = mObjects[0].header.size[0];
    const double fraction = mJoint.active / (double(n[0]) * n[1] * n[2]);
    w.text(fmt::format("Joint nodes: {} x {} x {} ({:.2f}% active)", n[0], n[1], n[2], 100. * fraction));
    w.text(fmt::format("Min. lengths: {:.5g}, {:.5g}", mJoint.minEllShort, mJoint.minEllLong));
    static const Gui::DropdownList modes = {{0, "Mean linear RGB"}, {1, "Joint RGB"}, {2, "Joint RGB + residual noise"}};
    return w.dropdown("Sparse 3D material", modes, mode);
}

bool TabulatedGPIS::editWeave(Gui::Widgets& w, uint32_t& mode, bool& dual)
{
    static const Gui::DropdownList materials = {
        {0, "Mean albedo"}, {1, "Logit / total slope"}, {2, "Logit / fold slope"},
        {3, "Soft switch / total slope"}, {4, "Soft switch / fold slope"}
    };
    bool changed = w.checkbox("Separate fold and yarn kernels", dual);
    changed |= w.dropdown("Weave material", materials, mode);
    if (!dual && (mode == 2 || mode == 4)) w.text("Single kernel uses the total slope.");
    return changed;
}

void TabulatedGPIS::bindWeave(const ShaderVar& root, uint32_t mode, bool dual) const
{
    root["gWeaveAtlas"] = mpWeaveAtlas;
    auto w = root["gWeave"];
    w["size"] = int2(mWeave.width, mWeave.height);
    w["ell"] = float2(mWeave.shortEll, mWeave.longEll);
    w["effectiveEll"] = mObjects[0].header.minEll;
    w["shortVariance"] = mWeave.shortVarianceFraction;
    w["eta"] = mWeave.transverseScale;
    w["slope"] = mWeave.foldSlope;
    w["beta"] = mWeave.gateSharpness;
    w["mode"] = mode;
    w["dual"] = uint32_t(dual);
}

void TabulatedGPIS::validateLattice(float spacingInEll, float radiusInEll, bool twoLevel, float2 baseEll, uint32_t subdivisions) const
{
    FALCOR_CHECK(subdivisions == 1 || subdivisions == 2, "Invalid tabulated interpolation subdivision count.");
    FALCOR_CHECK(spacingInEll > 0.f && radiusInEll > spacingInEll, "Invalid tabulated field noise spacing or support.");
    if (twoLevel)
        FALCOR_CHECK(std::ceil(radiusInEll / spacingInEll) <= 32768.f, "Two-level stationary stencil exceeds 32768 intervals.");
    for (uint32_t i = 0; i < mHeader.objectCount; ++i)
    {
        const auto& h = mObjects[i].header;
        const auto* n = h.size[0];
        const double reach = std::hypot(double(n[0]-1), double(n[1]-1), double(n[2]-1)) * h.voxelWidth +
                             double(radiusInEll) * (hasWeave() ? mWeave.longEll / mWeave.transverseScale : h.maxEll);
        // The lower stationary level can be up to 2.5 times finer than the requested length.
        // Check the finest interpolation index as well as the source index.
        const float spacing = hasWeave() ? spacingInEll * mWeave.shortEll :
                              spacingInEll * h.minEll / (twoLevel ? 2.5f : float(subdivisions));
        if (twoLevel)
        {
            const float base = baseEll[i] > 0.f ? baseEll[i] : h.minEll;
            FALCOR_CHECK(h.minEll / base >= 2.5f * std::numeric_limits<float>::min() &&
                         std::isfinite(2.5f * (h.maxEll / base)) && std::isfinite(2.5f * h.maxEll * radiusInEll),
                         "Tabulated GPIS object {} has an unrepresentable two-level length range.", i);
        }
        FALCOR_CHECK(spacing > 0.f && std::isfinite(spacing) && reach / spacing < 8388608.,
                     "Tabulated GPIS object {} exceeds float lattice index precision.", i);
        if (hasJointGrid())
            FALCOR_CHECK(double(radiusInEll) * h.maxEll / spacing <= 32768., "Joint GPIS kernel support exceeds 32768 intervals.");
    }
}

void TabulatedGPIS::prepareOctree(ref<Device> device, float band, uint32_t leafSize)
{
    FALCOR_CHECK(leafSize == 1 || leafSize == 4, "Tabulated octree leaves must be 1 or 4 cells wide.");
    FALCOR_CHECK(!hasJointGrid() || band <= mJoint.band, "Octree band exceeds the baked joint GPIS band of {} sigma.", mJoint.band);
    const uint32_t slot = leafSize == 1 ? 0 : 1;
    auto& tree = mOctrees[slot];
    if (tree.nodes && tree.band == band)
    {
        mActiveOctree = slot;
        return;
    }
    // Reduce the resident, quantized textures first. Even for Dragon only
    // one uint per 8^3 cells needs to be read back for sparse packing.
    constexpr const char* shader = "RenderPasses/LatticeGPIS/ClassifyTabulatedGPIS.cs.slang";
    DefineList defines;
    if (hasJointGrid()) defines.add("GPIS_JOINT", "1");
    auto pass = ComputePass::create(device, shader, "main", defines);
    auto context = device->getRenderContext();
    std::vector<uint32_t> nodes, entries;
    std::vector<uint4> mixed[2];
    int4 tiles[2] = {};
    auto bindObject = [&](const ShaderVar& vars, const Object& object)
    {
        const auto* n = object.header.size[0];
        if (hasJointGrid()) bindJointGeometry(vars);
        else
        {
            vars["gMean"] = object.mean;
            vars["gSigma"] = object.sigma;
        }
        vars["gSigmaMask"] = axisMask(object.header.size[1]);
        vars["gCells"] = uint3(n[0], n[1], n[2]) - 1u;
        vars["gBand"] = band;
    };
    for (uint32_t i = 0; i < mHeader.objectCount; ++i)
    {
        const auto& object = mObjects[i];
        const auto* n = object.header.size[0];
        const uint3 cells = uint3(n[0], n[1], n[2]) - 1u;
        const uint3 blocks = (cells + 7u) / 8u;
        auto signs = device->createStructuredBuffer(sizeof(uint32_t), blocks.x * blocks.y * blocks.z,
                                                    ResourceBindFlags::UnorderedAccess | ResourceBindFlags::ShaderResource);
        auto vars = pass->getRootVar();
        bindObject(vars, object);
        vars["gBlockCount"] = blocks;
        vars["gLeafSize"] = leafSize;
        vars["gSigns"] = signs;
        pass->execute(context, blocks * 5u);
        tiles[i] = GPISOctree::appendGrid(int3(cells), signs->getElements<uint32_t>(), nodes, entries, mixed[i]);
    }
    // Complete mixed 4^3 nodes on the GPU. The per-cell signs never need
    // a dense grid allocation or a round trip through the host.
    auto newNodes = device->createStructuredBuffer(sizeof(uint32_t), uint32_t(nodes.size()),
        ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess, MemoryType::DeviceLocal, nodes.data());
    auto newEntries = device->createStructuredBuffer(sizeof(uint32_t), uint32_t(entries.size()),
        ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, entries.data());
    ref<ComputePass> refine;
    for (uint32_t i = 0; i < mHeader.objectCount; ++i)
    {
        if (mixed[i].empty()) continue;
        if (!refine) refine = ComputePass::create(device, shader, "classifyCells", defines);
        const uint32_t count = uint32_t(mixed[i].size());
        const uint32_t width = std::min(count, 65535u);
        auto vars = refine->getRootVar();
        bindObject(vars, mObjects[i]);
        vars["gMixedBricks"] = device->createStructuredBuffer(sizeof(uint4), count, ResourceBindFlags::ShaderResource,
                                                              MemoryType::DeviceLocal, mixed[i].data());
        vars["gSigns"] = newNodes;
        vars["gRowWidth"] = width;
        vars["gBrickCount"] = count;
        refine->execute(context, uint3(width, (count + width - 1) / width, 1) * 4u);
    }
    std::vector<uint32_t> activeEntries;
    for (uint32_t i = 0; i < entries.size(); ++i)
    {
        uint32_t word = entries[i] >> 5;
        if (word != 1u && word != 2u) activeEntries.push_back(i);
    }
    tree = {};
    tree.activeEntries = std::move(activeEntries);
    tree.nodes = std::move(newNodes);
    tree.entries = std::move(newEntries);
    std::copy_n(tiles, mHeader.objectCount, tree.tiles);
    tree.band = band;
    mActiveOctree = slot;
    logInfo("Tabulated GPIS octree: {} objects, {} words, {} entries, {} refined bricks, {}^3 leaves, {} sigma.",
            mHeader.objectCount, nodes.size(), entries.size(), mixed[0].size() + mixed[1].size(), leafSize, band);
}

void TabulatedGPIS::prepareNodeBounds(ref<Device> device, float spacingInEll, float radiusInEll)
{
    auto& tree = mOctrees[mActiveOctree];
    FALCOR_CHECK(tree.entries, "Build the GPIS octree before its statistical bounds.");
    if (tree.bounds && tree.spacingInEll == spacingInEll && tree.radiusInEll == radiusInEll) return;

    constexpr const char* shader = "RenderPasses/LatticeGPIS/BuildOctreeBounds.cs.slang";
    constexpr uint32_t stride = GPISOctree::kBoundsStride;
    const uint32_t count = tree.entries->getElementCount();
    const uint32_t active = uint32_t(tree.activeEntries.size());
    FALCOR_CHECK(active <= (UINT32_MAX - count) / 8u, "Too many GPIS octree bounds.");
    const uint32_t numRecords = count + 8u * active;
    auto bounds = device->createStructuredBuffer(stride, numRecords, ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    // Every 16^3 entry has a parent bound. Only active tiles need 8^3 children.
    std::vector<uint32_t> map(count, UINT32_MAX);
    for (uint32_t i = 0; i < active; ++i) map[tree.activeEntries[i]] = count + 8u * i;
    auto index = device->createStructuredBuffer(sizeof(uint32_t), uint32_t(map.size()), ResourceBindFlags::ShaderResource,
                                                 MemoryType::DeviceLocal, map.data());
    auto context = device->getRenderContext();
    auto build = ComputePass::create(device, shader);
    for (uint32_t i = 0; i < mHeader.objectCount; ++i)
    {
        const auto& o = mObjects[i];
        const auto* n = o.header.size[0];
        const auto& tiles = tree.tiles[i];
        const uint32_t tileCount = tiles.x * tiles.y * tiles.z;
        const uint32_t width = std::min(tileCount, 65535u);
        auto vars = build->getRootVar();
        vars["gMean"] = o.mean;
        vars["gSigma"] = o.sigma;
        vars["gEll"] = o.ell;
        vars["gSigmaMask"] = axisMask(o.header.size[1]);
        vars["gEllMask"] = axisMask(o.header.size[2]);
        vars["gCells"] = uint3(n[0], n[1], n[2]) - 1u;
        vars["gVoxel"] = o.header.voxelWidth;
        vars["gSpacing"] = spacingInEll * o.header.minEll;
        vars["gRadius"] = radiusInEll;
        vars["gTiles"] = uint4(tiles);
        vars["gChildMap"] = index;
        vars["gBounds"] = bounds;
        vars["gCount"] = tileCount;
        vars["gRowWidth"] = width;
        build->execute(context, uint3(width * 256u, (tileCount + width - 1) / width, 8));
    }
    if (active)
    {
        auto reduce = ComputePass::create(device, shader, "reduceParents");
        auto vars = reduce->getRootVar();
        vars["gBounds"] = bounds;
        vars["gChildMap"] = index;
        vars["gCount"] = count;
        constexpr uint32_t row = 65535u * 128u;
        vars["gRowWidth"] = row;
        reduce->execute(context, uint3(std::min(count, row), (count + row - 1u) / row, 1));
    }
    tree.boundMap = std::move(index);
    tree.bounds = std::move(bounds);
    tree.spacingInEll = spacingInEll;
    tree.radiusInEll = radiusInEll;
    logInfo("GPIS node bounds: {} 16^3 entries, {} 8^3 nodes, {:.2f} MiB.",
            count, 8u * active, (double(numRecords) * stride + map.size() * sizeof(uint32_t)) / 1048576.);
}

void TabulatedGPIS::bindNodeBounds(const ShaderVar& root) const
{
    const auto& tree = mOctrees[mActiveOctree];
    root["gOctreeBoundMap"] = tree.boundMap;
    root["gOctreeBounds"] = tree.bounds;
}

ref<Buffer> TabulatedGPIS::buildMacroMajorants(ref<Device> device, bool pointwise) const
{
    FALCOR_CHECK(!pointwise || mPositiveSigma, "Fixed delta tracking requires sigma > 1.001e-12 throughout the tabulated grid.");
    // Fixed rates per 4^3 cells. The joint field has four nested bounds
    // indexed by the range of the normalized mean on a ray segment.
    uint3 cells[2], bricks[2];
    uint64_t count = 0;
    for (uint32_t i = 0; i < mHeader.objectCount; ++i)
    {
        const auto* n = mObjects[i].header.size[0];
        cells[i] = uint3(n[0], n[1], n[2]) - 1u;
        bricks[i] = (cells[i] + 3u) / 4u;
        count += uint64_t(bricks[i].x) * bricks[i].y * bricks[i].z;
    }
    const uint32_t stride = hasJointGrid() ? sizeof(float4) : sizeof(float);
    FALCOR_CHECK(count <= UINT32_MAX / stride, "Too many macrofacet majorant bricks.");
    auto bounds = device->createStructuredBuffer(stride, uint32_t(count),
                                                 ResourceBindFlags::UnorderedAccess | ResourceBindFlags::ShaderResource);
    DefineList defines;
    if (pointwise) defines.add("MACRO_FIXED_DELTA", "1");
    if (hasJointGrid()) defines.add("GPIS_JOINT", "1");
    auto build = ComputePass::create(device, "RenderPasses/LatticeGPIS/MacrofacetMajorants.cs.slang", "main", defines);
    uint32_t offset = 0;
    for (uint32_t i = 0; i < mHeader.objectCount; ++i)
    {
        const auto& object = mObjects[i];
        auto vars = build->getRootVar();
        if (hasJointGrid()) bindJointGeometry(vars);
        else
        {
            vars["gMean"] = object.mean;
            vars["gSigma"] = object.sigma;
            vars["gEll"] = object.ell;
        }
        vars["gSigmaMask"] = axisMask(object.header.size[1]);
        vars["gEllMask"] = axisMask(object.header.size[2]);
        vars["gVoxel"] = object.header.voxelWidth;
        vars["gCells"] = cells[i];
        vars["gBricks"] = bricks[i];
        vars["gOffset"] = offset;
        vars["gMajorants"] = bounds;
        build->execute(device->getRenderContext(), bricks[i] * 5u);
        offset += bricks[i].x * bricks[i].y * bricks[i].z;
    }
    logInfo("Macrofacet: {} majorant bricks ({:.2f} MiB).", count, double(count) * stride / 1048576.);
    return bounds;
}

void TabulatedGPIS::bind(const ShaderVar& field) const
{
    field["boundsMin"] = mBounds.minPoint;
    field["boundsMax"] = mBounds.maxPoint;
    field["objectCount"] = mHeader.objectCount;
    field["groundY"] = mHeader.groundY;
    field["octreeMaxLength"] = mMaxEll;
    field["clipCount"] = 1;
    field["clipFirstLevel"] = 0;
    field["clipResolution"] = 0;
    field["octreeNodeCount"] = octreeNodeCount();
    const auto& tree = mOctrees[mActiveOctree];
    field["octreeNodes"] = tree.nodes;
    field["octreeEntries"] = tree.entries;
    for (uint32_t i = 0; i < 2; ++i)
    {
        const auto& object = mObjects[i < mHeader.objectCount ? i : 0];
        const auto& h = object.header;
        const auto* n = h.size[0];
        field["clipLevels"][i] = float4(h.origin[0], h.origin[1], h.origin[2], h.voxelWidth);
        field["objectCells"][i] = int4(int(n[0]) - 1, int(n[1]) - 1, int(n[2]) - 1, int(h.material));
        field["validCells"][i] = float3(object.validCells[0], object.validCells[1], object.validCells[2]);
        field["objectTiles"][i] = tree.tiles[i];
        field["sigmaMask"][i] = axisMask(h.size[1]);
        field["ellMask"][i] = axisMask(h.size[2]);
        field["objectColor"][i] = float4(h.color[0], h.color[1], h.color[2], h.roughness);
        field["objectParams"][i] = float4(h.minEll, h.metallic, h.maxEll, 0.f);
        field[i == 0 ? "mean0" : "mean1"] = object.mean;
        field[i == 0 ? "sigma0" : "sigma1"] = object.sigma;
        field[i == 0 ? "ell0" : "ell1"] = object.ell;
    }
}
