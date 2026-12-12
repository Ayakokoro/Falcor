#pragma once
#include "../../Source/RenderPasses/LatticeGPIS/TabulatedGPISFormat.h"
#include <Imath/half.h>
#include <blosc.h>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace lod
{
struct Field
{
    TabulatedFormat::ObjectHeader h{};
    std::vector<Imath::half> mean;
    std::vector<float> sigma, ell;
};

namespace grid_detail
{
static_assert(sizeof(Imath::half) == 2 && sizeof(float) == 4);

inline void checkShape(const TabulatedFormat::ObjectHeader& h)
{
    for (int i = 0; i < 3; ++i)
    {
        const uint32_t n = h.size[0][i];
        if (n < 2 || n > 2048 || !std::isfinite(h.origin[i]))
            throw std::runtime_error("Invalid GPIS mean domain for a D3D12 3D texture");
        for (int channel = 1; channel <= 2; ++channel)
            if (h.size[channel][i] != 1 && h.size[channel][i] != n)
                throw std::runtime_error("GPIS parameter dimensions must match the mean or broadcast");
    }
    if (!(h.voxelWidth > 0.f && std::isfinite(h.voxelWidth) && h.minEll > 0.f &&
          h.maxEll >= h.minEll && std::isfinite(h.maxEll)))
        throw std::runtime_error("Invalid GPIS voxel width or kernel bounds");
}

inline size_t count(const uint32_t* size)
{
    return size_t(size[0]) * size[1] * size[2];
}

inline void readBytes(std::istream& in, void* target, size_t bytes)
{
    if (!in.read(static_cast<char*>(target), std::streamsize(bytes)))
        throw std::runtime_error("Truncated GPIS field");
}

inline void writeBytes(std::ostream& out, const void* data, size_t bytes)
{
    if (!out.write(static_cast<const char*>(data), std::streamsize(bytes)))
        throw std::runtime_error("Could not write GPIS field");
}

// The file stores compact parameter grids without expanding degenerate axes.
template<typename T, typename Slab>
void forSlabs(const uint32_t* size, Slab process)
{
    const size_t slice = size_t(size[0]) * size[1];
    std::vector<char> packed;
    for (uint32_t z = 0; z < size[2]; z += TabulatedFormat::kSlabDepth)
    {
        const size_t bytes = sizeof(T) * slice * std::min(TabulatedFormat::kSlabDepth, size[2] - z);
        if (bytes > BLOSC_MAX_BUFFERSIZE) throw std::runtime_error("Oversized GPIS slab");
        process(z * slice, bytes, packed);
    }
}

template<typename T>
void readGrid(std::istream& in, const uint32_t* size, std::vector<T>& grid)
{
    grid.resize(count(size));
    forSlabs<T>(size, [&](size_t offset, size_t bytes, std::vector<char>& packed) {
        uint32_t length;
        readBytes(in, &length, sizeof(length));
        if (length < BLOSC_MIN_HEADER_LENGTH || length > bytes + BLOSC_MAX_OVERHEAD)
            throw std::runtime_error("Invalid GPIS slab size");
        packed.resize(length);
        readBytes(in, packed.data(), length);
        size_t actual = 0;
        if (blosc_cbuffer_validate(packed.data(), length, &actual) || actual != bytes ||
            blosc_decompress_ctx(packed.data(), grid.data() + offset, bytes, 4) != int(bytes))
            throw std::runtime_error("Corrupt GPIS Blosc slab");
    });
}

template<typename T>
void writeGrid(std::ostream& out, const uint32_t* size, const std::vector<T>& grid)
{
    forSlabs<T>(size, [&](size_t offset, size_t bytes, std::vector<char>& packed) {
        packed.resize(bytes + BLOSC_MAX_OVERHEAD);
        const int n = blosc_compress_ctx(4, BLOSC_SHUFFLE, sizeof(T), bytes, grid.data() + offset,
                                         packed.data(), packed.size(), "lz4", 0, 4);
        if (n <= 0) throw std::runtime_error("Could not compress GPIS slab");
        const uint32_t length = uint32_t(n);
        writeBytes(out, &length, sizeof(length));
        writeBytes(out, packed.data(), length);
    });
}

inline void checkValues(const Field& f)
{
    if (f.mean.size() != count(f.h.size[0]) || f.sigma.size() != count(f.h.size[1]) ||
        f.ell.size() != count(f.h.size[2]))
        throw std::runtime_error("GPIS channel size mismatch");
    for (const auto v : f.mean)
        if (!v.isFinite()) throw std::runtime_error("Non-finite GPIS mean");
    for (float s : f.sigma)
        if (!(s >= 0.f && std::isfinite(s))) throw std::runtime_error("Invalid GPIS amplitude");
    for (float l : f.ell)
        if (!(l >= f.h.minEll && l <= f.h.maxEll)) throw std::runtime_error("GPIS length outside header bounds");
}

// P evaluates the linear coarse basis at fine nodes 0 ... factor*(m-1).
// P'P is tridiagonal with identical off-diagonal entries on all intervals.
// Reuse its elimination coefficients for every line along this axis.
struct Axis
{
    size_t n, m, factor;
    double off, invStep;
    std::vector<double> invPivot;

    Axis(size_t nodes, size_t step) : n(nodes), m(2 + (nodes - 2) / step), factor(step), invPivot(m)
    {
        const double f = double(step);
        invStep = 1. / f;
        const double side = (f - 1.) * (2. * f - 1.) / (6. * f); // sum of (k/f)^2, k=1..f-1
        off = (f * f - 1.) / (6. * f);                         // sum of (k/f)(1-k/f)
        for (size_t j = 0; j < m; ++j)
        {
            const double diag = 1. + ((j == 0 || j + 1 == m) ? side : 2. * side);
            invPivot[j] = 1. / (diag - (j == 0 ? 0. : off * off * invPivot[j - 1]));
        }
    }

    // Process adjacent X lanes together on the strided Y and Z passes.
    template<size_t Width, typename In, typename Out>
    void solve(const In* src, Out* dst, size_t stride, double* rhs) const
    {
        for (size_t j = 0; j < m; ++j)
        {
            const In* center = src + stride * std::min(j * factor, n - 1);
            for (size_t c = 0; c < Width; ++c) rhs[j * Width + c] = float(center[c]);
        }
        for (size_t j = 0; j + 1 < m; ++j)
        {
            double* left = rhs + j * Width;
            double* right = left + Width;
            for (size_t k = 1; k < factor; ++k)
            {
                // Padding duplicates the last fine node at its original value.
                const In* p = src + stride * std::min(j * factor + k, n - 1);
                const double t = double(k) * invStep;
                for (size_t c = 0; c < Width; ++c)
                {
                    const double v = float(p[c]);
                    left[c] += (1. - t) * v;
                    right[c] += t * v;
                }
            }
            const double multiplier = off * invPivot[j];
            for (size_t c = 0; c < Width; ++c) right[c] -= multiplier * left[c];
        }
        for (size_t j = m; j-- > 0;)
        {
            double* row = rhs + j * Width;
            for (size_t c = 0; c < Width; ++c)
            {
                row[c] = (row[c] - (j + 1 < m ? off * row[Width + c] : 0.)) * invPivot[j];
                const float v = float(row[c]);
                if constexpr (std::is_same_v<Out, Imath::half>)
                    if (!(std::abs(v) <= 65504.f)) throw std::runtime_error("Projected GPIS mean exceeds FP16");
                dst[j * stride + c] = Out(v);
            }
        }
    }

    static constexpr size_t kWidth = 32;
    template<typename Out>
    void solveRow(const float* src, Out* dst, size_t stride, size_t width, double* rhs) const
    {
        size_t i = 0;
        for (; i + kWidth <= width; i += kWidth) solve<kWidth>(src + i, dst + i, stride, rhs);
        for (; i < width; ++i) solve<1>(src + i, dst + i, stride, rhs);
    }
};
} // namespace grid_detail

inline Field readField(std::istream& in)
{
    Field f;
    grid_detail::readBytes(in, &f.h, sizeof(f.h));
    grid_detail::checkShape(f.h);
    grid_detail::readGrid(in, f.h.size[0], f.mean);
    grid_detail::readGrid(in, f.h.size[1], f.sigma);
    grid_detail::readGrid(in, f.h.size[2], f.ell);
    grid_detail::checkValues(f);
    return f;
}

inline void writeField(std::ostream& out, const Field& f)
{
    grid_detail::checkShape(f.h);
    grid_detail::checkValues(f);
    grid_detail::writeBytes(out, &f.h, sizeof(f.h));
    grid_detail::writeGrid(out, f.h.size[0], f.mean);
    grid_detail::writeGrid(out, f.h.size[1], f.sigma);
    grid_detail::writeGrid(out, f.h.size[2], f.ell);
}

inline Field projectMean(const Field& src, int factor)
{
    using grid_detail::Axis;
    if (factor < 2) throw std::invalid_argument("GPIS reduction factor must be at least two");
    const auto* n = src.h.size[0];
    if (n[0] < 2 || n[1] < 2 || n[2] < 2 || src.mean.size() != grid_detail::count(n))
        throw std::invalid_argument("Invalid source mean dimensions");
    Axis x(n[0], factor), y(n[1], factor), z(n[2], factor);
    Field dst;
    dst.h = src.h;
    dst.h.voxelWidth *= float(factor);
    for (auto& size : dst.h.size)
    {
        size[0] = uint32_t(x.m);
        size[1] = uint32_t(y.m);
        size[2] = uint32_t(z.m);
    }

    // Projection in X and Y needs only one temporary X-reduced slice per
    // worker. The only full-depth float array has already shrunk in both axes.
    const size_t slice = x.m * y.m;
    std::vector<float> xy(slice * z.n);
    tbb::parallel_for(tbb::blocked_range<size_t>(0, z.n, 4), [&](const auto& range) {
        std::vector<double> rhs(std::max(x.m, Axis::kWidth * y.m));
        std::vector<float> rows(x.m * y.n);
        for (size_t k = range.begin(); k < range.end(); ++k)
        {
            for (size_t j = 0; j < y.n; ++j)
                x.solve<1>(src.mean.data() + (k * y.n + j) * x.n, rows.data() + j * x.m, 1, rhs.data());
            y.solveRow(rows.data(), xy.data() + k * slice, x.m, x.m, rhs.data());
        }
    });
    dst.mean.resize(slice * z.m);
    tbb::parallel_for(tbb::blocked_range<size_t>(0, y.m, 4), [&](const auto& range) {
        std::vector<double> rhs(Axis::kWidth * z.m);
        for (size_t j = range.begin(); j < range.end(); ++j)
            z.solveRow(xy.data() + j * x.m, dst.mean.data() + j * x.m, slice, x.m, rhs.data());
    });
    return dst;
}
} // namespace lod
