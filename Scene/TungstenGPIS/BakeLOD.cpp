// Offline local moment fits of a tabulated GPIS. Each LOD is fitted from
// the original field. All three filtered variants share the same FP16 mean.
#include "LODGrid.h"
#include <tbb/global_control.h>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace
{
using lod::Field;
using lod::grid_detail::count;
using Shape = const uint32_t*;

template<typename T>
std::vector<T> decimate(const std::vector<T>& src, Shape n, Shape m, int step)
{
    std::vector<T> dst(count(m));
    tbb::parallel_for(size_t(0), size_t(m[1]) * m[2], [&](size_t row) {
        const size_t y = std::min(row % m[1] * step, size_t(n[1] - 1));
        const size_t z = std::min(row / m[1] * step, size_t(n[2] - 1));
        const T* p = src.data() + (y + z * n[1]) * n[0];
        for (size_t x = 0; x < m[0]; ++x)
            dst[row * m[0] + x] = p[std::min(x * step, size_t(n[0] - 1))];
    });
    return dst;
}

void bounds(Field& f)
{
    const auto mm = std::minmax_element(f.ell.begin(), f.ell.end());
    f.h.minEll = *mm.first;
    f.h.maxEll = *mm.second;
}

Field point(const Field& src, int step)
{
    Field dst;
    dst.h = src.h;
    dst.h.voxelWidth *= step;
    for (auto& grid : dst.h.size)
        for (auto& n : grid) n = 1 + (n - 1 + step - 1) / step;
    dst.mean = decimate(src.mean, src.h.size[0], dst.h.size[0], step);
    dst.sigma = decimate(src.sigma, src.h.size[1], dst.h.size[1], step);
    dst.ell = decimate(src.ell, src.h.size[2], dst.h.size[2], step);
    bounds(dst);
    return dst;
}

// A lag is 1, 2, 4 or 8 fine spacings. Match the mean of the local
// stationary SE kernels, preserving any correlation between sigma and ell.
// In these scenes the original sigma and ell broadcast along Z.
constexpr int kMaxLags = 4;
struct Prior
{
    double variance = 0., slope = 0., acf[kMaxLags]{};
};

template<int F>
std::vector<Prior> windowPriors(const Field& src, Shape m)
{
    const auto* s = src.h.size[1];
    const auto* l = src.h.size[2];
    if (s[2] != 1 || l[2] != 1) throw std::runtime_error("This study requires Z-invariant input parameters");
    auto read = [](const std::vector<float>& v, Shape n, int x, int y) {
        return double(v[std::clamp(x, 0, int(n[0]) - 1) + std::clamp(y, 0, int(n[1]) - 1) * n[0]]);
    };
    std::vector<Prior> table(m[0] * m[1]);
    tbb::parallel_for(0, int(m[1]), [&](int y) {
        for (int x = 0; x < int(m[0]); ++x)
        {
            Prior& p = table[y * m[0] + x];
            for (int j = F * y - F/2; j <= F * y + F/2; ++j)
                for (int i = F * x - F/2; i <= F * x + F/2; ++i)
                {
                    const double s0 = read(src.sigma, s, i, j);
                    const double a = s0 * s0 / ((F + 1) * (F + 1));
                    const double q = double(src.h.voxelWidth) / read(src.ell, l, i, j);
                    p.variance += a;
                    p.slope += a * q * q; // One component in fine-index units.
                    double c = std::exp(-.5 * q * q);
                    for (int k = 0; k < kMaxLags; ++k)
                    {
                        p.acf[k] += a * c;
                        c *= c;
                        c *= c;
                    }
                }
        }
    });
    return table;
}

// Residuals at fine nodes in a cube one coarse voxel wide, centered on
// the coarse sample. Use the actual quantized trilinear reconstruction.
template<int F>
void residual(const Field& src, const Field& dst, int x, int y, int z, float* r)
{
    constexpr int N = F + 1;
    Shape n = src.h.size[0], m = dst.h.size[0];
    float patch[3][3][3];
    for (int k = 0; k < 3; ++k)
        for (int j = 0; j < 3; ++j)
        {
            const auto* row = dst.mean.data() + (std::clamp(z+k-1, 0, int(m[2])-1) * m[1]
                                                  + std::clamp(y+j-1, 0, int(m[1])-1)) * m[0];
            for (int i = 0; i < 3; ++i) patch[k][j][i] = float(row[std::clamp(x+i-1, 0, int(m[0])-1)]);
        }
    for (int k = 0; k < N; ++k)
    {
        const int iz = std::clamp(F*z + k - F/2, 0, int(n[2])-1);
        const float wz = float(std::abs(k - F/2)) / F;
        float plane[3][3];
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i)
                plane[j][i] = patch[1][j][i] + wz * (patch[k < F/2 ? 0 : 2][j][i] - patch[1][j][i]);
        for (int j = 0; j < N; ++j)
        {
            const int iy = std::clamp(F*y + j - F/2, 0, int(n[1])-1);
            const auto* row = src.mean.data() + (size_t(iz) * n[1] + iy) * n[0];
            const float wy = float(std::abs(j - F/2)) / F;
            float line[3];
            for (int i = 0; i < 3; ++i)
                line[i] = plane[1][i] + wy * (plane[j < F/2 ? 0 : 2][i] - plane[1][i]);
            for (int i = 0; i < N; ++i)
            {
                const int ix = std::clamp(F*x + i - F/2, 0, int(n[0])-1);
                const float wx = float(std::abs(i - F/2)) / F;
                const float mu = line[1] + wx * (line[i < F/2 ? 0 : 2] - line[1]);
                r[(k*N+j)*N+i] = float(row[ix]) - mu;
            }
        }
    }
}

// Fit all lags jointly, minimizing pair-count weighted squared errors in
// normalized covariance. Search in t = exp(-h^2 / (2 ell^2)), so each
// subsequent lag only needs two squarings. Refine the best grid interval.
template<int K>
double fitACF(const double* target, int N)
{
    auto cost = [&](double t) {
        double e = 0.;
        for (int k = 0; k < K; ++k)
        {
            double diff = t - target[k];
            e += (N - (1 << k)) * diff * diff;
            t *= t;
            t *= t;
        }
        return e;
    };
    int best = 0;
    double error = cost(0.);
    for (int i = 1; i <= 8; ++i)
    {
        const double e = cost(.125 * i);
        if (e < error) { best = i; error = e; }
    }
    double lo = std::max(0., .125 * (best-1)), hi = std::min(1., .125 * (best+1));
    constexpr double ratio = 0.6180339887498949;
    double x = hi - ratio*(hi-lo), y = lo + ratio*(hi-lo), a = cost(x), b = cost(y);
    for (int it = 0; it < 36; ++it)
    {
        if (a < b) { hi = y; y = x; b = a; x = hi - ratio*(hi-lo); a = cost(x); }
        else { lo = x; x = y; a = b; y = lo + ratio*(hi-lo); b = cost(y); }
    }
    return (lo + hi) * .5;
}

template<int F>
void fit(const Field& src, Field& coarse, std::vector<float>& gradient, std::vector<float>& acf)
{
    static constexpr int N = F + 1;
    static constexpr int K = F == 16 ? 4 : F == 8 ? 3 : 2;
    static constexpr int M = N*N*N;
    static constexpr double edges = double(N*N*(N-1));
    const auto m = coarse.h.size[0];
    const auto table = windowPriors<F>(src, m);
    const double h = src.h.voxelWidth;
    // Sub-fine changes are unidentifiable from the sample windows. Retain
    // the original length range even if it extends beyond these fit limits.
    const double minLength = std::min(h*.5, double(src.h.minEll));
    const double maxLength = std::max(h*F*2., double(src.h.maxEll));
    coarse.sigma.resize(coarse.mean.size());
    gradient.resize(coarse.mean.size());
    acf.resize(coarse.mean.size());
    // Batches bound the fine Z working set when the source is several GiB.
    for (int slab = 0; slab < int(m[2]); slab += 8)
    {
        int end = std::min(int(m[2]), slab + 8);
        tbb::parallel_for(slab * int(m[1]), end * int(m[1]), [&](int row) {
            const int z = row / m[1], y = row % m[1];
            float r[M];
            for (int x = 0; x < int(m[0]); ++x)
            {
                const size_t id = size_t(row)*m[0]+x;
                const Prior& prior = table[y*m[0]+x];
                residual<F>(src, coarse, x, y, z, r);
                double sum = 0., square = 0.;
                for (float v : r) { sum += v; square += double(v)*v; }
                const double mean = sum / M;
                const double residualVar = std::max(0., square / M - mean*mean);
                const double variance = prior.variance + residualVar;
                coarse.sigma[id] = float(std::sqrt(variance));
                if (variance == 0.)
                {
                    gradient[id] = acf[id] = src.h.minEll;
                    continue;
                }
                double slope = prior.slope;
                double target[K]{};
                if (residualVar > 0.)
                {
                    // At unit lag also accumulate all forward edge differences.
                    // Remove the mean slope per axis before taking the trace.
                    for (int k = 0; k < K; ++k)
                    {
                        const int lag = 1 << k;
                        double corr = 0.;
                        for (int axis = 0; axis < 3; ++axis)
                        {
                            const int stride = axis == 0 ? 1 : axis == 1 ? N : N*N;
                            const int nx = axis == 0 ? N-lag : N;
                            const int ny = axis == 1 ? N-lag : N;
                            const int nz = axis == 2 ? N-lag : N;
                            double first = 0., second = 0.;
                            for (int iz = 0; iz < nz; ++iz)
                                for (int iy = 0; iy < ny; ++iy)
                                {
                                    const float* p = r + (iz*N+iy)*N;
                                    for (int ix = 0; ix < nx; ++ix)
                                    {
                                        const double a = p[ix], b = p[ix+stride*lag];
                                        corr += (a-mean)*(b-mean);
                                        if (k == 0)
                                        {
                                            double d = b-a;
                                            first += d;
                                            second += d*d;
                                        }
                                    }
                                }
                            if (k == 0) slope += std::max(0., second - first*first/edges) / (3.*edges);
                        }
                        target[k] = corr / (3.*N*N*(N-lag));
                    }
                }
                gradient[id] = float(std::clamp(h * std::sqrt(variance / std::max(1.e-40, slope)), minLength, maxLength));
                for (int k = 0; k < K; ++k) target[k] = (target[k] + prior.acf[k]) / variance;
                const double t = fitACF<K>(target, N);
                acf[id] = float(std::clamp(h / std::sqrt(-2.*std::log(t)), minLength, maxLength));
            }
        });
    }
}

using Files = std::array<std::ofstream, 4>;
void bake(const Field& src, int level, Files& out)
{
    const int f = 1 << level;
    Field decimated = point(src, f);
    lod::writeField(out[0], decimated);
    std::vector<float> originalEll = std::move(decimated.ell);
    decimated = {};
    std::cout << "L" << level << " projecting" << std::endl;
    auto coarse = lod::projectMean(src, f);
    std::cout << "L" << level << " fitting " << coarse.mean.size() << " nodes" << std::endl;
    std::vector<float> grad, acf;
    switch (f)
    {
    case 2: fit<2>(src, coarse, grad, acf); break;
    case 4: fit<4>(src, coarse, grad, acf); break;
    case 8: fit<8>(src, coarse, grad, acf); break;
    case 16: fit<16>(src, coarse, grad, acf); break;
    default: throw std::invalid_argument("Expected L1-L4");
    }
    const auto write = [&](int method, std::vector<float>& ell) {
        coarse.ell = std::move(ell);
        bounds(coarse);
        lod::writeField(out[method], coarse);
        std::cout << "L" << level << " method " << method << " ell [" << coarse.h.minEll
                  << ", " << coarse.h.maxEll << "]" << std::endl;
    };
    for (int i=0; i<3; ++i)
        if (src.h.size[2][i] == 1) coarse.h.size[2][i] = 1;
    write(1, originalEll);
    std::copy_n(coarse.h.size[0], 3, coarse.h.size[2]);
    write(2, grad);
    write(3, acf);
}
} // namespace

int main(int argc, char** argv) try
{
    if (argc < 4) throw std::invalid_argument("Usage: BakeLOD input.gpis output_dir levels...");
    tbb::global_control threads(tbb::global_control::max_allowed_parallelism, 12);
    std::ifstream input(argv[1], std::ios::binary);
    TabulatedFormat::FileHeader header;
    lod::grid_detail::readBytes(input, &header, sizeof(header));
    if (header.magic != TabulatedFormat::kMagic || header.objectCount < 1 || header.objectCount > 2)
        throw std::runtime_error("Invalid GPIS file header");
    const std::filesystem::path folder(argv[2]);
    std::array<Files,5> files;
    const char* methods[] = {"point", "variance", "gradient", "acf"};
    std::vector<int> levels;
    for (int arg=3; arg<argc; ++arg)
    {
        const int l = std::stoi(argv[arg]);
        if (l < 1 || l > 4 || files[l][0].is_open()) throw std::invalid_argument("Expected unique LOD indices 1-4");
        levels.push_back(l);
        for (int method=0; method<4; ++method)
        {
            auto& out = files[l][method];
            out.exceptions(std::ios::badbit | std::ios::failbit);
            out.open(folder / ("L"+std::to_string(l)+"-"+methods[method]+".gpis"), std::ios::binary);
            out.write(reinterpret_cast<const char*>(&header), sizeof(header));
        }
    }
    uint32_t original[2][3]{};
    for (uint32_t i=0; i<header.objectCount; ++i)
    {
        std::cout << "Loading object " << i << std::endl;
        auto source = lod::readField(input);
        std::copy_n(source.h.size[0], 3, original[i]);
        for (int l : levels) bake(source, l, files[l]);
    }
    if (input.peek() != std::char_traits<char>::eof() || input.bad()) throw std::runtime_error("Unexpected trailing data");
    for (int l : levels)
        for (auto& out : files[l])
        {
            // Keep the physical box fixed even when a final cell is partial.
            const uint32_t tag = TabulatedFormat::kDomainTag;
            out.write(reinterpret_cast<const char*>(&tag), sizeof(tag));
            for (uint32_t i=0; i<header.objectCount; ++i)
                for (uint32_t n : original[i])
                {
                    const float valid = float(n - 1) / float(1 << l);
                    out.write(reinterpret_cast<const char*>(&valid), sizeof(valid));
                }
            out.close();
        }
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << std::endl;
    return 1;
}
