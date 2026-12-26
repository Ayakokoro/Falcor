#pragma once

// Optional linear RGB atlas for the six Mountain B PLYs, in mesh/quad/v/u order.
#include "PbrtSceneLoader.h"
#include <embree3/rtcore.h>
#include <pbrt/materials.h>
#include <pbrt/textures.h>
#include <pbrt/util/colorspace.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace moana::ridge {
namespace pb = pbrt;
struct Colors {
    static constexpr uint32_t quads = 72010;
    static constexpr std::array<unsigned, 6> counts = {31452, 9771, 9753, 9739, 8095, 3200};
    uint32_t side = 0;
    std::vector<float> values;
    unsigned terrainID = RTC_INVALID_GEOMETRY_ID;
    bool heightBlend = false;

    void load(const std::filesystem::path &path) {
        std::ifstream stream(path, std::ios::binary | std::ios::ate);
        if (!stream) throw std::runtime_error("Cannot open MOANA_RIDGE_COLORS " + path.string());
        const auto size = stream.tellg();
        stream.seekg(0);
        uint32_t h[4];
        if (!stream.read(reinterpret_cast<char *>(h), sizeof(h)) ||
            h[0] != 0x31504752u || h[1] != quads || h[3] != 3 ||
            !h[2] || h[2] > 16 || (h[2] & (h[2] - 1u)))
            throw std::runtime_error("Invalid MOANA_RIDGE_COLORS header");
        side = h[2];
        size_t n = size_t(quads) * side * side * 3;
        if (size != std::streamoff(sizeof(h) + n * sizeof(float)))
            throw std::runtime_error("Incorrect MOANA_RIDGE_COLORS size");
        values.resize(n);
        if (!stream.read(reinterpret_cast<char *>(values.data()), n * sizeof(float)) ||
            !std::all_of(values.begin(), values.end(), [](float c) {
                return std::isfinite(c) && c >= 0.f && c <= 1.f;
            }))
            throw std::runtime_error("MOANA_RIDGE_COLORS requires finite reflectance in [0, 1]");
        std::cout << "Mountain B atlas " << quads << " quads at " << side << "x" << side
                  << " from " << path << std::endl;
    }

    void bind(const PbrtScene &db, const PbrtObject &obj, unsigned id) {
        if (!side || obj.name != "isMountainB") return;
        if (obj.shapes.size() != counts.size() || terrainID != RTC_INVALID_GEOMETRY_ID)
            throw std::runtime_error("Unexpected isMountainB mesh group");
        for (size_t i = 0; i < counts.size(); ++i) {
            const auto &mesh = db.geometry.meshes[obj.shapes[i].meshID];
            if (mesh.name != "isMountainB_geometry_0000" + std::to_string(i+1) + ".ply" ||
                mesh.triangles.size() != 2u * counts[i])
                throw std::runtime_error("Unexpected isMountainB PLY order or face count");
        }
        terrainID = id;
    }

    glm::vec3 sample(unsigned tri, float b1, float b2) const {
        const float u = (tri & 1u) ? b1 : b1 + b2;
        const float v = (tri & 1u) ? b1 + b2 : b2;
        const float x = std::clamp(u * side - .5f, 0.f, float(side-1));
        const float y = std::clamp(v * side - .5f, 0.f, float(side-1));
        const unsigned x0 = unsigned(x), x1 = std::min(x0+1,side-1);
        const unsigned y0 = unsigned(y), y1 = std::min(y0+1,side-1);
        const auto read = [&](unsigned i, unsigned j) {
            const auto *texel = values.data() + (((tri/2) * side + j) * side + i) * 3;
            return glm::vec3(texel[0],texel[1],texel[2]);
        };
        const auto a = glm::mix(read(x0,y0), read(x1,y0), x - x0);
        const auto b = glm::mix(read(x0,y1), read(x1,y1), x - x0);
        return glm::clamp(glm::mix(a, b, y - y0), 0.f, 1.f);
    }

    glm::vec3 albedo(unsigned tri, float b1, float b2, float worldY) const {
        if (!heightBlend || worldY >= 1000.f) return sample(tri, b1, b2);
        const glm::vec3 lowland(0.5f);
        if (worldY <= 100.f) return lowland;
        const float t = (worldY - 100.f) / 900.f;
        const float w = t * t * (3.f - 2.f * t);
        // Both endpoints are linear reflectances. Convert to a spectrum only after blending.
        return glm::mix(lowland, sample(tri, b1, b2), w);
    }

    pb::Material diffuse(unsigned tri, float b1, float b2, float worldY) const {
        // CPU path shading evaluates this spectrum into the BSDF immediately
        // on the same thread, before tracing the next intersection.
        const auto c = albedo(tri, b1, b2, worldY);
        thread_local pb::RGBAlbedoSpectrum spectrum(*pb::RGBColorSpace::sRGB, pb::RGB(0,0,0));
        thread_local pb::SpectrumConstantTexture texture(&spectrum);
        thread_local pb::DiffuseMaterial material(&texture, nullptr, nullptr);
        spectrum = pb::RGBAlbedoSpectrum(*pb::RGBColorSpace::sRGB, pb::RGB(c.x,c.y,c.z));
        return &material;
    }
};
static Colors colors;
} // namespace moana::ridge
