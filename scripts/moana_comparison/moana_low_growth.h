#pragma once

// The native Mountain B file contains five million independent cubic B-splines.
// Parse the known layout directly into one Embree geometry. This avoids building
// millions of shape/material objects or expanding the tubes into triangles.
#include <embree3/rtcore.h>
#include <pbrt/materials.h>
#include <pbrt/shapes.h>
#include <pbrt/textures.h>
#include <pbrt/util/colorspace.h>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string_view>
#include <vector>

namespace moana::growth {
namespace pb = pbrt;
static unsigned id = RTC_INVALID_GEOMETRY_ID;
static pb::Material material;

struct Source {
    std::string_view text;

    void skip() {
        auto pos = text.find_first_not_of(" \t\r\n");
        text.remove_prefix(pos == text.npos ? text.size() : pos);
    }

    bool eat(std::string_view token) {
        skip();
        if (text.substr(0, token.size()) != token) return false;
        text.remove_prefix(token.size());
        return true;
    }

    void require(std::string_view token) {
        if (!eat(token)) throw std::runtime_error("Expected xgLowGrowth token " + std::string(token));
    }

    float number() {
        skip();
        float result;
        auto end = std::from_chars(text.data(), text.data() + text.size(), result);
        if (end.ec != std::errc{} || !std::isfinite(result))
            throw std::runtime_error("Invalid xgLowGrowth control point or width");
        text.remove_prefix(end.ptr - text.data());
        return result;
    }
};

static void attach(RTCDevice device, RTCScene scene, const std::filesystem::path &path) {
    constexpr unsigned curves = 5183086;
    constexpr unsigned controls = 7, segments = controls - 3;
    struct Control { float x, y, z, radius; };
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() <= 0) throw std::runtime_error("Cannot read " + path.string());
    std::vector<char> bytes(static_cast<size_t>(in.tellg()));
    in.seekg(0);
    if (!in.read(bytes.data(), bytes.size())) throw std::runtime_error("Incomplete " + path.string());
    Source src{std::string_view(bytes.data(), bytes.size())};
    while (src.eat("#")) {
        const auto end = src.text.find('\n');
        if (end == src.text.npos) throw std::runtime_error("Incomplete xgLowGrowth header");
        src.text.remove_prefix(end + 1);
    }
    src.require("AttributeBegin");
    src.require("NamedMaterial");
    src.require("\"loGrowth\"");

    auto geo = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_ROUND_BSPLINE_CURVE);
    auto *points = static_cast<Control *>(rtcSetNewGeometryBuffer(
        geo, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT4, sizeof(Control), curves * controls));
    auto *indices = static_cast<unsigned *>(rtcSetNewGeometryBuffer(
        geo, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT, sizeof(unsigned), curves * segments));
    if (!points || !indices) throw std::runtime_error("Could not allocate xgLowGrowth buffers");
    for (unsigned i = 0; i < curves; ++i) {
        src.require("Shape \"curve\"");
        src.require("\"string type\" [ \"cylinder\" ]");
        src.require("\"string basis\" [ \"bspline\" ]");
        src.require("\"integer degree\" [ 3 ]");
        src.require("\"point3 P\" [");
        Control *p = points + i * controls;
        for (unsigned j = 0; j < controls; ++j)
            p[j] = {src.number(), src.number(), src.number(), 0.f};
        src.require("]");
        src.require("\"float width0\" [");
        const float w0 = src.number();
        src.require("]");
        src.require("\"float width1\" [");
        const float w1 = src.number();
        src.require("]");
        if (w0 != 12.f || w1 != 12.f) throw std::runtime_error("Unexpected xgLowGrowth width");
        for (unsigned j = 0; j < controls; ++j) p[j].radius = 0.5f * w0;
        for (unsigned j = 0; j < segments; ++j) indices[i * segments + j] = i * controls + j;
    }
    src.require("AttributeEnd");
    src.skip();
    if (!src.text.empty()) throw std::runtime_error("Unexpected trailing xgLowGrowth shapes");
    rtcCommitGeometry(geo);
    id = rtcAttachGeometry(scene, geo);
    rtcReleaseGeometry(geo);
    if (id == RTC_INVALID_GEOMETRY_ID) throw std::runtime_error("Cannot attach xgLowGrowth");

    // ridge_reference.py verifies this reflectance against materials.pbrt.
    auto spectrum = new pb::RGBAlbedoSpectrum(*pb::RGBColorSpace::sRGB, pb::RGB(.13f, .25f, .07f));
    material = new pb::DiffuseMaterial(new pb::SpectrumConstantTexture(spectrum), nullptr, nullptr);
    std::cout << "xgLowGrowth curves " << curves << " segments " << curves * segments << std::endl;
}

static pb::ShapeIntersection interact(const pb::Ray &r, const RTCRayHit &hit) {
    const auto &h = hit.hit;
    const float t = hit.ray.tfar;
    const auto n = pb::Normalize(pb::Vector3f(h.Ng_x, h.Ng_y, h.Ng_z));
    // The uniform diffuse BSDF only needs an orthonormal tangent frame.
    pb::Vector3f s, v;
    pb::CoordinateSystem(n, &s, &v);
    const auto err = pb::gamma(7) * (pb::Abs(pb::Vector3f(r.o)) + pb::Abs(t * r.d));
    pb::SurfaceInteraction si(pb::Point3fi(r(t), err), {h.u, h.v}, -r.d, s, v,
                              {}, {}, r.time, false);
    si.SetIntersectionProperties(material, nullptr, nullptr, r.medium);
    return {si, t};
}
} // namespace moana::growth
