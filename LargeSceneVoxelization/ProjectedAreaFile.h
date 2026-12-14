#pragma once
#include "VisibilityMaskFile.h"
#include <array>
#include <cmath>

// Optional VPA1 companion. Payload order is the same as the compact .vmat.
// Both the baker and Falcor use this header, without any vector math types.
namespace ProjectedAreaFile {
using Record = std::array<float, 16>;
struct Header {
    uint32_t magic = 0x31415056u; // VPA1
    uint32_t version = 1, recordBytes = sizeof(Record), count = 0;
    uint64_t voxelBytes = 0, voxelHash = 0;
};
static_assert(sizeof(Header) == 32 && sizeof(Record) == 64);

inline void validate(const Record& area) {
    for (float x : area)
        if (!std::isfinite(x) || x < 0) throw std::runtime_error("Invalid total projected area in VPA1.");
}

inline void write(const std::string& path, const std::vector<Record>& areas, VisibilityMaskFile::Fingerprint voxel) {
    if (areas.size() > UINT32_MAX) throw std::runtime_error("Too many total projected area records.");
    Header header;
    header.count = uint32_t(areas.size());
    header.voxelBytes = voxel.bytes;
    header.voxelHash = voxel.hash;
    for (const auto& area : areas) validate(area);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&header), sizeof(header));
    if (!areas.empty()) out.write(reinterpret_cast<const char*>(areas.data()), std::streamsize(areas.size()*sizeof(Record)));
    out.close();
    if (!out) throw std::runtime_error("Cannot write projected areas: " + path);
}

class Reader {
    std::ifstream in;
    Header header;
public:
    Reader(const std::string& path, uint32_t expected, VisibilityMaskFile::Fingerprint voxel)
        : in(path, std::ios::binary) {
        if (!in.read(reinterpret_cast<char*>(&header), sizeof(header)) ||
            header.magic != Header{}.magic || header.version != 1 || header.recordBytes != sizeof(Record) ||
            header.count != expected || header.voxelBytes != voxel.bytes || header.voxelHash != voxel.hash ||
            std::filesystem::file_size(path) != sizeof(Header) + uint64_t(expected)*sizeof(Record))
            throw std::runtime_error("Missing, incompatible or mismatched projected areas: " + path);
    }
    void read(uint32_t base, uint32_t count, Record* dst) {
        if (base > header.count || count > header.count - base) throw std::out_of_range("VPA1 payload range");
        in.seekg(std::streamoff(sizeof(Header) + uint64_t(base)*sizeof(Record)));
        if (!in.read(reinterpret_cast<char*>(dst), std::streamsize(count)*sizeof(Record)))
            throw std::runtime_error("Incomplete VPA1 payload.");
        for (uint32_t i = 0; i < count; ++i) validate(dst[i]);
    }
};
}
