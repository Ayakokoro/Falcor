#pragma once
#include "VisibilityMaskFile.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

// Math-library independent records shared by the baker, inspector and renderer.
namespace VisibleMaterialFile {
constexpr uint32_t LobeCount = 8;
constexpr uint32_t MirrorNormalSpread = 1u;
struct Lobe {
    float weight = 0;
    float normal[3]{};
    float rough = 0;
    float diffuse[3]{};
    float specular[3]{};
    // Tagged VMT2: a negative value stores the effective perceptual mirror
    // roughness. The underlying material roughness is exactly zero.
    float materialRoughness() const { return std::max(rough, 0.0f); }
    float specularRoughness() const { return std::abs(rough); }
};
struct Data {
    Lobe lobes[LobeCount];
    float area = 0;
    uint32_t baked = 0; // Dense v2 files also have zero records for unbaked levels.
    uint32_t sourceLobes() const {
        uint32_t bits = 0;
        for (uint32_t i = 0; i < LobeCount; ++i) {
            const auto& l = lobes[i];
            if (l.weight > 0 && (l.normal[0]*l.normal[0] + l.normal[1]*l.normal[1] + l.normal[2]*l.normal[2]) > 0)
                bits |= 1u << i;
        }
        return bits;
    }
};
static_assert(sizeof(Lobe) == 44 && sizeof(Data) == 360);
static_assert(offsetof(Data, area) == 352 && std::is_trivially_copyable_v<Data>);

using MirrorWidths = std::array<float, LobeCount>;

inline void applyMirrorWidths(Data& material, const MirrorWidths& widths) {
    for (uint32_t k = 0; k < LobeCount; ++k) {
        auto& lobe = material.lobes[k];
        if (lobe.weight > 0 && lobe.rough == 0 && widths[k] > 0.01f)
            lobe.rough = -widths[k];
    }
}

// VMT2 stores one directory entry per baked voxel and one pool entry per
// positive-weight lobe. The pool follows the directory in ascending source-bit order.
struct PackedRecord {
    uint32_t firstLobe;
    uint32_t sourceMask;
    float area;

    uint32_t lobeCount() const {
        uint32_t count = 0;
        for (uint32_t bits = sourceMask; bits; bits &= bits - 1) ++count;
        return count;
    }
};
static_assert(sizeof(PackedRecord) == 12 && offsetof(PackedRecord, area) == 8);

struct PackedData {
    std::vector<PackedRecord> records; // firstLobe is relative to this chunk's lobes
    std::vector<Lobe> lobes;
};

using Fingerprint = VisibilityMaskFile::Fingerprint;
inline Fingerprint fingerprint(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot fingerprint: " + path);
    Fingerprint result;
    std::array<char, 65536> bytes;
    while (in) {
        in.read(bytes.data(), bytes.size());
        result.append(bytes.data(), size_t(in.gcount()));
    }
    if (!in.eof()) throw std::runtime_error("Cannot finish fingerprint: " + path);
    return result;
}

struct Header {
    uint32_t magic = 0x32544d56u; // VMT2
    uint32_t version = 2;
    uint32_t headerBytes = 80;
    uint32_t recordBytes = sizeof(PackedRecord);
    uint32_t nodeCount = 0;
    uint32_t lobeCount = LobeCount;
    uint32_t maxDepth = 0;
    uint32_t lodLevels = 0; // Contiguous independently baked levels, starting at leaves.
    uint64_t voxelBytes = 0;
    uint64_t voxelHash = 0;
    uint64_t maskBytes = 0; // Zero means no associated mask (ignore stale .vbm).
    uint64_t maskHash = 0;
    uint32_t reserved[4]{};
};
static_assert(sizeof(Header) == 80 && offsetof(Header, voxelBytes) == 32);

inline bool finite(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

inline void validate(const Lobe& l, bool mirrorSpread = false) {
    if (!finite(l.weight) || l.weight < 0 || !finite(l.rough) || l.rough < (mirrorSpread ? -1.f : 0.f) || l.rough > 1)
        throw std::runtime_error("Invalid visible-material lobe.");
    for (uint32_t j = 0; j < 3; ++j)
        if (!finite(l.normal[j]) || !finite(l.diffuse[j]) || !finite(l.specular[j]))
            throw std::runtime_error("Non-finite visible material.");
    const double norm2 = double(l.normal[0])*l.normal[0] + double(l.normal[1])*l.normal[1] + double(l.normal[2])*l.normal[2];
    if (l.weight > 0 && (norm2 < 0.99 || norm2 > 1.01))
        throw std::runtime_error("Visible-material normal is not normalized.");
}

inline void validate(const Data& record, bool mirrorSpread = false) {
    if (record.baked > 1 || !finite(record.area) || record.area < 0)
        throw std::runtime_error("Invalid visible-material record.");
    for (const auto& l : record.lobes) validate(l, mirrorSpread);
    if (!record.baked && (record.area != 0 || record.sourceLobes() != 0))
        throw std::runtime_error("Unbaked node contains visible material.");
}

inline void validateActive(const Lobe& lobe, bool mirrorSpread = false) {
    validate(lobe, mirrorSpread);
    if (lobe.weight == 0) throw std::runtime_error("Inactive lobe in VMT2 pool.");
}

inline void appendLobes(std::vector<Lobe>& lobes, const Data& data, uint32_t sourceMask) {
    for (uint32_t i = 0; i < LobeCount; ++i)
        if (sourceMask & (1u << i)) lobes.push_back(data.lobes[i]);
}

struct LobeView {
    uint32_t sourceMask;
    float area;
    const Lobe* lobes; // lobeCount(sourceMask) contiguous elements, in ascending source order
};

template<typename GetRecord>
inline uint64_t writePacked(const std::string& path, size_t count, GetRecord getRecord,
                            uint32_t maxDepth, uint32_t lodLevels, const Fingerprint& voxel,
                            const Fingerprint* masks = nullptr, bool mirrorSpread = false) {
    VisibilityMaskFile::requireLittleEndian();
    if (count > UINT32_MAX || lodLevels > maxDepth)
        throw std::runtime_error("Invalid visible-material dimensions.");
    Header h;
    h.nodeCount = uint32_t(count); h.maxDepth = maxDepth; h.lodLevels = lodLevels;
    h.voxelBytes = voxel.bytes; h.voxelHash = voxel.hash;
    if (masks) { h.maskBytes = masks->bytes; h.maskHash = masks->hash; }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Cannot open visible-material output: " + path);
    out.write(reinterpret_cast<const char*>(&h), sizeof(h));
    constexpr size_t chunkSize = 4096;
    std::vector<PackedRecord> directory;
    directory.reserve(chunkSize);
    std::vector<Lobe> pool;
    pool.reserve(chunkSize * LobeCount);
    const uint64_t poolStart = sizeof(Header) + uint64_t(count) * sizeof(PackedRecord);
    uint64_t lobeCount = 0;
    for (size_t first = 0; first < count; first += chunkSize) {
        directory.clear();
        pool.clear();
        const uint64_t firstLobe = lobeCount;
        const size_t end = std::min(first + chunkSize, count);
        for (size_t i = first; i < end; ++i) {
            const LobeView data = getRecord(i);
            if (data.sourceMask >= (1u << LobeCount) || !finite(data.area) || data.area < 0 ||
                (data.sourceMask && !data.lobes))
                throw std::runtime_error("Invalid VMT2 material view.");
            const PackedRecord entry{uint32_t(lobeCount), data.sourceMask, data.area};
            const uint32_t active = entry.lobeCount();
            lobeCount += active;
            if (lobeCount > UINT32_MAX) throw std::runtime_error("Visible-material lobe pool exceeds 32-bit offsets.");
            directory.push_back(entry);
            for (uint32_t j = 0; j < active; ++j) {
                validateActive(data.lobes[j], mirrorSpread);
                if (data.lobes[j].rough < 0.f) h.reserved[0] |= MirrorNormalSpread;
                pool.push_back(data.lobes[j]);
            }
        }
        out.seekp(sizeof(Header) + uint64_t(first) * sizeof(PackedRecord));
        out.write(reinterpret_cast<const char*>(directory.data()), std::streamsize(directory.size() * sizeof(PackedRecord)));
        if (!pool.empty()) {
            out.seekp(poolStart + firstLobe * sizeof(Lobe));
            out.write(reinterpret_cast<const char*>(pool.data()), std::streamsize(pool.size() * sizeof(Lobe)));
        }
        if (!out) throw std::runtime_error("Cannot write visible materials: " + path);
    }
    // Feature bits describe the payload, so unmodified bakes retain the
    // original bytes and can still be opened by an older reader.
    if (h.reserved[0]) {
        out.seekp(offsetof(Header, reserved));
        out.write(reinterpret_cast<const char*>(&h.reserved[0]), sizeof(h.reserved[0]));
    }
    out.close();
    if (!out) throw std::runtime_error("Cannot complete visible-material output: " + path);
    return lobeCount;
}

inline void write(const std::string& path, const std::vector<Data>& records,
                  uint32_t maxDepth, uint32_t lodLevels, const Fingerprint& voxel,
                  const Fingerprint* masks = nullptr, bool mirrorSpread = false) {
    std::vector<Lobe> active;
    active.reserve(LobeCount);
    writePacked(path, records.size(), [&](size_t i) {
        const auto& data = records[i];
        validate(data, mirrorSpread);
        if (!data.baked) throw std::runtime_error("VMT2 requires baked visible material for every stored voxel.");
        const uint32_t mask = data.sourceLobes();
        active.clear();
        appendLobes(active, data, mask);
        return LobeView{mask, data.area, active.data()};
    }, maxDepth, lodLevels, voxel, masks, mirrorSpread);
}

// Validate identity and layout before allocating. Chunks are read directly into
// upload scratch, so the renderer does not retain another full scene in RAM.
class Reader {
public:
    Header header;
    Reader(const std::string& path, uint32_t depth, const Fingerprint& voxel)
        : stream(path, std::ios::binary) {
        VisibilityMaskFile::requireLittleEndian();
        if (!stream.read(reinterpret_cast<char*>(&header), sizeof(header)))
            throw std::runtime_error("Cannot read visible-material header: " + path);
        const Header& h = header;
        const bool legacy = h.magic == 0x31544d56u && h.version == 1 && h.recordBytes == sizeof(Data);
        const bool packed = h.magic == 0x32544d56u && h.version == 2 && h.recordBytes == sizeof(PackedRecord);
        if ((!legacy && !packed) || h.headerBytes != sizeof(Header) || h.lobeCount != LobeCount ||
            h.maxDepth != depth || h.lodLevels > depth ||
            (h.reserved[0] & ~(packed ? MirrorNormalSpread : 0u)) || h.reserved[1] || h.reserved[2] || h.reserved[3])
            throw std::runtime_error("Unsupported visible-material layout.");
        if (h.voxelBytes != voxel.bytes || h.voxelHash != voxel.hash)
            throw std::runtime_error("Visible material does not match the voxel file.");
        const uint64_t bytes = std::filesystem::file_size(path);
        poolStart = sizeof(Header) + uint64_t(h.nodeCount) * h.recordBytes;
        if (legacy) {
            if (bytes != poolStart) throw std::runtime_error("Truncated or oversized VMT1 file.");
        } else {
            if (bytes < poolStart || (bytes - poolStart) % sizeof(Lobe) != 0)
                throw std::runtime_error("Truncated or oversized VMT2 file.");
            poolCount = (bytes - poolStart) / sizeof(Lobe);
            if (poolCount > UINT32_MAX || poolCount > uint64_t(h.nodeCount) * LobeCount)
                throw std::runtime_error("Invalid VMT2 pool size.");
            // Every directory entry must begin where its predecessor ends.
            // Validate up front so partial and random reads cannot alias another voxel.
            uint64_t expected = 0;
            for (uint32_t first = 0; first < h.nodeCount;) {
                const uint32_t count = std::min(4096u, h.nodeCount - first);
                for (const auto& entry : readDirectory(first, count)) expected = checkedEnd(entry, expected);
                first += count;
            }
            if (expected != poolCount) throw std::runtime_error("VMT2 directory does not cover its lobe pool.");
        }
    }
    Reader(const std::string& path, uint32_t nodes, uint32_t depth, const Fingerprint& voxel)
        : Reader(path, depth, voxel) {
        if (header.nodeCount != nodes) throw std::runtime_error("Mismatched visible-material record count.");
    }
    uint64_t packedLobeCount() {
        if (header.version == 2) return poolCount;
        uint64_t total = 0;
        for (uint32_t first = 0; first < header.nodeCount;) {
            const uint32_t count = std::min(4096u, header.nodeCount - first);
            for (const auto& data : readLegacy(first, count))
                total += PackedRecord{0, data.sourceLobes(), data.area}.lobeCount();
            first += count;
        }
        return total;
    }
    PackedData readPacked(uint32_t first, uint32_t count) {
        checkRange(first, count);
        PackedData out;
        if (count == 0) return out;
        if (header.version == 1) {
            out.records.reserve(count);
            for (const auto& data : readLegacy(first, count)) {
                if (!data.baked) throw std::runtime_error("Missing visible material for a rendered VMT1 voxel.");
                const uint32_t mask = data.sourceLobes();
                out.records.push_back({uint32_t(out.lobes.size()), mask, data.area});
                appendLobes(out.lobes, data, mask);
                if (out.lobes.size() > UINT32_MAX) throw std::runtime_error("Visible-material chunk exceeds 32-bit offsets.");
            }
        } else {
            out.records = readDirectory(first, count);
            const uint32_t start = out.records.front().firstLobe;
            uint64_t end = start;
            for (auto& entry : out.records) {
                end = checkedEnd(entry, end);
                entry.firstLobe -= start;
            }
            out.lobes = readRange<Lobe>(poolStart + uint64_t(start) * sizeof(Lobe), size_t(end - start));
            for (const auto& lobe : out.lobes) validateActive(lobe, (header.reserved[0] & MirrorNormalSpread) != 0);
        }
        return out;
    }
    std::vector<Data> read(uint32_t first, uint32_t count) {
        checkRange(first, count);
        if (header.version == 1) return readLegacy(first, count);
        const PackedData packed = readPacked(first, count);
        std::vector<Data> out(count);
        for (uint32_t i = 0; i < count; ++i) {
            const auto& entry = packed.records[i];
            out[i].area = entry.area;
            out[i].baked = 1;
            uint32_t index = entry.firstLobe;
            for (uint32_t slot = 0; slot < LobeCount; ++slot)
                if (entry.sourceMask & (1u << slot)) out[i].lobes[slot] = packed.lobes[index++];
        }
        return out;
    }
    void validateMasks(const std::string& path) const {
        if (!header.maskBytes) throw std::runtime_error("This material bake has no visibility masks.");
        const auto actual = fingerprint(path);
        if (actual.bytes != header.maskBytes || actual.hash != header.maskHash)
            throw std::runtime_error("Visibility mask does not match the visible material bake.");
    }
private:
    std::ifstream stream;
    uint64_t poolStart = 0;
    uint64_t poolCount = 0;

    uint64_t checkedEnd(const PackedRecord& entry, uint64_t expected) const {
        if (entry.firstLobe != expected || entry.sourceMask >= (1u << LobeCount) ||
            !finite(entry.area) || entry.area < 0)
            throw std::runtime_error("Invalid VMT2 directory entry.");
        const uint64_t end = expected + entry.lobeCount();
        if (end > poolCount) throw std::runtime_error("VMT2 lobe range exceeds the pool.");
        return end;
    }
    void checkRange(uint32_t first, uint32_t count) const {
        if (uint64_t(first) + count > header.nodeCount) throw std::runtime_error("Visible-material read out of range.");
    }
    template<typename T>
    std::vector<T> readRange(uint64_t offset, size_t count) {
        std::vector<T> result(count);
        if (count) {
            stream.seekg(offset);
            if (!stream.read(reinterpret_cast<char*>(result.data()), std::streamsize(count * sizeof(T))))
                throw std::runtime_error("Cannot read visible materials.");
        }
        return result;
    }
    std::vector<PackedRecord> readDirectory(uint32_t first, uint32_t count) {
        return readRange<PackedRecord>(sizeof(Header) + uint64_t(first) * sizeof(PackedRecord), count);
    }
    std::vector<Data> readLegacy(uint32_t first, uint32_t count) {
        auto records = readRange<Data>(sizeof(Header) + uint64_t(first) * sizeof(Data), count);
        for (const auto& record : records) validate(record);
        return records;
    }
};
} // namespace VisibleMaterialFile
