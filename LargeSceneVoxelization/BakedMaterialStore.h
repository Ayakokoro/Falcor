#pragma once

#include "VisibleMaterialFile.h"
#include <algorithm>
#include <bit>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

// The CPU and Slang fits produce eight source slots per node. Retain only the
// active ones while other workers finish the bake. Each worker appends to its
// own page. The directory is indexed by payload ID, independent of bake order.
class BakedMaterialStore {
    using Lobe = VisibleMaterialFile::Lobe;
    using View = VisibleMaterialFile::LobeView;

public:
    void reset(size_t count) {
        mPages.clear();
        mRecords.assign(count, View{UINT32_MAX, 0, nullptr});
    }
    size_t size() const { return mRecords.size(); }
    const View& operator[](size_t index) const { return mRecords[index]; }

    class Writer {
    public:
        explicit Writer(BakedMaterialStore& store) : mStore(store) {}
        Writer(const Writer&) = delete;
        Writer& operator=(const Writer&) = delete;
        Writer(Writer&&) = default;

        void set(uint32_t index, const VisibleMaterialFile::Data& material) {
            if (!material.baked)
                throw std::runtime_error("Missing baked visible material.");
            const uint32_t mask = material.sourceLobes();
            const size_t count = std::popcount(mask);
            if (count > mFree.size()) {
                mFree = mStore.allocatePage(mNextPageSize);
                mNextPageSize = std::min(mNextPageSize * 2, size_t(4096));
            }
            Lobe* first = count ? mFree.data() : nullptr;
            size_t n = 0;
            for (uint32_t bits = mask; bits; bits &= bits - 1)
                first[n++] = material.lobes[std::countr_zero(bits)];
            mFree = mFree.subspan(count);
            mStore.mRecords.at(index) = {mask, material.area, first};
        }

    private:
        BakedMaterialStore& mStore;
        std::span<Lobe> mFree;
        size_t mNextPageSize = 64;
    };

    struct Destination {
        Writer& writer;
        uint32_t index;
        void set(const VisibleMaterialFile::Data& material) const { writer.set(index, material); }
    };

private:
    std::span<Lobe> allocatePage(size_t count) {
        auto page = std::make_unique<Lobe[]>(count);
        std::span<Lobe> slots(page.get(), count);
        std::lock_guard lock(mPageMutex);
        mPages.push_back(std::move(page));
        return slots;
    }

    std::mutex mPageMutex;
    std::vector<std::unique_ptr<Lobe[]>> mPages;
    std::vector<View> mRecords;
};
