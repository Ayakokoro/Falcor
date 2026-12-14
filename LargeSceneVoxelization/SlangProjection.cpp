#include "SlangProjection.h"
#include "VisibleMaterialFile.h"

#include <slang-gfx.h>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {
using Slang::ComPtr;
using gfx::ResourceState;

void check(SlangResult result, const char* operation, const ComPtr<slang::IBlob>& diagnostics = {}) {
    if (SLANG_SUCCEEDED(result)) return;
    std::ostringstream message;
    message << "Slang bake: " << operation << " failed (0x" << std::hex << uint32_t(result) << ')';
    if (diagnostics && diagnostics->getBufferSize())
        message << "\n" << static_cast<const char*>(diagnostics->getBufferPointer());
    throw std::runtime_error(message.str());
}

std::filesystem::path defaultShaderPath() {
#ifdef _WIN32
    std::wstring executable(256, L'\0');
    for (;;) {
        const DWORD size = GetModuleFileNameW(nullptr, executable.data(), static_cast<DWORD>(executable.size()));
        if (size == 0) throw std::system_error(GetLastError(), std::system_category(), "GetModuleFileNameW");
        if (size < executable.size()) {
            executable.resize(size);
            break;
        }
        executable.resize(executable.size() * 2);
    }
#else
    const auto executable = std::filesystem::read_symlink("/proc/self/exe");
#endif
    return std::filesystem::path(executable).parent_path() / "shaders" / "PrimitiveProjection.cs.slang";
}

ComPtr<gfx::IPipelineState> loadPipeline(gfx::IDevice* device, const std::filesystem::path& shaderPath,
                                         const char* moduleName, const char* entryName = "main") {
    std::ifstream file(shaderPath, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open Slang bake shader: " + shaderPath.string());
    std::ostringstream source;
    // The raster and fit entry points share a module and a depth buffer stride.
    if (std::strcmp(moduleName, "lsv_visible_material") == 0 || std::strcmp(entryName, "bakeMask") == 0) {
        source << "#define LSV_MASK_RESOLUTION " << VisibilityMask::Resolution << "\n";
        if constexpr (VisibilityMask::SelectionOffset != 0) source << "#define LSV_MASK_PAIRED 1\n";
    }
    if (std::strcmp(entryName, "bakeMask") == 0)
        source << "#define LSV_MASK_SAMPLES " << VisibilityMask::SampleCount << "\n";
    source << file.rdbuf();
    ComPtr<slang::ISession> session;
    check(device->getSlangSession(session.writeRef()), "get compiler session");
    ComPtr<slang::IBlob> diagnostics;
    auto* module = session->loadModuleFromSourceString(moduleName, shaderPath.string().c_str(),
                                                       source.str().c_str(), diagnostics.writeRef());
    if (!module) check(SLANG_FAIL, "compile bake shader", diagnostics);

    ComPtr<slang::IEntryPoint> entry;
    check(module->findAndCheckEntryPoint(entryName, SLANG_STAGE_COMPUTE, entry.writeRef(), diagnostics.writeRef()),
          "find compute entry point", diagnostics);
    slang::IComponentType* components[] = {module, entry};
    ComPtr<slang::IComponentType> composite;
    check(session->createCompositeComponentType(components, 2, composite.writeRef(), diagnostics.writeRef()),
          "compose bake shader", diagnostics);
    gfx::IShaderProgram::Desc programDesc{};
    programDesc.slangGlobalScope = composite;
    ComPtr<gfx::IShaderProgram> program;
    check(device->createProgram(programDesc, program.writeRef(), diagnostics.writeRef()), "create GPU program", diagnostics);
    gfx::ComputePipelineStateDesc pipelineDesc{};
    pipelineDesc.program = program;
    ComPtr<gfx::IPipelineState> pipeline;
    check(device->createComputePipelineState(pipelineDesc, pipeline.writeRef()), "create compute pipeline");
    return pipeline;
}

ComPtr<gfx::IBufferResource> makeBuffer(gfx::IDevice* device, size_t bytes, size_t stride,
                                        gfx::MemoryType memory, ResourceState initial, gfx::ResourceStateSet allowed) {
    gfx::IBufferResource::Desc desc{};
    desc.type = gfx::IResource::Type::Buffer;
    desc.sizeInBytes = bytes;
    desc.elementSize = stride;
    desc.memoryType = memory;
    desc.defaultState = initial;
    desc.allowedStates = allowed;
    ComPtr<gfx::IBufferResource> buffer;
    check(device->createBufferResource(desc, nullptr, buffer.writeRef()), "allocate batch buffer");
    return buffer;
}

ComPtr<gfx::IResourceView> makeView(gfx::IDevice* device, gfx::IBufferResource* buffer, gfx::IResourceView::Type type) {
    gfx::IResourceView::Desc desc{};
    desc.type = type;
    desc.format = gfx::Format::Unknown;
    desc.bufferRange.size = buffer->getDesc()->sizeInBytes;
    ComPtr<gfx::IResourceView> view;
    check(device->createBufferView(buffer, nullptr, desc, view.writeRef()), "create structured buffer view");
    return view;
}

gfx::ShaderOffset field(gfx::IShaderObject* parent, const char* name) {
    const auto layout = parent->getElementTypeLayout();
    const SlangInt index = layout->findFieldIndexByName(name);
    if (index < 0) throw std::runtime_error(std::string("Unknown Slang shader parameter: ") + name);
    gfx::ShaderOffset offset{};
    offset.uniformOffset = layout->getFieldByIndex(static_cast<unsigned int>(index))->getOffset();
    offset.bindingRangeIndex = static_cast<gfx::GfxIndex>(layout->getFieldBindingRangeOffset(index));
    return offset;
}

struct BatchInput {
    ComPtr<gfx::IBufferResource> upload, buffer;
    ComPtr<gfx::IResourceView> view;
};

BatchInput makeInput(gfx::IDevice* device, size_t count, size_t stride) {
    BatchInput input;
    input.upload = makeBuffer(device, count * stride, 0, gfx::MemoryType::Upload,
                              ResourceState::CopySource, ResourceState::CopySource);
    input.buffer = makeBuffer(device, count * stride, stride, gfx::MemoryType::DeviceLocal,
                              ResourceState::CopyDestination, {ResourceState::CopyDestination, ResourceState::ShaderResource});
    input.view = makeView(device, input.buffer, gfx::IResourceView::Type::ShaderResource);
    return input;
}

struct InputBinding {
    const char* name;
    const BatchInput& input;
    std::span<const std::byte> bytes;
};

void uploadInputs(gfx::ICommandBuffer* commands, std::initializer_list<InputBinding> inputs) {
    auto* copy = commands->encodeResourceCommands();
    for (const auto& binding : inputs) {
        const auto& input = binding.input;
        if (!binding.bytes.empty()) {
            void* mapped = nullptr;
            gfx::MemoryRange empty{0, 0}, range{0, binding.bytes.size()};
            check(input.upload->map(&empty, &mapped), "map upload buffer");
            std::memcpy(mapped, binding.bytes.data(), binding.bytes.size());
            check(input.upload->unmap(&range), "unmap upload buffer");
            copy->copyBuffer(input.buffer, 0, input.upload, 0, binding.bytes.size());
        }
        copy->bufferBarrier(input.buffer, ResourceState::CopyDestination, ResourceState::ShaderResource);
    }
    copy->endEncoding();
}

void recycleInputs(gfx::IResourceCommandEncoder* copy, std::initializer_list<InputBinding> inputs) {
    for (const auto& binding : inputs)
        copy->bufferBarrier(binding.input.buffer, ResourceState::ShaderResource, ResourceState::CopyDestination);
}

struct WorkingBuffer {
    ComPtr<gfx::IBufferResource> buffer;
    ComPtr<gfx::IResourceView> view;
};

WorkingBuffer makeWorkingBuffer(gfx::IDevice* device, size_t count, size_t stride) {
    WorkingBuffer result;
    result.buffer = makeBuffer(device, count * stride, stride, gfx::MemoryType::DeviceLocal,
                               ResourceState::UnorderedAccess, {ResourceState::UnorderedAccess, ResourceState::CopySource});
    result.view = makeView(device, result.buffer, gfx::IResourceView::Type::UnorderedAccess);
    return result;
}

struct BatchOutput {
    WorkingBuffer gpu;
    ComPtr<gfx::IBufferResource> readback;
};

BatchOutput makeBatchOutput(gfx::IDevice* device, size_t count, size_t stride) {
    return {makeWorkingBuffer(device, count, stride),
            makeBuffer(device, count * stride, 0, gfx::MemoryType::ReadBack,
                       ResourceState::CopyDestination, ResourceState::CopyDestination)};
}

using ViewBinding = std::pair<const char*, gfx::IResourceView*>;

void dispatchVisibleKernel(gfx::ICommandBuffer* commands, gfx::IPipelineState* pipeline,
                           uint32_t nodeBase, uint32_t x, uint32_t y, uint32_t z, std::initializer_list<ViewBinding> bindings) {
    auto* compute = commands->encodeComputeCommands();
    gfx::IShaderObject* root = nullptr;
    check(compute->bindPipeline(pipeline, &root), "bind visible bake pipeline");
    for (const auto& [name, view] : bindings)
        check(root->setResource(field(root, name), view), "bind visible bake buffer");
    ComPtr<gfx::IShaderObject> params;
    check(root->getObject(field(root, "params"), params.writeRef()), "bind visible bake parameters");
    check(params->setData(field(params, "nodeBase"), &nodeBase, sizeof(nodeBase)), "bind visible window offset");
    check(compute->dispatchCompute(x, y, z), "dispatch visible bake kernel");
    compute->endEncoding();
}

void uavBarrier(gfx::ICommandBuffer* commands, std::initializer_list<gfx::IBufferResource*> buffers) {
    auto* copy = commands->encodeResourceCommands();
    for (auto* buffer : buffers)
        copy->bufferBarrier(buffer, ResourceState::UnorderedAccess, ResourceState::UnorderedAccess);
    copy->endEncoding();
}

void copyResult(gfx::IResourceCommandEncoder* copy, gfx::IBufferResource* readback, size_t offset,
                gfx::IBufferResource* output, size_t bytes) {
    copy->bufferBarrier(output, ResourceState::UnorderedAccess, ResourceState::CopySource);
    copy->copyBuffer(readback, offset, output, 0, bytes);
    copy->bufferBarrier(output, ResourceState::CopySource, ResourceState::UnorderedAccess);
}

struct MaskRecord {
    VisibilityMask::Data mask;
    SlangMaskStats stats;
};
static_assert(sizeof(MaskRecord) == (VisibilityMask::WordsPerRecord + 4) * sizeof(uint32_t));
} // namespace

struct SlangProjection::Impl {
    ComPtr<gfx::IDevice> device;
    ComPtr<gfx::ICommandQueue> queue;
    ComPtr<gfx::ITransientResourceHeap> heap;
    ComPtr<gfx::IPipelineState> clipPipeline, primitivePipeline, polygonPipeline;
    BatchInput clipTriangles, clipCells;
    BatchOutput clipResults;
    BatchInput nodes, ranges, polygons;
    BatchOutput coefficients;
    std::filesystem::path primitiveShaderPath;
    uint32_t sampleFrequency;
    ComPtr<gfx::IPipelineState> rasterMaterial, fitMaterial, rasterMask, bakeMask;
    BatchInput visibleNodes, visibleSurfaces;
    WorkingBuffer depthOwners, materialWords, maskCdf, maskWords;
    ComPtr<gfx::IBufferResource> visibleReadback;

    Impl(uint32_t frequency, const std::filesystem::path& shaderPath)
        : primitiveShaderPath(shaderPath), sampleFrequency(frequency) {
        gfx::IDevice::Desc desc{};
#ifdef _WIN32
        desc.deviceType = gfx::DeviceType::DirectX12;
#else
        desc.deviceType = gfx::DeviceType::Vulkan;
#endif
        check(gfx::gfxCreateDevice(&desc, device.writeRef()), "create GPU device");
        gfx::ICommandQueue::Desc queueDesc{gfx::ICommandQueue::QueueType::Graphics};
        check(device->createCommandQueue(queueDesc, queue.writeRef()), "create compute queue");
        gfx::ITransientResourceHeap::Desc heapDesc{};
        // Four dispatches per visibility window, each with a D3D12-aligned constant block.
        constexpr uint32_t maxDispatches = 4 * ((batchCapacity + visibleWindowCapacity - 1) / visibleWindowCapacity);
        heapDesc.constantBufferSize = maxDispatches * 256;
        heapDesc.constantBufferDescriptorCount = maxDispatches;
        heapDesc.uavDescriptorCount = maxDispatches * 4;
        heapDesc.srvDescriptorCount = maxDispatches * 3;
        check(device->createTransientResourceHeap(heapDesc, heap.writeRef()), "create command heap");

        const auto& info = device->getDeviceInfo();
        std::cout << "[Slang device] " << info.apiName << " / " << info.adapterName
                  << ", batch capacity " << batchCapacity << " nodes / " << polygonCapacity << " polygons / "
                  << clipCapacity << " clipping candidates" << std::endl;
    }

    void prepareClipPipeline() {
        if (clipPipeline) return;
        clipTriangles = makeInput(device, clipCapacity, sizeof(SlangClipTriangle));
        clipCells = makeInput(device, clipCapacity, sizeof(SlangClipCell));
        clipResults = makeBatchOutput(device, clipCapacity, sizeof(SlangClipPolygon));
        clipPipeline = loadPipeline(device, primitiveShaderPath.parent_path() / "TriangleClip.cs.slang", "lsv_triangle_clip");
    }

    void prepareCoefficients() {
        if (!coefficients.readback)
            coefficients = makeBatchOutput(device, batchCapacity * sizeof(SlangPolygonResult) / sizeof(float), sizeof(float));
    }

    void preparePrimitivePipeline() {
        if (primitivePipeline) return;
        prepareCoefficients();
        nodes = makeInput(device, batchCapacity, sizeof(SlangProjectionInput));
        primitivePipeline = loadPipeline(device, primitiveShaderPath, "lsv_primitive_projection");
    }

    void preparePolygonPipeline() {
        if (polygonPipeline) return;
        prepareCoefficients();
        ranges = makeInput(device, batchCapacity, sizeof(SlangPolygonRange));
        if (!polygons.buffer) polygons = makeInput(device, polygonCapacity, sizeof(SlangPolygonInput));
        polygonPipeline = loadPipeline(device, primitiveShaderPath.parent_path() / "PolygonProjection.cs.slang", "lsv_polygon_projection");
    }

    void prepareVisiblePipelines(bool withMasks) {
        const auto materialPath = primitiveShaderPath.parent_path() / "VisibleMaterial.cs.slang";
        if (!fitMaterial) {
            if (!polygons.buffer) polygons = makeInput(device, polygonCapacity, sizeof(SlangPolygonInput));
            visibleNodes = makeInput(device, batchCapacity, sizeof(SlangVisibleNode));
            visibleSurfaces = makeInput(device, polygonCapacity, sizeof(SlangVisibleSurface));
            // Each pixel stores a float depth and the node-local owner. Reuse these maps after fitting.
            depthOwners = makeWorkingBuffer(device, visibleWindowCapacity * VisibilityMask::ProjectionCount * 64 * 64, 2 * sizeof(uint32_t));
            materialWords = makeWorkingBuffer(device, batchCapacity * 90, sizeof(uint32_t));
            visibleReadback = makeBuffer(device, batchCapacity * (sizeof(VisibleMaterialFile::Data) + sizeof(MaskRecord)),
                                         0, gfx::MemoryType::ReadBack, ResourceState::CopyDestination, ResourceState::CopyDestination);
            rasterMaterial = loadPipeline(device, materialPath, "lsv_visible_material", "rasterMaterial");
            fitMaterial = loadPipeline(device, materialPath, "lsv_visible_material", "fitMaterial");
        }
        if (withMasks && !bakeMask) {
            maskCdf = makeWorkingBuffer(device, polygonCapacity * 8, sizeof(double));
            maskWords = makeWorkingBuffer(device, batchCapacity * (VisibilityMask::WordsPerRecord + 4), sizeof(uint32_t));
            rasterMask = loadPipeline(device, materialPath, "lsv_visible_material", "rasterMask");
            bakeMask = loadPipeline(device, primitiveShaderPath.parent_path() / "VisibilityMask.cs.slang",
                                    "lsv_visibility_mask", "bakeMask");
        }
    }

    void dispatchVisible(std::span<const SlangVisibleNode> batch, std::span<const SlangPolygonInput> geometry,
                         std::span<const SlangVisibleSurface> surfaces, std::span<VisibleMaterialFile::Data> materials,
                         std::span<VisibilityMask::Data> masks, std::span<SlangMaskStats> stats) {
        const bool withMasks = !masks.empty();
        prepareVisiblePipelines(withMasks);
        const auto count = static_cast<uint32_t>(batch.size());
        const std::initializer_list<InputBinding> inputs{
            {"nodes", visibleNodes, std::as_bytes(batch)},
            {"polygons", polygons, std::as_bytes(geometry)},
            {"surfaces", visibleSurfaces, std::as_bytes(surfaces)}};
        ComPtr<gfx::ICommandBuffer> commands;
        check(heap->createCommandBuffer(commands.writeRef()), "record visible bake");
        uploadInputs(commands, inputs);
        const std::initializer_list<ViewBinding> rasterBindings{
            {"nodes", visibleNodes.view}, {"polygons", polygons.view}, {"depthOwners", depthOwners.view}};
        for (uint32_t base = 0; base < count; base += visibleWindowCapacity) {
            const uint32_t window = std::min(visibleWindowCapacity, count - base);
            if (base) uavBarrier(commands, {depthOwners.buffer});
            dispatchVisibleKernel(commands, rasterMaterial, base, 64, 8, window, rasterBindings);
            uavBarrier(commands, {depthOwners.buffer});
            dispatchVisibleKernel(commands, fitMaterial, base, window, 1, 1,
                {{"nodes", visibleNodes.view}, {"surfaces", visibleSurfaces.view},
                 {"depthOwners", depthOwners.view}, {"materialWords", materialWords.view}});
            if (withMasks) {
                // The mask directions replace the principal material views in the same scratch allocation.
                uavBarrier(commands, {depthOwners.buffer, materialWords.buffer});
                dispatchVisibleKernel(commands, rasterMask, base, 64, VisibilityMask::ProjectionCount, window, rasterBindings);
                uavBarrier(commands, {depthOwners.buffer});
                dispatchVisibleKernel(commands, bakeMask, base, window, 1, 1,
                    {{"nodes", visibleNodes.view}, {"polygons", polygons.view}, {"surfaces", visibleSurfaces.view},
                     {"depthOwners", depthOwners.view}, {"materialWords", materialWords.view},
                     {"maskCDF", maskCdf.view}, {"maskWords", maskWords.view}});
            }
        }

        const size_t materialBytes = materials.size_bytes();
        const size_t maskBytes = masks.size() * sizeof(MaskRecord);
        auto* copy = commands->encodeResourceCommands();
        copyResult(copy, visibleReadback, 0, materialWords.buffer, materialBytes);
        if (withMasks) copyResult(copy, visibleReadback, materialBytes, maskWords.buffer, maskBytes);
        recycleInputs(copy, inputs);
        copy->endEncoding();
        submitAndWait(commands);

        void* mapped = nullptr;
        gfx::MemoryRange empty{0, 0}, resultRange{0, materialBytes + maskBytes};
        check(visibleReadback->map(&resultRange, &mapped), "map visible bake results");
        std::memcpy(materials.data(), mapped, materialBytes);
        auto* source = static_cast<const std::byte*>(mapped) + materialBytes;
        for (size_t i = 0; i < masks.size(); ++i, source += sizeof(MaskRecord)) {
            std::memcpy(&masks[i], source, sizeof(masks[i]));
            if (!stats.empty()) std::memcpy(&stats[i], source + sizeof(masks[i]), sizeof(stats[i]));
        }
        check(visibleReadback->unmap(&empty), "unmap visible bake results");
    }

    void dispatch(gfx::IPipelineState* pipeline, uint32_t groupsX, uint32_t groupsY, std::initializer_list<InputBinding> inputs,
                  const char* outputName, const BatchOutput& output, std::span<std::byte> results,
                  std::initializer_list<std::pair<const char*, uint32_t>> uniforms) {
        ComPtr<gfx::ICommandBuffer> commands;
        check(heap->createCommandBuffer(commands.writeRef()), "record batch");
        uploadInputs(commands, inputs);

        auto* compute = commands->encodeComputeCommands();
        gfx::IShaderObject* root = nullptr;
        check(compute->bindPipeline(pipeline, &root), "bind compute pipeline");
        for (const auto& binding : inputs)
            check(root->setResource(field(root, binding.name), binding.input.view), "bind batch input");
        check(root->setResource(field(root, outputName), output.gpu.view), "bind batch output");
        ComPtr<gfx::IShaderObject> params;
        check(root->getObject(field(root, "params"), params.writeRef()), "bind batch parameters");
        for (const auto& [name, value] : uniforms)
            check(params->setData(field(params, name), &value, sizeof(value)), "bind batch parameter");
        check(compute->dispatchCompute(groupsX, groupsY, 1), "dispatch bake shader");
        compute->endEncoding();

        auto* copy = commands->encodeResourceCommands();
        copyResult(copy, output.readback, 0, output.gpu.buffer, results.size());
        recycleInputs(copy, inputs);
        copy->endEncoding();
        submitAndWait(commands);
        gfx::MemoryRange empty{0, 0}, resultRange{0, results.size()};
        void* mapped = nullptr;
        check(output.readback->map(&resultRange, &mapped), "map results");
        std::memcpy(results.data(), mapped, results.size());
        check(output.readback->unmap(&empty), "unmap results");
    }

    void submitAndWait(gfx::ICommandBuffer* commands) {
        commands->close();
        queue->executeCommandBuffer(commands);
        check(heap->finish(), "finish batch");
        // Wait for the compute and readback copy before recycling command descriptors and batch buffers.
        check(heap->synchronizeAndReset(), "wait for batch");
    }
};

SlangProjection::SlangProjection(uint32_t sampleFrequency, const std::filesystem::path& shaderPath) {
    if (!sampleFrequency) throw std::invalid_argument("Slang projection requires a positive sample frequency");
    mImpl = std::make_unique<Impl>(sampleFrequency, shaderPath.empty() ? defaultShaderPath() : shaderPath);
}

SlangProjection::~SlangProjection() = default;

bool SlangProjection::supportsVisibilityMasks() const {
    return mImpl->device->hasFeature("double");
}

void SlangProjection::computeClip(std::span<const SlangClipTriangle> triangles, std::span<const SlangClipCell> cells,
                                  uint32_t maxDepth, uint32_t targetLevel, std::span<SlangClipPolygon> results) {
    if (maxDepth >= 31 || targetLevel > maxDepth || triangles.size() > clipCapacity ||
        cells.size() > clipCapacity || cells.size() != results.size())
        throw std::invalid_argument("Invalid Slang clipping batch");
    const uint32_t extent = 1u << targetLevel;
    for (const auto& cell : cells)
        if (cell.triangleIndex >= triangles.size() || cell.x >= extent || cell.y >= extent || cell.z >= extent)
            throw std::invalid_argument("Invalid Slang clipping candidate");
    if (cells.empty()) return;
    const auto count = static_cast<uint32_t>(cells.size());
    mImpl->prepareClipPipeline();
    mImpl->dispatch(mImpl->clipPipeline, (count + 63) / 64, 1,
                    {{"triangles", mImpl->clipTriangles, std::as_bytes(triangles)}, {"cells", mImpl->clipCells, std::as_bytes(cells)}},
                    "results", mImpl->clipResults, std::as_writable_bytes(results),
                    {{"candidateCount", count}, {"maxDepth", maxDepth}, {"targetLevel", targetLevel}});
}

void SlangProjection::compute(std::span<const SlangProjectionInput> nodes, std::span<std::array<float, 16>> results) {
    if (nodes.size() > batchCapacity || nodes.size() != results.size())
        throw std::invalid_argument("Invalid Slang projection batch size");
    if (nodes.empty()) return;
    const auto count = static_cast<uint32_t>(nodes.size());
    mImpl->preparePrimitivePipeline();
    mImpl->dispatch(mImpl->primitivePipeline, 16, count, {{"nodes", mImpl->nodes, std::as_bytes(nodes)}},
                    "coefficients", mImpl->coefficients, std::as_writable_bytes(results),
                    {{"nodeCount", count}, {"sampleFrequency", mImpl->sampleFrequency}});
}

void SlangProjection::computePolygons(std::span<const SlangPolygonRange> ranges,
                                      std::span<const SlangPolygonInput> polygons, std::span<SlangPolygonResult> results) {
    if (ranges.size() > batchCapacity || ranges.size() != results.size() || polygons.size() > polygonCapacity)
        throw std::invalid_argument("Invalid Slang polygon batch size");
    for (const auto& range : ranges) {
        if (range.offset > polygons.size() || range.count > polygons.size() - range.offset)
            throw std::invalid_argument("Invalid Slang polygon range");
    }
    for (const auto& polygon : polygons) {
        if (polygon.vertexCount < 3 || polygon.vertexCount > 6)
            throw std::invalid_argument("Invalid Slang polygon vertex count");
    }
    if (ranges.empty()) return;
    mImpl->preparePolygonPipeline();
    const auto count = static_cast<uint32_t>(ranges.size());
    mImpl->dispatch(mImpl->polygonPipeline, 16, count,
                    {{"ranges", mImpl->ranges, std::as_bytes(ranges)}, {"polygons", mImpl->polygons, std::as_bytes(polygons)}},
                    "coefficients", mImpl->coefficients, std::as_writable_bytes(results), {{"nodeCount", count}});
}

void SlangProjection::computeVisible(std::span<const SlangVisibleNode> nodes, std::span<const SlangPolygonInput> polygons,
                                     std::span<const SlangVisibleSurface> surfaces, std::span<VisibleMaterialFile::Data> materials,
                                     std::span<VisibilityMask::Data> masks, std::span<SlangMaskStats> stats) {
    if (nodes.size() > batchCapacity || polygons.size() > polygonCapacity || polygons.size() != surfaces.size() ||
        nodes.size() != materials.size() || (!masks.empty() && masks.size() != nodes.size()) ||
        (!stats.empty() && stats.size() != masks.size()))
        throw std::invalid_argument("Invalid Slang visible bake batch size");
    uint32_t previousEnd = 0;
    for (const auto& node : nodes) {
        if (node.offset > polygons.size() || node.count > polygons.size() - node.offset ||
            (!masks.empty() && node.offset < previousEnd))
            throw std::invalid_argument("Invalid Slang visible polygon range");
        previousEnd = node.offset + node.count;
        for (uint32_t i = node.offset; i < previousEnd; ++i) {
            if (polygons[i].vertexCount < 3 || polygons[i].vertexCount > 6 || (surfaces[i].lobePair & ~0x77u) ||
                (!masks.empty() && surfaces[i].sortedIndex >= node.count))
                throw std::invalid_argument("Invalid Slang visible polygon");
        }
    }
    if (!nodes.empty()) mImpl->dispatchVisible(nodes, polygons, surfaces, materials, masks, stats);
}
