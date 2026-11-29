#include "SlangProjection.h"

#include <slang-gfx.h>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace {
using Slang::ComPtr;
using gfx::ResourceState;

void check(SlangResult result, const char* operation, const ComPtr<slang::IBlob>& diagnostics = {}) {
    if (SLANG_SUCCEEDED(result)) return;
    std::ostringstream message;
    message << "Slang projection: " << operation << " failed (0x" << std::hex << uint32_t(result) << ')';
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
                                         const char* moduleName) {
    std::ifstream file(shaderPath, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open Slang projection shader: " + shaderPath.string());
    std::ostringstream source;
    source << file.rdbuf();
    ComPtr<slang::ISession> session;
    check(device->getSlangSession(session.writeRef()), "get compiler session");
    ComPtr<slang::IBlob> diagnostics;
    auto* module = session->loadModuleFromSourceString(moduleName, shaderPath.string().c_str(),
                                                       source.str().c_str(), diagnostics.writeRef());
    if (!module) check(SLANG_FAIL, "compile projection shader", diagnostics);

    ComPtr<slang::IEntryPoint> entry;
    check(module->findAndCheckEntryPoint("main", SLANG_STAGE_COMPUTE, entry.writeRef(), diagnostics.writeRef()),
          "find compute entry point", diagnostics);
    slang::IComponentType* components[] = {module, entry};
    ComPtr<slang::IComponentType> composite;
    check(session->createCompositeComponentType(components, 2, composite.writeRef(), diagnostics.writeRef()),
          "compose projection shader", diagnostics);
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
    if (index < 0) throw std::runtime_error(std::string("Unknown Slang projection shader parameter: ") + name);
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
} // namespace

struct SlangProjection::Impl {
    ComPtr<gfx::IDevice> device;
    ComPtr<gfx::ICommandQueue> queue;
    ComPtr<gfx::ITransientResourceHeap> heap;
    ComPtr<gfx::IPipelineState> primitivePipeline, polygonPipeline;
    BatchInput nodes, ranges, polygons;
    ComPtr<gfx::IBufferResource> output, readback;
    ComPtr<gfx::IResourceView> outputView;
    std::filesystem::path polygonShaderPath;
    uint32_t sampleFrequency;

    Impl(uint32_t frequency, const std::filesystem::path& shaderPath)
        : polygonShaderPath(shaderPath.parent_path() / "PolygonProjection.cs.slang"), sampleFrequency(frequency) {
        gfx::IDevice::Desc desc{};
#ifdef _WIN32
        desc.deviceType = gfx::DeviceType::DirectX12;
#else
        desc.deviceType = gfx::DeviceType::Vulkan;
#endif
        check(gfx::gfxCreateDevice(&desc, device.writeRef()), "create GPU device");
        primitivePipeline = loadPipeline(device, shaderPath, "lsv_primitive_projection");
        gfx::ICommandQueue::Desc queueDesc{gfx::ICommandQueue::QueueType::Graphics};
        check(device->createCommandQueue(queueDesc, queue.writeRef()), "create compute queue");
        gfx::ITransientResourceHeap::Desc heapDesc{};
        heapDesc.constantBufferSize = 4096;
        check(device->createTransientResourceHeap(heapDesc, heap.writeRef()), "create command heap");

        nodes = makeInput(device, batchCapacity, sizeof(SlangProjectionInput));
        constexpr size_t outputBytes = batchCapacity * sizeof(SlangPolygonResult);
        output = makeBuffer(device, outputBytes, sizeof(float), gfx::MemoryType::DeviceLocal,
                            ResourceState::UnorderedAccess, {ResourceState::UnorderedAccess, ResourceState::CopySource});
        readback = makeBuffer(device, outputBytes, 0, gfx::MemoryType::ReadBack,
                              ResourceState::CopyDestination, ResourceState::CopyDestination);
        outputView = makeView(device, output, gfx::IResourceView::Type::UnorderedAccess);
        const auto& info = device->getDeviceInfo();
        std::cout << "[Slang projection] " << info.apiName << " / " << info.adapterName
                  << ", batch capacity " << batchCapacity << " nodes / " << polygonCapacity << " polygons" << std::endl;
    }

    void preparePolygonPipeline() {
        if (polygonPipeline) return;
        ranges = makeInput(device, batchCapacity, sizeof(SlangPolygonRange));
        polygons = makeInput(device, polygonCapacity, sizeof(SlangPolygonInput));
        polygonPipeline = loadPipeline(device, polygonShaderPath, "lsv_polygon_projection");
    }

    void dispatch(gfx::IPipelineState* pipeline, uint32_t count, std::initializer_list<InputBinding> inputs,
                  std::span<std::byte> results) {
        gfx::MemoryRange empty{0, 0}, resultRange{0, results.size()};
        void* mapped = nullptr;

        ComPtr<gfx::ICommandBuffer> commands;
        check(heap->createCommandBuffer(commands.writeRef()), "record batch");
        auto* copy = commands->encodeResourceCommands();
        for (const auto& [name, input, bytes] : inputs) {
            if (!bytes.empty()) {
                gfx::MemoryRange sourceRange{0, bytes.size()};
                check(input.upload->map(&empty, &mapped), "map upload buffer");
                std::memcpy(mapped, bytes.data(), bytes.size());
                check(input.upload->unmap(&sourceRange), "unmap upload buffer");
                copy->copyBuffer(input.buffer, 0, input.upload, 0, bytes.size());
            }
            copy->bufferBarrier(input.buffer, ResourceState::CopyDestination, ResourceState::ShaderResource);
        }
        copy->endEncoding();

        auto* compute = commands->encodeComputeCommands();
        gfx::IShaderObject* root = nullptr;
        check(compute->bindPipeline(pipeline, &root), "bind compute pipeline");
        for (const auto& binding : inputs)
            check(root->setResource(field(root, binding.name), binding.input.view), "bind projection input");
        check(root->setResource(field(root, "coefficients"), outputView), "bind coefficients");
        ComPtr<gfx::IShaderObject> params;
        check(root->getObject(field(root, "params"), params.writeRef()), "bind batch parameters");
        check(params->setData(field(params, "nodeCount"), &count, sizeof(count)), "bind node count");
        if (pipeline == primitivePipeline.get())
            check(params->setData(field(params, "sampleFrequency"), &sampleFrequency, sizeof(sampleFrequency)), "bind sample count");
        check(compute->dispatchCompute(16, count, 1), "dispatch projection shader");
        compute->endEncoding();

        copy = commands->encodeResourceCommands();
        copy->bufferBarrier(output, ResourceState::UnorderedAccess, ResourceState::CopySource);
        copy->copyBuffer(readback, 0, output, 0, results.size());
        copy->bufferBarrier(output, ResourceState::CopySource, ResourceState::UnorderedAccess);
        for (const auto& binding : inputs)
            copy->bufferBarrier(binding.input.buffer, ResourceState::ShaderResource, ResourceState::CopyDestination);
        copy->endEncoding();
        commands->close();
        queue->executeCommandBuffer(commands);
        check(heap->finish(), "finish batch");
        // Wait for the compute and readback copy before recycling command descriptors and batch buffers.
        check(heap->synchronizeAndReset(), "wait for batch");
        check(readback->map(&resultRange, &mapped), "map results");
        std::memcpy(results.data(), mapped, results.size());
        check(readback->unmap(&empty), "unmap results");
    }
};

SlangProjection::SlangProjection(uint32_t sampleFrequency, const std::filesystem::path& shaderPath) {
    if (!sampleFrequency) throw std::invalid_argument("Slang projection requires a positive sample frequency");
    mImpl = std::make_unique<Impl>(sampleFrequency, shaderPath.empty() ? defaultShaderPath() : shaderPath);
}

SlangProjection::~SlangProjection() = default;

void SlangProjection::compute(std::span<const SlangProjectionInput> nodes, std::span<std::array<float, 16>> results) {
    if (nodes.size() > batchCapacity || nodes.size() != results.size())
        throw std::invalid_argument("Invalid Slang projection batch size");
    if (!nodes.empty())
        mImpl->dispatch(mImpl->primitivePipeline, static_cast<uint32_t>(nodes.size()),
                        {{"nodes", mImpl->nodes, std::as_bytes(nodes)}}, std::as_writable_bytes(results));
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
    mImpl->dispatch(mImpl->polygonPipeline, static_cast<uint32_t>(ranges.size()),
                    {{"ranges", mImpl->ranges, std::as_bytes(ranges)}, {"polygons", mImpl->polygons, std::as_bytes(polygons)}},
                    std::as_writable_bytes(results));
}
