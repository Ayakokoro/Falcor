#include "SlangProjection.h"

#include <slang-gfx.h>
#include <cstring>
#include <fstream>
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

ComPtr<gfx::IPipelineState> loadPipeline(gfx::IDevice* device, const std::filesystem::path& shaderPath) {
    std::ifstream file(shaderPath, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open Slang projection shader: " + shaderPath.string());
    std::ostringstream source;
    source << file.rdbuf();
    ComPtr<slang::ISession> session;
    check(device->getSlangSession(session.writeRef()), "get compiler session");
    ComPtr<slang::IBlob> diagnostics;
    auto* module = session->loadModuleFromSourceString("lsv_projection", shaderPath.string().c_str(),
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
} // namespace

struct SlangProjection::Impl {
    ComPtr<gfx::IDevice> device;
    ComPtr<gfx::ICommandQueue> queue;
    ComPtr<gfx::ITransientResourceHeap> heap;
    ComPtr<gfx::IPipelineState> pipeline;
    ComPtr<gfx::IBufferResource> upload, inputs, output, readback;
    ComPtr<gfx::IResourceView> inputView, outputView;
    uint32_t sampleFrequency;

    Impl(uint32_t frequency, const std::filesystem::path& shaderPath) : sampleFrequency(frequency) {
        gfx::IDevice::Desc desc{};
#ifdef _WIN32
        desc.deviceType = gfx::DeviceType::DirectX12;
#else
        desc.deviceType = gfx::DeviceType::Vulkan;
#endif
        check(gfx::gfxCreateDevice(&desc, device.writeRef()), "create GPU device");
        pipeline = loadPipeline(device, shaderPath);
        gfx::ICommandQueue::Desc queueDesc{gfx::ICommandQueue::QueueType::Graphics};
        check(device->createCommandQueue(queueDesc, queue.writeRef()), "create compute queue");
        gfx::ITransientResourceHeap::Desc heapDesc{};
        heapDesc.constantBufferSize = 4096;
        check(device->createTransientResourceHeap(heapDesc, heap.writeRef()), "create command heap");

        constexpr size_t inputBytes = batchCapacity * sizeof(SlangProjectionInput);
        constexpr size_t outputBytes = batchCapacity * sizeof(std::array<float, 16>);
        upload = makeBuffer(device, inputBytes, 0, gfx::MemoryType::Upload,
                            ResourceState::CopySource, ResourceState::CopySource);
        inputs = makeBuffer(device, inputBytes, sizeof(SlangProjectionInput), gfx::MemoryType::DeviceLocal,
                            ResourceState::CopyDestination, {ResourceState::CopyDestination, ResourceState::ShaderResource});
        output = makeBuffer(device, outputBytes, sizeof(float), gfx::MemoryType::DeviceLocal,
                            ResourceState::UnorderedAccess, {ResourceState::UnorderedAccess, ResourceState::CopySource});
        readback = makeBuffer(device, outputBytes, 0, gfx::MemoryType::ReadBack,
                              ResourceState::CopyDestination, ResourceState::CopyDestination);
        inputView = makeView(device, inputs, gfx::IResourceView::Type::ShaderResource);
        outputView = makeView(device, output, gfx::IResourceView::Type::UnorderedAccess);
        const auto& info = device->getDeviceInfo();
        std::cout << "[Slang projection] " << info.apiName << " / " << info.adapterName
                  << ", batch capacity " << batchCapacity << " nodes" << std::endl;
    }

    void compute(std::span<const SlangProjectionInput> nodes, std::span<std::array<float, 16>> results) {
        gfx::MemoryRange empty{0, 0}, sourceRange{0, nodes.size_bytes()}, resultRange{0, results.size_bytes()};
        void* mapped = nullptr;
        check(upload->map(&empty, &mapped), "map upload buffer");
        std::memcpy(mapped, nodes.data(), nodes.size_bytes());
        check(upload->unmap(&sourceRange), "unmap upload buffer");

        ComPtr<gfx::ICommandBuffer> commands;
        check(heap->createCommandBuffer(commands.writeRef()), "record batch");
        auto* copy = commands->encodeResourceCommands();
        copy->copyBuffer(inputs, 0, upload, 0, nodes.size_bytes());
        copy->bufferBarrier(inputs, ResourceState::CopyDestination, ResourceState::ShaderResource);
        copy->endEncoding();

        auto* compute = commands->encodeComputeCommands();
        gfx::IShaderObject* root = nullptr;
        check(compute->bindPipeline(pipeline, &root), "bind compute pipeline");
        check(root->setResource(field(root, "nodes"), inputView), "bind nodes");
        check(root->setResource(field(root, "coefficients"), outputView), "bind coefficients");
        ComPtr<gfx::IShaderObject> params;
        check(root->getObject(field(root, "params"), params.writeRef()), "bind batch parameters");
        const uint32_t count = static_cast<uint32_t>(nodes.size());
        check(params->setData(field(params, "nodeCount"), &count, sizeof(count)), "bind node count");
        check(params->setData(field(params, "sampleFrequency"), &sampleFrequency, sizeof(sampleFrequency)), "bind sample count");
        check(compute->dispatchCompute(16, count, 1), "dispatch projection shader");
        compute->endEncoding();

        copy = commands->encodeResourceCommands();
        copy->bufferBarrier(output, ResourceState::UnorderedAccess, ResourceState::CopySource);
        copy->copyBuffer(readback, 0, output, 0, results.size_bytes());
        copy->bufferBarrier(output, ResourceState::CopySource, ResourceState::UnorderedAccess);
        copy->bufferBarrier(inputs, ResourceState::ShaderResource, ResourceState::CopyDestination);
        copy->endEncoding();
        commands->close();
        queue->executeCommandBuffer(commands);
        check(heap->finish(), "finish batch");
        // Wait for the compute and readback copy before recycling command descriptors and batch buffers.
        check(heap->synchronizeAndReset(), "wait for batch");
        check(readback->map(&resultRange, &mapped), "map results");
        std::memcpy(results.data(), mapped, results.size_bytes());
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
    if (!nodes.empty()) mImpl->compute(nodes, results);
}
