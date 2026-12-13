#pragma once

#include "SceneLoader.h"

struct PbrtObject {
    std::string name;
    std::vector<MeshInstance> shapes;
    std::vector<glm::mat4> placements;
};

struct PbrtScene {
    InstancedScene geometry;
    std::vector<PbrtObject> objects;

    InstancedScene expandInstances() &&;
};

PbrtScene readPbrtScene(const std::filesystem::path& path, const std::filesystem::path& assetRoot = {},
                       bool diffuseFallback = false);
