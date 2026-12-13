#include "PbrtSceneLoader.h"
#include "PbrtCurveMesh.h"
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <glm/gtc/matrix_transform.hpp>

namespace {

namespace fs = std::filesystem;
constexpr uint kMissing = uint(-1);

enum class TokenKind { Word, String, Open, Close, End };

struct Token {
    TokenKind kind;
    std::string_view text;
};

class Lexer {
public:
    explicit Lexer(const fs::path& file) : mFile(file) {
        std::ifstream stream(file, std::ios::binary | std::ios::ate);
        if (!stream) fail("cannot open file");
        const auto bytes = stream.tellg();
        if (bytes < 0) fail("cannot read file size");
        mText.resize(static_cast<size_t>(bytes));
        stream.seekg(0);
        if (!stream.read(mText.data(), static_cast<std::streamsize>(mText.size())))
            fail("cannot read file");
        if (mText.starts_with("\xef\xbb\xbf")) mOffset = 3;
        mNext = scan();
    }

    Token peek() const { return mNext; }

    Token take() {
        const auto token = mNext;
        mNext = scan();
        return token;
    }

    Token expect(TokenKind kind) {
        if (peek().kind != kind) fail("unexpected token '" + std::string(peek().text) + "'");
        return take();
    }

    [[noreturn]] void fail(const std::string& message) const {
        throw std::runtime_error(mFile.string() + ":" + std::to_string(mLine) + ": " + message);
    }

private:
    Token scan() {
        while (mOffset < mText.size()) {
            const char c = mText[mOffset];
            if (c == '#') {
                while (mOffset < mText.size() && mText[mOffset] != '\n') ++mOffset;
            } else if (std::isspace(static_cast<unsigned char>(c))) {
                if (c == '\n') ++mLine;
                ++mOffset;
            } else {
                break;
            }
        }
        if (mOffset == mText.size()) return {TokenKind::End, {}};

        const size_t start = mOffset++;
        switch (mText[start]) {
        case '[': return {TokenKind::Open, "["};
        case ']': return {TokenKind::Close, "]"};
        case '"': {
            const auto end = mText.find('"', mOffset);
            if (end == std::string::npos) fail("unterminated string");
            mOffset = end + 1;
            return {TokenKind::String, std::string_view(mText).substr(start + 1, end - start - 1)};
        }
        default:
            while (mOffset < mText.size() &&
                   !std::isspace(static_cast<unsigned char>(mText[mOffset])) &&
                   mText[mOffset] != '[' && mText[mOffset] != ']' && mText[mOffset] != '#') ++mOffset;
            return {TokenKind::Word, std::string_view(mText).substr(start, mOffset - start)};
        }
    }

    fs::path mFile;
    std::string mText;
    size_t mOffset = 0;
    size_t mLine = 1;
    Token mNext{};
};

using Parameters = std::unordered_map<std::string_view, std::vector<Token>>;

template<typename Visit>
void readParameterValues(Lexer& lexer, std::string_view name, const Visit& visit) {
    const bool array = lexer.peek().kind == TokenKind::Open;
    if (array) lexer.take();
    while (!array || lexer.peek().kind != TokenKind::Close) {
        if (lexer.peek().kind != TokenKind::Word && lexer.peek().kind != TokenKind::String)
            lexer.fail("missing or invalid value for '" + std::string(name) + "'");
        visit(lexer.take());
        if (!array) return;
    }
    lexer.take();
}

Parameters readParameters(Lexer& lexer) {
    Parameters result;
    while (lexer.peek().kind == TokenKind::String) {
        const auto name = lexer.take().text;
        auto& values = result[name];
        readParameterValues(lexer, name, [&](Token token) { values.push_back(token); });
    }
    return result;
}

std::string_view scalar(const Parameters& params, std::string_view name) {
    const auto it = params.find(name);
    if (it != params.end() && it->second.size() == 1) return it->second.front().text;
    return {};
}

template<typename T>
T number(Lexer& lexer, std::string_view value) {
    if (value.starts_with("+")) value.remove_prefix(1);
    if (value.empty()) lexer.fail("expected a number");
    T result{};
    const auto [end, err] = std::from_chars(value.data(), value.data() + value.size(), result);
    if (err != std::errc{} || end != value.data() + value.size() || !std::isfinite(result))
        lexer.fail("invalid number '" + std::string(value) + "'");
    return result;
}

template<typename Vector>
std::vector<Vector> readArray(Lexer& lexer, const Parameters& params, std::string_view name) {
    const auto it = params.find(name);
    if (it == params.end()) return {};
    const auto& values = it->second;
    constexpr size_t width = Vector::length();
    if (values.size() % width != 0) lexer.fail("invalid array size for '" + std::string(name) + "'");
    std::vector<Vector> result(values.size() / width);
    for (size_t i = 0; i < values.size(); ++i)
        result[i / width][i % width] = number<typename Vector::value_type>(lexer, values[i].text);
    return result;
}

template<typename Vector>
void readMeshArray(Lexer& lexer, std::string_view name, std::vector<Vector>& output) {
    Vector vector{};
    typename Vector::length_type component = 0;
    readParameterValues(lexer, name, [&](Token token) {
        vector[component++] = number<typename Vector::value_type>(lexer, token.text);
        if (component == Vector::length()) {
            output.push_back(vector);
            component = 0;
        }
    });
    if (component != 0) lexer.fail("invalid array size for '" + std::string(name) + "'");
}

struct Material {
    std::string type;
    float3 color = float3(0.5f);
    bool unsupportedInput = false;
    uint id = kMissing;
};

struct GraphicsState {
    glm::mat4 transform{1};
    uint material = 0;
    bool reverseOrientation = false;
};

MeshGeometry readCurveMesh(Lexer& lexer, const Parameters& params) {
    using namespace PbrtCurveMesh;
    const auto readFloat = [&](std::string_view name, float fallback) {
        return params.contains(name) ? number<float>(lexer, scalar(params, name)) : fallback;
    };
    const auto basisName = params.contains("string basis") ? scalar(params, "string basis") : "bezier";
    if (basisName != "bezier" && basisName != "bspline") lexer.fail("expected PBRT curve basis 'bezier' or 'bspline'");
    const auto typeName = params.contains("string type") ? scalar(params, "string type") : "flat";
    Type type = Type::Flat;
    if (typeName == "cylinder") type = Type::Cylinder;
    else if (typeName == "ribbon") type = Type::Ribbon;
    else if (typeName != "flat") lexer.fail("expected PBRT curve type 'flat', 'cylinder' or 'ribbon'");
    const auto degree = params.contains("integer degree") ? number<uint32_t>(lexer, scalar(params, "integer degree")) : 3u;
    const float width = readFloat("float width", 1.f);
    const auto points = readArray<float3>(lexer, params, "point3 P");
    std::vector<float3> normals;
    if (type == Type::Ribbon) {
        normals = readArray<float3>(lexer, params, "normal N");
        if (normals.empty()) normals = readArray<float3>(lexer, params, "normal3 N");
    }
    const Basis basis = basisName == "bezier" ? Basis::Bezier : Basis::BSpline;
    const float width0 = readFloat("float width0", width);
    const float width1 = readFloat("float width1", width);
    try {
        return tessellate(points, normals, basis, type, degree, width0, width1);
    } catch (const std::invalid_argument& error) {
        lexer.fail(error.what());
    } catch (const std::overflow_error& error) {
        lexer.fail(error.what());
    }
}

// Moana's binary PLYs carry one extra face index for Ptex. Read this common
// layout directly, including that property, and use Assimp for other layouts.
std::optional<MeshGeometry> readPbrtBinaryPly(Lexer& lexer, const fs::path& path) {
    if constexpr (std::endian::native != std::endian::little) return std::nullopt;
    std::ifstream stream(path, std::ios::binary);
    if (!stream) lexer.fail("cannot open PLY '" + path.string() + "'");
    std::vector<std::string> header;
    std::string line;
    while (std::getline(stream, line)) {
        if (line.ends_with('\r')) line.pop_back();
        if (line == "end_header") break;
        if (!line.starts_with("comment ") && !line.starts_with("obj_info ")) header.push_back(line);
    }
    if (line != "end_header" || header.size() != 14 || header[0] != "ply" ||
        header[1] != "format binary_little_endian 1.0" || !header[2].starts_with("element vertex ") ||
        !header[11].starts_with("element face ") || header[12] != "property list uint8 int vertex_indices" ||
        header[13] != "property int face_indices")
        return std::nullopt;
    const std::array<const char*, 8> properties = {
        "property float x", "property float y", "property float z", "property float nx",
        "property float ny", "property float nz", "property float u", "property float v"
    };
    if (!std::equal(properties.begin(), properties.end(), header.begin() + 3,
                    [](const char* expected, const std::string& actual) { return actual == expected; }))
        return std::nullopt;

    const auto vertices = number<uint>(lexer, std::string_view(header[2]).substr(15));
    const auto faces = number<uint>(lexer, std::string_view(header[11]).substr(13));
    constexpr size_t faceStride = 1 + sizeof(uint32_t) * 4;
    const uint64_t expectedSize = static_cast<uint64_t>(stream.tellg()) +
                                  uint64_t(vertices) * sizeof(float) * properties.size() + uint64_t(faces) * faceStride;
    if (fs::file_size(path) != expectedSize) lexer.fail("unexpected binary PLY size in " + path.string());

    MeshGeometry mesh;
    mesh.name = path.filename().string();
    mesh.positions.reserve(vertices);
    mesh.normals.reserve(vertices);
    mesh.texCoords.reserve(vertices);
    mesh.triangles.reserve(faces);
    std::array<float, 8> vertex;
    for (uint i = 0; i < vertices; ++i) {
        if (!stream.read(reinterpret_cast<char*>(vertex.data()), sizeof(vertex))) lexer.fail("truncated PLY vertex data");
        mesh.positions.emplace_back(vertex[0], vertex[1], vertex[2]);
        mesh.normals.emplace_back(vertex[3], vertex[4], vertex[5]);
        mesh.texCoords.emplace_back(vertex[6], vertex[7]);
    }
    std::array<char, faceStride> face;
    for (uint i = 0; i < faces; ++i) {
        if (!stream.read(face.data(), face.size()) || face[0] != 3) lexer.fail("expected triangle PLY face");
        uint32_t indices[3];
        std::memcpy(indices, face.data() + 1, sizeof(indices));
        mesh.triangles.emplace_back(indices[0], indices[1], indices[2]);
    }
    return mesh;
}

class Reader {
public:
    Reader(fs::path root, bool diffuseFallback) : mRoot(std::move(root)), mDiffuseFallback(diffuseFallback) {
        mMaterials.push_back({"diffuse"});
        mScene.objects.push_back({"world", {}, {glm::mat4(1)}});
    }

    PbrtScene read(const fs::path& path) {
        parseFile(path);
        if (!mWorld) throw std::runtime_error("PBRT entry requires WorldBegin");
        if (mObject != 0 || !mScopes.empty()) throw std::runtime_error("unclosed PBRT object or attribute scope");
        if (mCurveCount) {
            std::cout << "  PBRT curves: " << mCurveCount << " shapes, " << mCurveTriangles << " generated triangles";
            if (mEmptyCurves) std::cout << ", " << mEmptyCurves << " without surface area";
            std::cout << std::endl;
        }
        return std::move(mScene);
    }

private:
    void parseFile(const fs::path& path) {
        const auto file = fs::weakly_canonical(path);
        if (!mFileStack.insert(file).second) throw std::runtime_error("PBRT include cycle at " + file.string());
        Lexer lexer(file);
        while (lexer.peek().kind != TokenKind::End) parseStatement(lexer);
        mFileStack.erase(file);
    }

    void parseStatement(Lexer& lexer) {
        const auto command = lexer.expect(TokenKind::Word).text;
        auto string = [&] { return lexer.expect(TokenKind::String).text; };
        auto real = [&] { return number<float>(lexer, lexer.expect(TokenKind::Word).text); };
        auto vec3 = [&] { const float x = real(), y = real(), z = real(); return float3(x, y, z); };

        if (command == "Include") {
            parseFile(mRoot / fs::path(string()));
        } else if (command == "Import") {
            if (!mWorld) lexer.fail("Import requires WorldBegin");
            const auto file = mRoot / fs::path(string());
            const auto inheritedState = mState;
            const auto inheritedObject = mObject;
            const auto inheritedObjectScope = mObjectScope;
            auto scopes = std::move(mScopes);
            mScopes.clear();
            mObjectScope = 0;
            parseFile(file);
            if (mObject != inheritedObject || !mScopes.empty())
                lexer.fail("unclosed object or attribute scope in Import");
            mState = inheritedState;
            mObjectScope = inheritedObjectScope;
            mScopes = std::move(scopes);
        } else if (command == "WorldBegin") {
            if (mWorld || !mScopes.empty()) lexer.fail("invalid WorldBegin");
            mWorld = true;
            mState = {};
        } else if (command == "AttributeBegin") {
            mScopes.push_back(mState);
        } else if (command == "AttributeEnd") {
            if (mScopes.size() <= mObjectScope) lexer.fail("unmatched AttributeEnd");
            mState = mScopes.back();
            mScopes.pop_back();
        } else if (command == "ObjectBegin") {
            const auto name = std::string(string());
            if (!mWorld || mObject != 0 || mObjects.contains(name)) lexer.fail("invalid ObjectBegin '" + name + "'");
            mObject = mScene.objects.size();
            mObjects.emplace(name, mObject);
            mScene.objects.push_back({name, {}, {}});
            mScopes.push_back(mState);
            mObjectScope = mScopes.size();
        } else if (command == "ObjectEnd") {
            if (mObjectScope == 0 || mScopes.size() != mObjectScope) lexer.fail("unmatched ObjectEnd");
            mState = mScopes.back();
            mScopes.pop_back();
            mObject = mObjectScope = 0;
        } else if (command == "ObjectInstance") {
            const auto name = std::string(string());
            const auto object = mObjects.find(name);
            if (mObject != 0 || object == mObjects.end()) lexer.fail("invalid ObjectInstance '" + name + "'");
            validateTransform(lexer);
            mScene.objects[object->second].placements.push_back(mState.transform);
        } else if (command == "Transform" || command == "ConcatTransform") {
            glm::mat4 matrix(1);
            lexer.expect(TokenKind::Open);
            for (int i = 0; i < 16; ++i) matrix[i / 4][i % 4] = real();
            lexer.expect(TokenKind::Close);
            mState.transform = command == "Transform" ? matrix : mState.transform * matrix;
        } else if (command == "Identity") {
            mState.transform = glm::mat4(1);
        } else if (command == "Translate") {
            mState.transform = glm::translate(mState.transform, vec3());
        } else if (command == "Scale") {
            mState.transform = glm::scale(mState.transform, vec3());
        } else if (command == "Rotate") {
            const float radians = glm::radians(real());
            const auto axis = vec3();
            if (glm::dot(axis, axis) == 0.f) lexer.fail("zero rotation axis");
            mState.transform = glm::rotate(mState.transform, radians, axis);
        } else if (command == "ReverseOrientation") {
            mState.reverseOrientation = !mState.reverseOrientation;
        } else if (command == "NamedMaterial") {
            const auto name = std::string(string());
            const auto material = mNamedMaterials.find(name);
            if (material == mNamedMaterials.end()) lexer.fail("undefined material '" + name + "'");
            mState.material = material->second;
        } else if (command == "Material" || command == "MakeNamedMaterial") {
            const auto name = string();
            const auto params = readParameters(lexer);
            Material material;
            material.type = command == "Material" ? name : scalar(params, "string type");
            const auto color = params.find("rgb reflectance");
            if (color != params.end() && color->second.size() == 3)
                material.color = readArray<float3>(lexer, params, "rgb reflectance").front();
            else if (mDiffuseFallback) {
                const auto legacyColor = params.find("rgb Kd");
                if (legacyColor != params.end() && legacyColor->second.size() == 3)
                    material.color = readArray<float3>(lexer, params, "rgb Kd").front();
            }
            material.unsupportedInput = (color != params.end() && color->second.size() != 3) ||
                                        params.contains("texture reflectance") || params.contains("spectrum reflectance") ||
                                        params.contains("texture displacement") || params.contains("string normalmap");
            const auto id = static_cast<uint>(mMaterials.size());
            mMaterials.push_back(std::move(material));
            if (command == "Material") mState.material = id;
            else if (!mNamedMaterials.emplace(name, id).second) lexer.fail("duplicate named material '" + std::string(name) + "'");
        } else if (command == "Shape") {
            const auto type = string();
            MeshGeometry mesh;
            bool hasIndices = false;
            auto params = type == "trianglemesh" ? readTriangleMesh(lexer, mesh, hasIndices) : readParameters(lexer);
            addShape(lexer, type, params, std::move(mesh), hasIndices);
        } else if (command == "LookAt" && !mWorld) {
            for (int i = 0; i < 9; ++i) real(); // Camera transform resets at WorldBegin.
        } else if (command == "Camera" || command == "Film" || command == "Sampler" ||
                   command == "Integrator" || command == "PixelFilter" || command == "Accelerator" ||
                   command == "LightSource" || command == "AreaLightSource") {
            string();
            readParameters(lexer);
        } else if (command == "Texture") {
            // Definitions may be unused. Material bindings are validated when a shape uses them.
            string(); string(); string();
            readParameters(lexer);
        } else {
            lexer.fail("unsupported PBRT directive '" + std::string(command) + "'");
        }
    }

    void validateTransform(Lexer& lexer) const {
        const auto& matrix = mState.transform;
        const float determinant = glm::determinant(glm::mat3(matrix));
        if (determinant == 0.f || !std::isfinite(determinant) ||
            matrix[0][3] != 0.f || matrix[1][3] != 0.f || matrix[2][3] != 0.f || matrix[3][3] != 1.f ||
            !std::isfinite(matrix[3][0]) || !std::isfinite(matrix[3][1]) || !std::isfinite(matrix[3][2]))
            lexer.fail("expected a finite, invertible affine transform");
    }

    static Parameters readTriangleMesh(Lexer& lexer, MeshGeometry& mesh, bool& hasIndices) {
        Parameters parameters;
        std::vector<float3> normal3;
        while (lexer.peek().kind == TokenKind::String) {
            const auto name = lexer.take().text;
            if (name == "point3 P") readMeshArray(lexer, name, mesh.positions);
            else if (name == "normal N") readMeshArray(lexer, name, mesh.normals);
            else if (name == "normal3 N") readMeshArray(lexer, name, normal3);
            else if (name == "point2 uv") readMeshArray(lexer, name, mesh.texCoords);
            else if (name == "integer indices") {
                hasIndices = true;
                readMeshArray(lexer, name, mesh.triangles);
            } else if (name == "float alpha" || name == "texture alpha" || name == "texture displacement") {
                auto& values = parameters[name];
                readParameterValues(lexer, name, [&](Token value) { values.push_back(value); });
            } else {
                readParameterValues(lexer, name, [](Token) {});
            }
        }
        if (mesh.normals.empty()) mesh.normals = std::move(normal3);
        return parameters;
    }

    void addShape(Lexer& lexer, std::string_view type, const Parameters& params,
                  MeshGeometry mesh, bool hasIndices) {
        if (!mWorld) lexer.fail("Shape before WorldBegin");
        if (!mDiffuseFallback && (params.contains("texture alpha") || params.contains("texture displacement")))
            lexer.fail("PBRT alpha and displacement textures are unsupported");
        if (params.contains("float alpha")) {
            const float alpha = number<float>(lexer, scalar(params, "float alpha"));
            if (alpha == 0.f) return;
            if (alpha != 1.f && !mDiffuseFallback) lexer.fail("fractional PBRT alpha is unsupported");
        }
        validateTransform(lexer);
        auto& material = mMaterials[mState.material];
        if (!mDiffuseFallback && (material.type != "diffuse" || material.unsupportedInput))
            lexer.fail("expected a diffuse material with constant RGB reflectance, got '" + material.type + "'");
        if (material.id == kMissing) {
            material.id = static_cast<uint>(mScene.geometry.materials.size());
            MaterialData data;
            data.materialID = material.id;
            data.baseColor = material.color;
            data.specular = float4(0, 1, 0, 1);
            mScene.geometry.materials.push_back(data);
        }

        if (type == "trianglemesh") {
            if (!hasIndices && mesh.positions.size() == 3) mesh.triangles.emplace_back(0, 1, 2);
        } else if (type == "plymesh") {
            const auto filename = scalar(params, "string filename");
            if (filename.empty()) lexer.fail("plymesh is missing its filename");
            mesh = readPly(lexer, mRoot / fs::path(filename));
        } else if (type == "curve") {
            mesh = readCurveMesh(lexer, params);
            ++mCurveCount;
            if (mesh.triangles.empty()) {
                ++mEmptyCurves;
                return;
            }
            mCurveTriangles += mesh.triangles.size();
        } else {
            lexer.fail("unsupported PBRT shape '" + std::string(type) + "'");
        }
        if (mesh.positions.empty() || mesh.triangles.empty() ||
            (!mesh.normals.empty() && mesh.normals.size() != mesh.positions.size()) ||
            (!mesh.texCoords.empty() && mesh.texCoords.size() != mesh.positions.size()))
            lexer.fail("invalid triangle vertex attributes");

        const bool generateNormals = mesh.normals.empty();
        if (generateNormals) mesh.normals.assign(mesh.positions.size(), float3(0));
        for (auto& tri : mesh.triangles) {
            if (std::max({tri.x, tri.y, tri.z}) >= mesh.positions.size()) lexer.fail("triangle index out of range");
            if (generateNormals) {
                const auto n = glm::cross(mesh.positions[tri.y] - mesh.positions[tri.x], mesh.positions[tri.z] - mesh.positions[tri.x]);
                mesh.normals[tri.x] += n;
                mesh.normals[tri.y] += n;
                mesh.normals[tri.z] += n;
            }
            if (mState.reverseOrientation) std::swap(tri.y, tri.z);
        }
        for (auto& n : mesh.normals) n = safeNormalize(mState.reverseOrientation ? -n : n);
        if (mesh.texCoords.empty()) mesh.texCoords.assign(mesh.positions.size(), float2(0));
        for (const auto& position : mesh.positions) {
            mesh.localMin = glm::min(mesh.localMin, position);
            mesh.localMax = glm::max(mesh.localMax, position);
        }
        mesh.materialID = material.id;
        if (type == "curve" && appendCurveMesh(lexer, mesh)) return;
        if (mScene.geometry.meshes.size() >= UINT32_MAX) lexer.fail("too many PBRT meshes");
        mesh.meshID = static_cast<uint>(mScene.geometry.meshes.size());
        mLastCurveMesh = type == "curve" ? mesh.meshID : kMissing;
        mScene.objects[mObject].shapes.push_back({mesh.meshID, mState.transform});
        mScene.geometry.meshes.push_back(std::move(mesh));
    }

    bool appendCurveMesh(Lexer& lexer, const MeshGeometry& mesh) {
        const auto& shapes = mScene.objects[mObject].shapes;
        if (mLastCurveMesh == kMissing || shapes.empty() ||
            shapes.back().meshID != mLastCurveMesh || shapes.back().transform != mState.transform)
            return false;
        auto& target = mScene.geometry.meshes[mLastCurveMesh];
        if (target.materialID != mesh.materialID) return false;
        if (target.positions.size() > UINT32_MAX - mesh.positions.size() ||
            target.triangles.size() > UINT32_MAX - mesh.triangles.size())
            lexer.fail("PBRT curve group exceeds 32-bit mesh limits");
        const auto vertexBase = target.vertexCount();
        target.positions.insert(target.positions.end(), mesh.positions.begin(), mesh.positions.end());
        target.normals.insert(target.normals.end(), mesh.normals.begin(), mesh.normals.end());
        target.texCoords.insert(target.texCoords.end(), mesh.texCoords.begin(), mesh.texCoords.end());
        for (const auto& face : mesh.triangles) target.triangles.push_back(face + uint3(vertexBase));
        target.localMin = glm::min(target.localMin, mesh.localMin);
        target.localMax = glm::max(target.localMax, mesh.localMax);
        return true;
    }

    MeshGeometry readPly(Lexer& lexer, const fs::path& file) {
        if (auto mesh = readPbrtBinaryPly(lexer, file)) return std::move(*mesh);
        const auto* scene = mPlyImporter.ReadFile(file.string(), aiProcess_Triangulate);
        if (!scene || scene->mNumMeshes != 1) lexer.fail("cannot load PLY '" + file.string() + "': " + mPlyImporter.GetErrorString());
        const auto& source = *scene->mMeshes[0];
        MeshGeometry mesh;
        mesh.name = file.filename().string();
        mesh.positions.reserve(source.mNumVertices);
        if (source.HasNormals()) mesh.normals.reserve(source.mNumVertices);
        if (source.HasTextureCoords(0)) mesh.texCoords.reserve(source.mNumVertices);
        for (uint i = 0; i < source.mNumVertices; ++i) {
            const auto p = source.mVertices[i];
            mesh.positions.emplace_back(p.x, p.y, p.z);
            if (source.HasNormals()) {
                const auto n = source.mNormals[i];
                mesh.normals.emplace_back(n.x, n.y, n.z);
            }
            if (source.HasTextureCoords(0)) {
                const auto uv = source.mTextureCoords[0][i];
                mesh.texCoords.emplace_back(uv.x, uv.y);
            }
        }
        mesh.triangles.reserve(source.mNumFaces);
        for (uint i = 0; i < source.mNumFaces; ++i) {
            const auto& face = source.mFaces[i];
            if (face.mNumIndices != 3) lexer.fail("PLY contains a non-triangle face");
            mesh.triangles.emplace_back(face.mIndices[0], face.mIndices[1], face.mIndices[2]);
        }
        mPlyImporter.FreeScene();
        return mesh;
    }

    fs::path mRoot;
    bool mDiffuseFallback;
    PbrtScene mScene;
    Assimp::Importer mPlyImporter;
    std::unordered_set<fs::path> mFileStack;
    std::unordered_map<std::string, size_t> mObjects;
    std::unordered_map<std::string, uint> mNamedMaterials;
    std::vector<Material> mMaterials;
    GraphicsState mState;
    std::vector<GraphicsState> mScopes;
    size_t mObject = 0;
    size_t mObjectScope = 0;
    uint32_t mLastCurveMesh = kMissing;
    uint64_t mCurveCount = 0;
    uint64_t mCurveTriangles = 0;
    uint64_t mEmptyCurves = 0;
    bool mWorld = false;
};

} // namespace

PbrtScene readPbrtScene(const fs::path& path, const fs::path& assetRoot, bool diffuseFallback) {
    const auto absolute = fs::absolute(path);
    Reader reader(assetRoot.empty() ? absolute.parent_path() : fs::absolute(assetRoot), diffuseFallback);
    return reader.read(absolute);
}

InstancedScene PbrtScene::expandInstances() && {
    size_t count = geometry.instances.size();
    if (count > UINT32_MAX) throw std::overflow_error("Too many existing PBRT mesh placements");
    for (const auto& object : objects) {
        if (!object.shapes.empty() && object.placements.size() > (UINT32_MAX - count) / object.shapes.size())
            throw std::overflow_error("PBRT scene has too many mesh placements for the clipping reference format");
        count += object.placements.size() * object.shapes.size();
    }
    geometry.instances.reserve(count);
    for (auto& object : objects) {
        for (const auto& placement : object.placements)
            for (const auto& shape : object.shapes)
                geometry.instances.push_back({shape.meshID, placement * shape.transform});
        std::vector<glm::mat4>().swap(object.placements);
    }
    return std::move(geometry);
}

bool loadPbrtMeshInstances(const fs::path& path, const fs::path& assetRoot,
                           InstancedScene& outScene, std::string& error, bool diffuseFallback) {
    try {
        auto scene = readPbrtScene(path, assetRoot, diffuseFallback).expandInstances();
        if (scene.instances.empty()) throw std::runtime_error("PBRT scene contains no placed triangle geometry");
        outScene = std::move(scene);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}
