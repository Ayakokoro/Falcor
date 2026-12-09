#pragma once
#include "Utils/Math/AABB.h"
#include <filesystem>
#include <string>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4146 4244 4267 4275 4456 4996)
#endif
#include <openvdb/openvdb.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace GPISDensity
{
inline constexpr float kVacuumMean = 32.f;
inline constexpr double kSqrtTwoPi = 2.5066282746310005;

openvdb::FloatGrid::Ptr readFloatGrid(const std::filesystem::path& path, const std::string& name);
float validateDensity(openvdb::FloatGrid& grid);
float normalizedMean(double target);
Falcor::AABB transformBox(const openvdb::math::Transform& transform, openvdb::Vec3d lo, openvdb::Vec3d hi);
}
