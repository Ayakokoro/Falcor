#pragma once

// Shared by Falcor and the custom CPU PBRT reference. Distances are in
// Moana world units. RGB is the linear transmittance over one reference length.
namespace MoanaWater
{
inline constexpr float kIor = 1.333f;
inline constexpr float kNormalScale = 2.f;
inline constexpr float kMinNormalY = 0.5f;
inline constexpr float kMinHeight = -100.f;
inline constexpr float kDefaultDistance = 100.f;
inline constexpr float kRed = 0.45f;
inline constexpr float kGreen = 0.80f;
inline constexpr float kBlue = 0.90f;
}
