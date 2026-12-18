#pragma once

#include <pbrt/ray.h>
#include <pbrt/util/spectrum.h>

namespace pbrt { struct ShapeIntersection; }

namespace moana {
// The comparison scene has diffuse solids and a single ideal dielectric.
// Keep this state local to each camera path, including its two MIS connections.
extern bool waterD;
pstd::optional<pbrt::ShapeIntersection> hit(const pbrt::Ray& ray, float tMax, bool submerged);
struct WaterPath {
    bool submerged = false;
    float distance = 0.f;

    // For a straight connection from a submerged diffuse hit, clip absorption
    // at the first exit boundary or finite light, whichever comes first.
    pbrt::SampledSpectrum transmittance(const pbrt::Ray& ray, float limit,
                                        const pbrt::SampledWavelengths& lambda) const;
};
} // namespace moana
