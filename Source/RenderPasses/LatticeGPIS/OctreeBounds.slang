// Static grids: one record per 16^3 entry, with sparse 8^3 children.
// Clipmaps: world-aligned 8^3 parents of the active 4^3 entries.
// Five scalar floats (20 bytes). Slopes and lengths are in world units.
struct OctreeBounds
{
    float meanMin, meanMax;
    float sigmaMax;
    float meanSlope; // upper bound on ||grad mu||
    float noiseSlope; // sqrt(M): upper bound on ||dw/dt||_2 for any unit ray
};
