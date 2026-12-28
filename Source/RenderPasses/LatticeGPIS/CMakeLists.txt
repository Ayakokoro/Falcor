add_library(GPISDensityStorage STATIC
    DensityClipmap.h
    DensityClipmap.cpp
    DensityGridUtils.h
    CloudGPISLOD.h
    CloudGPISLOD.cpp
    CloudTransmissionFit.cpp
    CloudTransmissionFit.h
    DensityClipmap.slang
    MeshClipmap.h
    MeshClipmap.cpp
    GPISOctree.h
    GPISOctree.cpp
    UploadMeshClipmap.cs.slang
    BuildOctreeEntries.cs.slang
    MeshDistanceField.h
    MeshDistanceField.cpp
    MeshSDFBake.cpp
    MeshSDFBake.h
    MeshGPISLOD.h
    MeshSpatialFit.h
    MeshSpatialFit.cpp
    MeshACFPairs.h
    MeshACFPairs.cpp
    MeshMaterialBake.h
    MeshMaterialBake.cpp
    VDBAssetWriter.h
    MountainGPISBake.h
    MountainGPISBake.cpp
    MountainGPISFit.h
    MountainGPISVolume.h
    MountainGPISVolume.cpp
    UnifiedGPISField.cpp
    UnifiedGPISField.h
    StationaryCloudLUT.inl
    SdfField.slang
    LenticularWeave.slang
    JointGrid.slang
    JointMaterial.slang
    GPISCameraRay.slang
    MeshSurfaceUV.slang
    SunriseLighting.slang
    CubicCrossing.slang
    LatticeNoise.slang
    Intersection.slang
    UnifiedGPIS.slang
    AdaptiveLattice.slang
    AdaptiveNodes.slang
    OctreeBounds.slang
    MultiscaleACF.slang
    TwoLevelBlend.slang
    TwoLevelLattice.slang
    DensityFirst.slang
    DensityLighting.slang
)
set_target_properties(GPISDensityStorage PROPERTIES POSITION_INDEPENDENT_CODE ON)
# OpenEXR's interface provides the codec library search paths at final DLL link time.
target_link_libraries(GPISDensityStorage PRIVATE Falcor assimp PUBLIC OpenVDB OpenEXR)
target_copy_shaders(GPISDensityStorage RenderPasses/LatticeGPIS)
target_source_group(GPISDensityStorage "RenderPasses")

add_plugin(LatticeGPISPass)
target_sources(LatticeGPISPass PRIVATE
    LatticeGPISPass.h
    LatticeGPISPass.cpp
    LatticeGPIS.cs.slang
    StatisticalGuides.slang
    Macrofacet.slang
    ShaderballLighting.slang
    MacrofacetMajorants.cs.slang
    MacrofacetDelta.slang
    MacrofacetGPIS.cs.slang
    MacrofacetGPISPass.h
    MacrofacetGPISPass.cpp
    ReCacheGPISPass.h
    ReCacheGPISPass.cpp
    ReCacheLayout.h
    ReCacheLayout.cpp
    ReCacheCommon.slang
    ReCacheConvolution.slang
    March3D.slang
    FCCField.h
    FCCField.cpp
    FCCSparseLayout.h
    FCCSparseLayout.cpp
    FCCBasis.slang
    FCCRefine.slang
    FCCNoise.slang
    FCCGenerate.cs.slang
    FCCFlags.cs.slang
    FCCTraversal.slang
    ReCacheSetup.cs.slang
    ReCacheCorners.cs.slang
    ReCacheFlags.cs.slang
    ReCacheTrace.cs.slang
    FlatWeavePass.h
    FlatWeavePass.cpp
    FlatWeave.cs.slang
    GPISBSDF.slang
    BakedGPISPass.cpp
    BakedGPISPass.h
    BakedGPIS.cs.slang
    BakedLatticeNoise.slang
    ClipmapVoxelView.slang
    CloudGPIS.slang
    DensityGPIS.slang
    SdfField.h
    SdfField.cpp
    TabulatedGPIS.h
    TabulatedGPIS.cpp
    AdaptiveLattice.cpp
    TabulatedGPISFormat.h
    ClassifyTabulatedGPIS.cs.slang
    BuildOctreeBounds.cs.slang
    BakeShaderball.cs.slang
)

target_link_libraries(LatticeGPISPass PRIVATE GPISDensityStorage)
target_copy_shaders(LatticeGPISPass RenderPasses/LatticeGPIS)
target_source_group(LatticeGPISPass "RenderPasses")
