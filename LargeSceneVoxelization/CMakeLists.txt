cmake_minimum_required(VERSION 3.20)
project(LargeSceneVoxelization
    DESCRIPTION "Large-scene voxelization with optional GPU baking"
    LANGUAGES CXX
)

# C++20 for std::popcount, std::bit, designated initializers
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------------------------------------------------------------------------
# Dependencies via FetchContent
# ---------------------------------------------------------------------------
include(FetchContent)

# --- GLM (header-only math library) ---
FetchContent_Declare(glm
    GIT_REPOSITORY  https://github.com/g-truc/glm.git
    GIT_TAG         1.0.1
    GIT_SHALLOW     TRUE
)
FetchContent_MakeAvailable(glm)

# --- stb_image (single-header image loader) ---
FetchContent_Declare(stb
    GIT_REPOSITORY  https://github.com/nothings/stb.git
    GIT_TAG         master
    GIT_SHALLOW     TRUE
)
FetchContent_MakeAvailable(stb)

# --- fmt (optional: nicer logging; falls back to iostream if unavailable) ---
FetchContent_Declare(fmt
    GIT_REPOSITORY  https://github.com/fmtlib/fmt.git
    GIT_TAG         10.2.1
    GIT_SHALLOW     TRUE
)
set(FMT_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(fmt)

# --- Assimp (FBX / model loading) ---
# Prefer system/vcpkg installation; fall back to FetchContent
find_package(assimp QUIET)
if(NOT assimp_FOUND)
    message(STATUS "assimp not found via find_package, building from source...")
    FetchContent_Declare(assimp
        GIT_REPOSITORY  https://github.com/assimp/assimp.git
        GIT_TAG         v5.4.3
        GIT_SHALLOW     TRUE
    )
    set(ASSIMP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(ASSIMP_BUILD_ASSIMP_TOOLS OFF CACHE BOOL "" FORCE)
    set(ASSIMP_BUILD_ALL_IMPORTERS_BY_DEFAULT OFF CACHE BOOL "" FORCE)
    set(ASSIMP_BUILD_FBX_IMPORTER ON CACHE BOOL "" FORCE)
    set(ASSIMP_BUILD_OBJ_IMPORTER ON CACHE BOOL "" FORCE)
    set(ASSIMP_BUILD_PLY_IMPORTER ON CACHE BOOL "" FORCE)
    set(ASSIMP_BUILD_GLTF_IMPORTER ON CACHE BOOL "" FORCE)
    set(ASSIMP_BUILD_BLEND_IMPORTER ON CACHE BOOL "" FORCE)
    set(ASSIMP_INSTALL OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(assimp)
endif()

# ---------------------------------------------------------------------------
# Shared CPU voxelization/inspection core
# ---------------------------------------------------------------------------
# This is intentionally a static library.  Both executables link the same
# single-node reader and analysis implementation without introducing a DLL
# ABI/export boundary on Windows.
add_library(VoxelizationCore STATIC
    PbrtSceneLoader.cpp
    PbrtSceneLoader.h
    PbrtCurveMesh.h
    VoxelizationCore.cpp
    VoxelizationCore.h
)

target_include_directories(VoxelizationCore PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${stb_SOURCE_DIR}           # stb_image.h
    ${glm_SOURCE_DIR}           # GLM header-only
)

target_link_libraries(VoxelizationCore PUBLIC
    fmt::fmt
    assimp
)

# ---------------------------------------------------------------------------
# Executables
# ---------------------------------------------------------------------------
add_executable(LargeSceneVoxelization
    main.cpp
)

add_executable(VoxelizationInspector
    VoxelizationInspector.cpp
)

target_link_libraries(LargeSceneVoxelization PRIVATE VoxelizationCore)
target_link_libraries(VoxelizationInspector PRIVATE VoxelizationCore)

# The baker uses the standalone Slang SDK, independent of Falcor and Mogwai.
set(SLANG_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../external/packman/slang" CACHE PATH "Slang SDK directory")
set(slang_default OFF)
if(EXISTS "${SLANG_ROOT}/include/slang-gfx.h")
    set(slang_default ON)
endif()
option(LSV_ENABLE_SLANG "Build the Slang GPU baking backend" ${slang_default})
target_compile_definitions(LargeSceneVoxelization PRIVATE LSV_HAS_SLANG=$<BOOL:${LSV_ENABLE_SLANG}>)
if(LSV_ENABLE_SLANG)
    target_sources(LargeSceneVoxelization PRIVATE SlangProjection.cpp)
    target_include_directories(LargeSceneVoxelization SYSTEM PRIVATE "${SLANG_ROOT}/include")
    if(WIN32)
        set(slang_libraries "${SLANG_ROOT}/lib/gfx.lib" "${SLANG_ROOT}/lib/slang.lib")
        find_path(LSV_DXC_BIN_DIR dxcompiler.dll
            HINTS "${SLANG_ROOT}/bin" "${SLANG_ROOT}/../dxcompiler/bin/x64"
            DOC "Directory containing dxcompiler.dll and dxil.dll for Slang's D3D12 backend")
        set(slang_runtime "${SLANG_ROOT}/bin/gfx.dll" "${SLANG_ROOT}/bin/slang.dll"
            "${LSV_DXC_BIN_DIR}/dxcompiler.dll" "${LSV_DXC_BIN_DIR}/dxil.dll")
    else()
        set(slang_libraries "${SLANG_ROOT}/lib/libgfx.so" "${SLANG_ROOT}/lib/libslang.so")
        set(slang_runtime ${slang_libraries})
        if(EXISTS "${SLANG_ROOT}/lib/libslang-glslang.so")
            list(APPEND slang_runtime "${SLANG_ROOT}/lib/libslang-glslang.so")
        endif()
        set_target_properties(LargeSceneVoxelization PROPERTIES INSTALL_RPATH "$ORIGIN")
    endif()
    foreach(file IN ITEMS "${SLANG_ROOT}/include/slang-gfx.h" ${slang_libraries} ${slang_runtime})
        if(NOT EXISTS "${file}")
            message(FATAL_ERROR "Missing Slang GPU dependency: ${file}. Check SLANG_ROOT or configure with -DLSV_ENABLE_SLANG=OFF.")
        endif()
    endforeach()
    message(STATUS "Slang GPU baking enabled with SDK ${SLANG_ROOT}")
    target_link_libraries(LargeSceneVoxelization PRIVATE ${slang_libraries})
    set(shaders "${CMAKE_CURRENT_SOURCE_DIR}/TriangleClip.cs.slang"
                "${CMAKE_CURRENT_SOURCE_DIR}/PrimitiveProjection.cs.slang"
                "${CMAKE_CURRENT_SOURCE_DIR}/PolygonProjection.cs.slang"
                "${CMAKE_CURRENT_SOURCE_DIR}/VisibleMaterial.cs.slang"
                "${CMAKE_CURRENT_SOURCE_DIR}/VisibilityMask.cs.slang"
                "${CMAKE_CURRENT_SOURCE_DIR}/VisibleBakeShared.slang")
    # Also deploy shader-only edits when the executable is already up to date.
    add_custom_target(SlangProjectionRuntime
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:LargeSceneVoxelization>/shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${shaders} "$<TARGET_FILE_DIR:LargeSceneVoxelization>/shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${slang_runtime} "$<TARGET_FILE_DIR:LargeSceneVoxelization>"
        VERBATIM)
    add_dependencies(LargeSceneVoxelization SlangProjectionRuntime)
    install(FILES ${shaders} DESTINATION bin/shaders)
    install(FILES ${slang_runtime} DESTINATION bin)
endif()

target_include_directories(LargeSceneVoxelization PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${stb_SOURCE_DIR}
    ${glm_SOURCE_DIR}
)

target_include_directories(VoxelizationInspector PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# ---------------------------------------------------------------------------
# Compiler options
# ---------------------------------------------------------------------------
if(MSVC)
    foreach(target VoxelizationCore LargeSceneVoxelization VoxelizationInspector)
        target_compile_options(${target} PRIVATE
        /W3 /MP /arch:AVX2 /fp:fast
        $<$<CONFIG:Release>:/O2 /GL>
        $<$<CONFIG:Debug>:/Od /Zi>
        )
    endforeach()
    foreach(target LargeSceneVoxelization VoxelizationInspector)
        target_link_options(${target} PRIVATE
        $<$<CONFIG:Release>:/LTCG>
        )
    endforeach()
else()
    foreach(target VoxelizationCore LargeSceneVoxelization VoxelizationInspector)
        target_compile_options(${target} PRIVATE
        -Wall -Wextra -march=native -ffast-math
        $<$<CONFIG:Release>:-O3 -flto>
        $<$<CONFIG:Debug>:-O0 -g>
        )
    endforeach()
endif()

# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------
install(TARGETS LargeSceneVoxelization VoxelizationInspector RUNTIME DESTINATION bin)

include(CTest)
if(BUILD_TESTING)
    add_executable(ProjectionTests tests/ProjectionTests.cpp)
    target_link_libraries(ProjectionTests PRIVATE VoxelizationCore)
    # Match production floating-point optimization when checking compatibility.
    if(MSVC)
        target_compile_options(ProjectionTests PRIVATE /W3 /arch:AVX2 /fp:fast $<$<CONFIG:Release>:/O2>)
    else()
        target_compile_options(ProjectionTests PRIVATE -Wall -Wextra -march=native -ffast-math $<$<CONFIG:Release>:-O3>)
    endif()
    add_test(NAME ProjectionUnit COMMAND ProjectionTests)
    add_executable(VisibilityMaskTests tests/VisibilityMaskTests.cpp)
    target_link_libraries(VisibilityMaskTests PRIVATE VoxelizationCore)
    add_test(NAME VisibilityMaskUnit COMMAND VisibilityMaskTests ${CMAKE_CURRENT_BINARY_DIR}/visibility-unit)
    add_executable(InspectorTests tests/InspectorTests.cpp)
    target_link_libraries(InspectorTests PRIVATE VoxelizationCore)
    add_test(NAME InspectorUnit COMMAND InspectorTests)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME CpuMultilevelClipPipeline
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_multilevel_clip.py
                $<TARGET_FILE:LargeSceneVoxelization> ${CMAKE_CURRENT_BINARY_DIR}/cpu-multilevel-clip-pipeline)
        option(LSV_TEST_SLANG_GPU "Run the Slang integration tests on a physical GPU" OFF)
        if(LSV_ENABLE_SLANG AND LSV_TEST_SLANG_GPU)
            add_test(NAME SlangClipPipeline
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_slang_clip.py
                    $<TARGET_FILE:LargeSceneVoxelization> ${CMAKE_CURRENT_BINARY_DIR}/slang-clip-pipeline)
            add_test(NAME SlangProjectionPipeline
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_slang_projection.py
                    $<TARGET_FILE:LargeSceneVoxelization> ${CMAKE_CURRENT_BINARY_DIR}/slang-projection-pipeline)
        endif()
        add_test(NAME GridLayoutPipeline
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_grid_layout.py
                $<TARGET_FILE:LargeSceneVoxelization> ${CMAKE_CURRENT_BINARY_DIR}/grid-layout-pipeline)
        add_test(NAME VisibilityPipeline
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_visibility_pipeline.py
                $<TARGET_FILE:LargeSceneVoxelization> ${CMAKE_CURRENT_BINARY_DIR}/visibility-pipeline
                $<TARGET_FILE:VoxelizationInspector>)
        add_test(NAME PbrtPipeline
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_pbrt_pipeline.py
                $<TARGET_FILE:LargeSceneVoxelization> ${CMAKE_CURRENT_BINARY_DIR})
    endif()
endif()

# ---------------------------------------------------------------------------
# Post-build: copy assimp DLL to output directory
# ---------------------------------------------------------------------------
if(assimp_BINARY_DIR AND WIN32)
    foreach(target LargeSceneVoxelization VoxelizationInspector)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${assimp_BINARY_DIR}/bin/$<CONFIG>/assimp-vc143-mt.dll"
                "$<TARGET_FILE_DIR:${target}>"
            COMMENT "Copying assimp DLL to output directory"
        )
    endforeach()
endif()
