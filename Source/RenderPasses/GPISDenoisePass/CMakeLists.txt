add_plugin(GPISDenoisePass)

target_sources(GPISDenoisePass PRIVATE
    GPISDenoisePass.cpp
    Accumulate.cs.slang
    Filter.cs.slang
)

target_copy_shaders(GPISDenoisePass RenderPasses/GPISDenoisePass)
target_source_group(GPISDenoisePass "RenderPasses")

