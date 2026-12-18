"""Construct an isolated copy of the Mogwai plugin and shader runtime for the six-shrub test."""
import concurrent.futures, pathlib, re, shutil, subprocess, sys
from pathlib import Path
here=Path(__file__).resolve().parent
repo=here.parents[2]
build=repo/'build/windows-ninja-msvc'
transfer='--transfer' in sys.argv
work=repo/('build/moana-transfer' if transfer else 'build/moana-joint')
runtime=work/'runtime'
src=repo/'Source/RenderPasses/Voxelization'
obj=work/'src'
obj.mkdir(parents=True,exist_ok=True)
shader=runtime/'shaders/RenderPasses/Voxelization'
def patch(p,changes):
    s=p.read_text(encoding='utf8')
    for a,b in changes:
        assert s.count(a)==1,(a,s.count(a))
        s=s.replace(a,b)
    p.write_text(s,encoding='utf8')
def plugin():
    shutil.copytree(src,obj,dirs_exist_ok=True)
    patch(obj/'RayMarchingPass.h',[('uint32_t mMaskLobe = 0;', '''uint32_t mMaskLobe = 0;
    uint32_t mJointMode = 0, mJointLight = 0;
    ref<Buffer> mJoint;
    ref<Texture> mBasis;
    ref<Sampler> mLinearJoint;''')])
    patch(obj/'RayMarchingPass.cpp',[
        ('props["internalVisibilityMode"] = mInternalVisibilityMode;', '''props["internalVisibilityMode"] = mInternalVisibilityMode;
    props["jointMode"] = mJointMode;
    props["jointLight"] = mJointLight;'''),
        ('const uint32_t visibility = props.get("internalVisibilityMode", mInternalVisibilityMode);','''const uint32_t visibility = props.get("internalVisibilityMode", mInternalVisibilityMode);
    mJointMode = props.get("jointMode", mJointMode);
    mJointLight = props.get("jointLight", mJointLight);
    mFrameIndex = props.get("jointSeed", mFrameIndex);'''),
        ('cb["frameIndex"] = mFrameIndex;', '''cb["frameIndex"] = mFrameIndex;
        if(!mJoint) {
            auto root = std::filesystem::path(std::getenv("JOINT_FIT"));
            auto data = root/"gpu.bin";
            std::vector<float> xs(std::filesystem::file_size(data)/4);
            std::ifstream stream(data, std::ios::binary);
            stream.read(reinterpret_cast<char*>(xs.data()),xs.size()*4);
            FALCOR_CHECK(stream.good() && xs.size()>=32 && size_t(xs[12])*(xs[13]>0 ? 2u+size_t(xs[13]) : 69u)+32==xs.size(), "Invalid fit buffer.");
            FALCOR_CHECK(mLobeBuffers.size()==1 && mLobeBuffers[0]->getElementCount()==uint32_t(xs[12]), "Grid and joint data must match.");
            mJoint = mpDevice->createStructuredBuffer(4, uint32_t(xs.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, xs.data());
            std::vector<uint16_t> lut(32*32*32*4);
            std::ifstream f(root/"lut.f16",std::ios::binary);
            f.read(reinterpret_cast<char*>(lut.data()),lut.size()*2);
            FALCOR_CHECK(f.good(),"Missing basis LUT.");
            mBasis = mpDevice->createTexture3D(32,32,32,ResourceFormat::RGBA16Float,1,lut.data());
            Sampler::Desc sd;
            sd.setFilterMode(TextureFilteringMode::Linear,TextureFilteringMode::Linear,TextureFilteringMode::Point)
            .setAddressingMode(TextureAddressingMode::Clamp,TextureAddressingMode::Clamp,TextureAddressingMode::Clamp);
            mLinearJoint=mpDevice->createSampler(sd);
        }
        var["jointData"]=mJoint;
        var["jointBasis"]=mBasis;
        var["jointSampler"]=mLinearJoint;
        cb["jointMode"]=mJointMode;
        cb["jointLight"]=mJointLight;''')])
    compile_objects()

def compile_objects():
    commands=subprocess.check_output([str(repo/'tools/.packman/ninja/ninja.exe'),'-f','build-Release.ninja','-t','commands','Voxelization'],cwd=build,text=True).splitlines()
    def compile_one(line):
        name=Path(line.split(' -c ')[-1]).name
        assert name.endswith('.cpp')
        line=re.sub(r'/Fo\S+',lambda m:'/Fo'+str(obj/(name+'.obj')),line)
        line=re.sub(r'/Fd\S+',lambda m:'/Fd'+str(obj/(name+'.pdb')),line)
        line=line.replace('/showIncludes','').split(' -c ')[0]+' -c '+str(obj/name)
        subprocess.run(line,cwd=build,check=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(compile_one,commands[-6:-1]))
    link=commands[-1].split(' -- ')[1].split('  &&')[0]
    link=re.sub(r'\S+\\([^\\ ]+\.cpp\.obj)',lambda m:str(obj/m[1]),link)
    for flag,ext in (('out','dll'),('implib','lib'),('pdb','pdb')):
        link=re.sub('/'+flag+r':\S+',lambda m:'/'+flag+':'+str(obj/('Voxelization.'+ext)),link)
    subprocess.run(link,cwd=build,check=True)
def install_runtime():
    runtime.mkdir(exist_ok=True)
    if not (runtime/'.copied').exists():
        for item in (build/'bin/Release').iterdir():
            if item.is_dir() and item.name in {'D3D12','data','plugins','python','pythondist','scripts','shaders','usd'}:
                shutil.copytree(item,runtime/item.name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.pdb','__pycache__','*.log','*.pyc'))
            if item.is_file() and (item.suffix.lower() in {'.dll','.manifest'} or item.name in {'Mogwai.exe','settings.json'}):
                shutil.copy2(item,runtime/item.name)
        (runtime/'.copied').touch()
    shutil.copy2(obj/'Voxelization.dll',runtime/'plugins/Voxelization.dll')
    for p in src.rglob('*.slang'):
        shutil.copy2(p,shader/p.relative_to(src))
def deploy():
    install_runtime()
    shutil.copy2(here/'Joint.slang',shader/'Joint.slang')
    patch(shader/'RayMarching.ps.slang',[
        ('uint maskLobe;', 'uint maskLobe;\n    uint jointLight;\n    uint jointMode;'),
        ('float areaVisibility(HitResult hit, float3 l)', '#include "Joint.slang"\nfloat areaVisibility(HitResult hit, float3 l)'),
        ('if (internalVisibilityMode == 3)\n        return surface.eval','if (jointMode > 0) return jointSurface(surface, hit, l, v, h);\n    if (internalVisibilityMode == 3)\n        return surface.eval'),
        ('bool valid = sampleSceneLight(posW, v, surface, sg, ls);\n\n    if (!valid || ls.pdf', '''bool valid = true;
    if (jointLight == 0) valid = sampleSceneLight(posW, v, surface, sg, ls);
    else {
        ls.l = jointDirection(jointLight);
        ls.lightColor = float3(Pi); ls.pdf = 1.f; ls.distance = -1.f;
        ls.h = normalizeSafe(ls.l + v);
    }
    if (!valid || ls.pdf'''),
        ('float4 renderBackground(float3 direction)\n{','float4 renderBackground(float3 direction)\n{\n    if(jointLight!=0) return 0;'),
        ('float3 oceanEnvironment(float3 direction)\n{','float3 oceanEnvironment(float3 direction)\n{\n    if(jointLight!=0) return 0;'),
        ('uint2 pixel = uint2(texCoord * pixelCount);','''uint2 pixel = uint2(texCoord * pixelCount);
    if(any(pixel < uint2(736,352)) || any(pixel >= uint2(864,448))) return psOut;''')])
    if transfer:
        # Native directional light for the standalone assets. Index 1..3 selects
        # the corresponding independent BVH probe, without overriding the light.
        patch(shader/'RayMarching.ps.slang',[
            ('if (jointLight == 0) valid = sampleSceneLight','if (jointLight <= 3) valid = sampleSceneLight'),
            ('if(any(pixel < uint2(736,352)) || any(pixel >= uint2(864,448))) return psOut;',
             '''if(pixelCount.x==1280 && (any(pixel < uint2(jointData[24],jointData[25])) ||
                 any(pixel >= uint2(jointData[26],jointData[27])))) return psOut;''')])
        patch(shader/'Joint.slang',[
            ('float3 vc=jointDirection(0);','float3 vc=v;'),
            ('c=jointRaw(32+count*2+k*67,l);','c=transferRaw(32+count*2+k*uint(jointData[13]),l,vc);'),
            ('float3 jointSurface(', (here/'Transfer.slang').read_text(encoding='utf8')+'\nfloat3 jointSurface(')])
if __name__=='__main__':
    if '--deploy' not in sys.argv: plugin()
    if '--plugin' not in sys.argv: deploy()
