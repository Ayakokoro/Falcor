"""Isolated instrumentation only. Select a precomputed VBM1 in the existing
buffer between passes. The production mask query and BRDF remain untouched."""
import build as b
import sys,shutil
b.work=b.repo/'build/moana-mask-bvh'
b.obj=b.work/'src'
b.runtime=b.work/'runtime'
b.shader=b.runtime/'shaders/RenderPasses/Voxelization'
if '--deploy' not in sys.argv:
    shutil.copytree(b.src,b.obj,dirs_exist_ok=True)
    b.patch(b.obj/'RayMarchingPass.h',[('uint32_t mMaskLobe = 0;', '''uint32_t mMaskLobe = 0;
    uint32_t mVariant = 0, mResidentVariant = 0, mStudyLight = 0;
    bool mNewPatch = false;''')])
    b.patch(b.obj/'RayMarchingPass.cpp',[
        ('props["internalVisibilityMode"] = mInternalVisibilityMode;', '''props["internalVisibilityMode"] = mInternalVisibilityMode;
    props["maskVariant"] = mVariant;
    props["studyLight"] = mStudyLight;'''),
        ('const uint32_t visibility = props.get("internalVisibilityMode", mInternalVisibilityMode);','''const uint32_t visibility = props.get("internalVisibilityMode", mInternalVisibilityMode);
    mVariant = props.get("maskVariant", mVariant);
    mStudyLight = props.get("studyLight", mStudyLight);
    mMaskIncidentDirection = props.get("studyDirection", mMaskIncidentDirection);
    mNewPatch = props.get("newPatch", mNewPatch);
    mFrameIndex = props.get("studySeed", mFrameIndex);'''),
        ('cb["frameIndex"] = mFrameIndex;', '''cb["frameIndex"] = mFrameIndex;
        cb["studyLight"]=mStudyLight;
        cb["studyPatch"]=mNewPatch;
        static_assert(sizeof(VisibilityMask::Data)==68);
        if(mVariant!=mResidentVariant) {
            FALCOR_CHECK(mVariant<=2 && mVisibilityMaskBuffers.size()==1, "Single prototype test only");
            auto root=std::filesystem::path(std::getenv("MASK_VARIANTS"));
            const char* sub[]={"mask","paired","bvh"};
            const auto fingerprint=VisibleMaterialFile::fingerprint((root/"mask"/"cluster.bin").string());
            auto buffer=mVisibilityMaskBuffers.at(0);
            uint32_t count=buffer->getElementCount()/VisibilityMask::WordsPerRecord;
            FALCOR_CHECK(count>0 && count*sizeof(VisibilityMask::Data)==buffer->getSize(), "Invalid mask buffer");
            auto masks=VisibilityMaskFile::read((root/sub[mVariant]/"cluster.bin.vbm").string(),count,fingerprint);
            pRenderContext->updateBuffer(buffer.get(),masks.data(),0,masks.size()*sizeof(VisibilityMask::Data));
            mResidentVariant=mVariant;
            std::cout << "Study loaded " << sub[mVariant] << " " << count << " mask records" << std::endl;
        }''')])
    b.compile_objects()
b.install_runtime()
b.patch(b.shader/'RayMarching.ps.slang',[
    ('uint maskLobe;', 'uint maskLobe;\n    uint studyLight;\n    bool studyPatch;'),
    ('bool valid = sampleSceneLight(posW, v, surface, sg, ls);\n\n    if (!valid || ls.pdf', '''bool valid = true;
    if(studyLight==0) valid=sampleSceneLight(posW,v,surface,sg,ls);
    else {
        ls.l=maskIncidentDirection;
        ls.lightColor=float3(Pi); ls.pdf=1.f; ls.distance=-1.f;
        ls.h=normalizeSafe(ls.l+v);
    }
    if (!valid || ls.pdf'''),
    ('float4 renderBackground(float3 direction)\n{','float4 renderBackground(float3 direction)\n{\n    if(studyLight!=0) return 0;'),
    ('float3 oceanEnvironment(float3 direction)\n{','float3 oceanEnvironment(float3 direction)\n{\n    if(studyLight!=0) return 0;'),
    ('uint2 pixel = uint2(texCoord * pixelCount);','''uint2 pixel = uint2(texCoord * pixelCount);
    uint2 origin=studyPatch?uint2(864,224):uint2(736,352);
    if(pixelCount.x==1280 && (any(pixel<origin) || any(pixel>=origin+uint2(128,96)))) return psOut;''')])
