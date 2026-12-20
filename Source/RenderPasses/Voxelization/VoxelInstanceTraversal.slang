#pragma once

float worldCellLength(HitResult hit, float3 direction)
{
#if USE_COAST_MESH || USE_SCENE_MESH
    if (hit.nodeSize == 0) return 0.f;
#endif
    VoxelInstance inst = voxelInstances[hit.placement.instanceID];
    return voxelPrototypes[hit.placement.prototypeID].originAndPitch.w / length(inst.toLocal(direction,0));
}

// Local cells per world unit across the ray cone. Use the same largest
// transverse stretch for LOD selection and the footprint diagnostic.
float instanceRadialRate(VoxelInstance inst, float3 direction, float pitch)
{
    float3 axisU, axisV;
    buildTBN(axisU, axisV, direction);
    float3 u = inst.toLocal(axisU, 0) / pitch;
    float3 v = inst.toLocal(axisV, 0) / pitch;
    float uu = dot(u, u), vv = dot(v, v), uv = dot(u, v);
    return sqrt(0.5f * (uu + vv + length(float2(uu - vv, 2.f * uv))));
}

// Each candidate traces its local tree in cell units. The shared segment and cursor
// order actual ellipsoid hits in world ray units, including overlapping instances.
HitResult traceInstanceScene(InstanceRay ray, float limit, HitResult cursor, RayCone cone,
                             int fixedLod, OctreeQuery mode, float shadowSample, out float coverage, bool submerged = false)
{
    HitResult best = {};
    coverage = 0.0f;
#if STOCHASTIC_TRAVERSAL
    // Null events stay on the same segment. Water and scattered rays need
    // fresh decisions even if their reflection counters are identical.
    if (mode == OctreeQuery::FirstHit && !cursor.hit)
        segmentSeed = jenkinsHash(segmentSeed + 1u);
#endif
    RayDesc desc;
    desc.Origin = ray.origin;
    desc.Direction = ray.direction;
    desc.TMin = cursor.hit ? max(0.0f,cursor.placement.t * (1.0f-2e-6f)) : 0.0f;
    desc.TMax = ray.primary ? length(ray.cameraEnd-ray.origin) : 3.402823466e38f;
    if (limit >= 0.0f) desc.TMax = min(desc.TMax,limit);
    if (desc.TMax <= desc.TMin) return best;

#if USE_OCEAN_MESH
    OceanHit ocean = {};
    uint meshMask = oceanEnabled ? kWaterMask : 0u;
#if USE_COAST_MESH
    // Direct-light shadows pass through water in the M1 reference, but
    // opaque ground must still shadow both vegetation and other coast faces.
    if (mode == OctreeQuery::Shadow && intersectMesh(desc, kCoastMask).t > 0.f)
    {
        best.hit = true;
        best.placement.instanceID = kCoastInstance;
        return best;
    }
    meshMask |= kCoastMask;
#endif
    if (meshMask != 0 && mode == OctreeQuery::FirstHit && drawMode == ABSDFDrawMode::Default)
    {
        if (cursor.hit) ocean = cursor.placement.ocean;
        else ocean = intersectBoundary(desc, meshMask, submerged);
        if (ocean.t > 0) desc.TMax = ocean.t;
    }
#elif USE_SCENE_MESH
    SceneMeshHit mesh = {};
    if (drawMode == ABSDFDrawMode::Default)
    {
        if (mode == OctreeQuery::Shadow)
        {
            if (intersectSceneMesh(desc, true).t > 0.f)
            {
                best.hit = true;
                best.placement.instanceID = kSceneMeshInstance;
                return best;
            }
        }
        else if (mode == OctreeQuery::FirstHit)
        {
            if (cursor.hit) mesh = cursor.placement.mesh;
            else mesh = intersectSceneMesh(desc, false);
            if (mesh.t > 0.f) desc.TMax = mesh.t;
        }
    }
#endif

    RayQuery<RAY_FLAG_SKIP_TRIANGLES> query;
    query.TraceRayInline(voxelSceneAS, RAY_FLAG_NONE, 255, desc);
    [loop] while (query.Proceed())
    {
        if (query.CandidateType() != CANDIDATE_PROCEDURAL_PRIMITIVE) continue;
        uint id = query.CandidateInstanceID();
        VoxelInstance inst = voxelInstances[id];
        uint assetID = inst.metadata.x;
        VoxelPrototype asset = voxelPrototypes[assetID];
        float pitch = asset.originAndPitch.w;
        float3 start = (inst.toLocal(ray.origin,1)-asset.originAndPitch.xyz)/pitch;
        bool source = ray.sourceSize != 0 && id == ray.sourceInstance;
        if (source) start = ray.sourceCell;
        float3 velocity = inst.toLocal(ray.direction,0)/pitch;
        float rate = length(velocity);
        float3 direction = velocity/rate;
        float3 count = float3(asset.shapeAndDepth.xyz);
        float3 from;
        if (ray.primary)
        {
            // Match the original camera/grid clipping and bias in single-grid renders.
            float3 end = (inst.toLocal(ray.cameraEnd,1)-asset.originAndPitch.xyz)/pitch;
            float2 interval = clip(0.0f,count,start,end);
            if (interval.x < 0.0f) continue;
            float entry = min(interval.x + 1e-6f, (interval.x+interval.y)*0.5f);
            from = start + entry * (end-start);
        }
        else if (source)
        {
            // Use the same source-cell departure as a single-grid shadow/reflection.
            // Other TLAS candidates still start at the world origin of the new ray.
            from = start;
        }
        else
        {
            float2 x = intersect(0.0f,count.x,start.x,direction.x);
            float2 y = intersect(0.0f,count.y,start.y,direction.y);
            float2 z = intersect(0.0f,count.z,start.z,direction.z);
            float entry = max(0.0f,max(x.x,max(y.x,z.x)));
            float exit = min(x.y,min(y.y,z.y));
            if (exit < entry) continue;
            from = start + direction*entry;
        }
        float entryT = max(0.0f,dot(from-start,direction)/rate);
        float currentLimit = mode == OctreeQuery::FirstHit && best.hit ?
            min(desc.TMax,best.placement.t+max(abs(best.placement.t)*2e-6f,1e-8f)) : desc.TMax;
        if (entryT > currentLimit) continue;
        LocalGridQuery job = {};
        job.instanceID = id;
        job.prototypeID = assetID;
        job.firstBuffer = inst.metadata.y;
        job.firstSplitSize = inst.metadata.z;
        job.nodeBase = inst.metadata.w;
        job.anchorCell = start;
        job.cellsPerWorldUnit = rate;
        job.cursorT = cursor.hit ? cursor.placement.t : -1.0f;
        job.cursorInstance = cursor.placement.instanceID;
        job.cursorPayload = cursor.payload;
#if STOCHASTIC_TRAVERSAL
        job.view = normalize(inst.toLocal(-ray.direction, 0));
#endif
        float localCoverage;
        float threshold = mode == OctreeQuery::Shadow ? saturate((shadowSample-coverage)/max(1.0f-coverage,1e-30f)) : 0.0f;
        // -1 is the single-tree unlimited-distance convention.
        float localLimit = currentLimit < 1e30f ? max((currentLimit-entryT)*rate,1e-8f) : -1.0f;
        int localLod = fixedLod;
        if (asset.resources.y == 0)
            localLod = 0;
        else if (ray.inheritedWidth > 0)
            localLod = clamp(int(round(log2(rate*ray.inheritedWidth))),0,int(asset.resources.y));
        // Fixed and inherited LODs need no transverse footprint calculation.
        RayCone localCone = {};
        if (localLod < 0 && forcedLOD < 0)
        {
            float radialRate = instanceRadialRate(inst, ray.direction, pitch);
            localCone.tanHalfAngle = cone.tanHalfAngle * radialRate / rate;
            localCone.bias = (ray.radius + entryT*cone.tanHalfAngle) * radialRate;
            // Camera and specular ocean segments have no originating voxel.
            if (ray.sourceSize == 0) localCone = primaryLodCone(localCone);
        }
        HitResult hit = traceOctree(job, from,direction,localLimit,source ? ray.sourceSize : 0,localCone,0,localLod,
                                    mode,localCoverage,threshold,0,ray.sourceMin,cursor.hit);
#if STOCHASTIC_TRAVERSAL
        if (mode == OctreeQuery::FirstHit && rejectionBound > maxTransmission) return (HitResult)0;
#endif
        if (mode != OctreeQuery::FirstHit)
            coverage += (1.0f-coverage) * localCoverage;
        if (hit.hit)
        {
            hit.placement.instanceID = id;
            hit.placement.prototypeID = assetID;
            hit.placement.segment = ray;
            if (mode == OctreeQuery::Shadow) return hit;
            if (!best.hit || hit.placement.t < best.placement.t ||
                (hit.placement.t == best.placement.t && id < best.placement.instanceID))
            {
                best = hit;
                // Keep coincident candidates eligible for deterministic instance-ID tie breaking.
                float bound = hit.placement.t+max(abs(hit.placement.t)*2e-6f,1e-8f);
                if (mode == OctreeQuery::FirstHit && bound > desc.TMin && bound < query.CommittedRayT())
                    query.CommitProceduralPrimitiveHit(bound);
            }
        }
    }
#if USE_OCEAN_MESH
    if (ocean.t > 0 && (!best.hit || best.placement.t >= ocean.t))
    {
        best = (HitResult)0;
        best.hit = true;
        best.placement.instanceID = kOceanInstance;
#if USE_COAST_MESH
        if (ocean.triangle >= coastFirstTriangle) best.placement.instanceID = kCoastInstance;
#endif
        best.placement.t = ocean.t;
        best.placement.segment = ray;
    }
    best.placement.ocean = ocean;
#elif USE_SCENE_MESH
    if (mesh.t > 0.f && (!best.hit || best.placement.t >= mesh.t))
    {
        best = (HitResult)0;
        best.hit = true;
        best.placement.instanceID = kSceneMeshInstance;
        best.placement.t = mesh.t;
        best.placement.segment = ray;
    }
    best.placement.mesh = mesh;
#endif
    return best;
}

InstanceRay outgoingInstanceRay(HitResult hit, float3 direction, float3 biasW, float radius)
{
    InstanceRay ray = {};
#if USE_COAST_MESH
    if (hit.placement.instanceID == kCoastInstance)
    {
        CoastPoint pt = coastPoint(hit.placement.ocean, -hit.placement.segment.direction);
        ray.origin = computeRayOrigin(pt.p, pt.ng);
        ray.direction = direction;
        ray.radius = radius;
        return ray;
    }
#elif USE_SCENE_MESH
    if (hit.placement.instanceID == kSceneMeshInstance)
    {
        VertexData vertex = gScene.getVertexData(hit.placement.mesh.triangle);
        float3 ng = vertex.faceNormalW;
        if (dot(ng, hit.placement.segment.direction) > 0.f) ng = -ng;
        ray.origin = computeRayOrigin(vertex.posW, ng);
        ray.direction = direction;
        ray.radius = radius;
        return ray;
    }
#endif
    VoxelPrototype asset = voxelPrototypes[hit.placement.prototypeID];
    VoxelInstance inst = voxelInstances[hit.placement.instanceID];
    float pitch = asset.originAndPitch.w;
    ray.origin = inst.toWorld(asset.originAndPitch.xyz + hit.cell*pitch,1) + biasW;
    ray.sourceCell = hit.cell + inst.toLocal(biasW,0)/pitch;
    ray.direction = direction;
    ray.sourceSize = hit.nodeSize;
    ray.sourceInstance = hit.placement.instanceID;
    ray.sourceMin = hit.nodeMinCell;
    ray.radius = radius;
    return ray;
}

HitResult traceNextSurface(HitResult hit, float3 direction, RayCone cone, bool straightThrough, bool submerged)
{
    InstanceRay ray = straightThrough ? hit.placement.segment : outgoingInstanceRay(hit,direction,0,cone.bias);
    if (!straightThrough && reflectionLodMode == 0u)
        ray.inheritedWidth = worldCellLength(hit,direction)*hit.nodeSize;
    float unused;
    return traceInstanceScene(ray,-1.0f,straightThrough ? hit : (HitResult)0,cone,-1,OctreeQuery::FirstHit,0,unused,submerged);
}

float calcLightVisibility(HitResult hit, float3 direction, float3 normal, float distance, RayCone cone,
                          inout UniformSampleGenerator sg, bool lit = true)
{
    float3 biasW = normal*shadowBias;
    InstanceRay ray = outgoingInstanceRay(hit,direction,biasW,cone.bias);
#if USE_COAST_MESH
    if (hit.placement.instanceID == kCoastInstance)
    {
        CoastPoint pt = coastPoint(hit.placement.ocean, -hit.placement.segment.direction);
        biasW = ray.origin - pt.p;
        // Mirror the coast evaluator. Smooth normals can face below the geometric horizon.
        if (drawMode == ABSDFDrawMode::Default)
            lit = dot(pt.ng, direction) > 0.f && dot(pt.ns, direction) > 0.f;
    }
#elif USE_SCENE_MESH
    if (hit.placement.instanceID == kSceneMeshInstance)
        biasW = ray.origin - gScene.getVertexData(hit.placement.mesh.triangle).posW;
#endif
    float limit = -1.0f;
    if (distance >= 0.0f)
    {
        limit = distance - dot(biasW,direction) - 2.0f*worldCellLength(hit,direction);
        if (limit <= 0) return 1;
    }
    ray.inheritedWidth = worldCellLength(hit,direction)*hit.nodeSize;
    float coverage;
    float sample = 0;
#if CHECK_COVERAGE
    sample = sampleNext1D(sg);
#endif
    // Reject only after the finite-light checks and the original coverage draw.
    // Later bounces must see the same shadow samples.
    if (!lit) return 0.f;
    // Mesh hits have nodeSize == 0. Use cone-based LOD for those shadow rays.
    int lod = hit.nodeSize > 0 ? (int)firstbithigh(hit.nodeSize) : -1;
    HitResult blocker = traceInstanceScene(ray,limit,(HitResult)0,cone,lod,
                                          OctreeQuery::Shadow,sample,coverage);
    return blocker.hit ? 0 : 1;
}
