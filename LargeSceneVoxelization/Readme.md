example use

## PBRT v4 三角网格

CPU 烘焙器可读取 `.pbrt` 中的 `Include`、`Import`、静态变换、对象实例、`plymesh`、`trianglemesh` 和 `curve`。场景入口用 `WorldBegin` 开始定义世界。`--pbrt-root` 指定相对资产路径的基准，默认使用入口文件所在目录。默认要求常量 RGB 的 `diffuse` 材质。`--pbrt-diffuse-fallback` 可将其余材质转换为常量漫反射，并跳过纹理透明度和位移效果。

加载器按曲线宽度自适应采样二次或三次 Bézier 和均匀 B 样条。`cylinder` 细分为八边形管，`ribbon` 使用源文件的法线生成条带，`flat` 用两条固定交叉的条带近似 PBRT 随入射射线转向的形状。相邻且共用材质、变换和对象的曲线合并为一个三角网格，实例与各层 LOD 复用同一份几何。

大型实例场景可使用 `--pbrt-instanced`，逐个烘焙已摆放的 `ObjectBegin` 原型和直接放在世界里的网格，生成 `RayMarchingPass` 可读取的 `voxelScene` JSON。`-r` 和 `--min-resolution` 此时作用于各原型的局部网格。

整景使用单一世界网格时，`--clip-tile-size N` 可按八叉树对齐切块。`N` 是以叶体素计的边长，须为 2 的幂。烘焙器先找出全局占用，再裁剪、合并和分析每块的每一层。跨块三角形使用原坐标裁剪到相应节点。对 `-r 1024 --lod-levels 3`，实际块边长最小为 8，和最粗 LOD 的格子对齐。CPU 投影可使用 `--tile-workers N` 同时处理多块，并在这些块之间分配分析线程。默认同时处理一块。所有分块最终写入同一份网格。使用 `--clean` 及时释放分块的中间文件，使用 `--max-polygons-per-node 0` 取消节点多边形上限。原场景几何和全局八叉树仍保存在 RAM 中，临时空间取决于正在处理的分块。

长时间的 CPU 分块烘焙可加 `--tile-checkpoints <目录>`。每块的所有 LOD 拟合完后会写入一份存档。重试时用同一个可执行文件、场景、目录和烘焙参数。程序会重新统计占用并构建八叉树，再恢复校验通过的块，缺失或损坏的块会重新拟合。可减小 `--tile-workers` 来降低并行内存用量。显式指定的存档目录会在 `--clean` 后保留。

### 只烘焙一个空间区域

使用 `-r N --grid-block D X Y Z --clip-tile-size T` 时，先按原场景的完整包围盒确定全局立方网格，再沿三轴各等分成 D 份。D 是 2 的幂，X、Y、Z 从 0 开始。选中区域的每条边有向上取整至 2 的幂后的 N 除以 D 个基础体素。每个区域单独写为一棵带世界坐标原点的八叉树，空区域不会生成网格。T 只控制区域内部的工作块大小。跨界的三角形按原始顶点裁剪，区域外的实例在展开前排除。

例如 `-r 8192 --grid-block 16 4 5 14 --clip-tile-size 16 -l 3` 仅烘焙编号 (4,5,14) 的区域，输出 512³、256³、128³ 和 64³ 四层。把细块和原网格放在同一个场景时，先从原网格移除对应区域在所有 LOD 的记录，以免重复求交。

需要与已烘焙网格对齐时，可把上面的 `-r N` 换成 `--grid-layout minX minY minZ pitch N N N`。与 `--grid-block` 同用时，三轴格数必须相等，显式布局需包围全部输入，分块后的边长须容纳所有请求的 LOD。M1 的海岸植被细化示例见 `scripts/moana_comparison/refine_coast_vegetation.py`。

例如从仓库根目录烘焙修改过材质的 Moana `isMountainA` 子场景。入口文件与资产目录可以分开存放。

```pbrt
WorldBegin
Include "materials.pbrt"
Include "isMountainA/isMountainA.pbrt"
```

```powershell
.\LargeSceneVoxelization\build\Release\LargeSceneVoxelization.exe mountain-entry.pbrt --pbrt-root "E:\syc\island\island\pbrt-v4" --pbrt-instanced --min-resolution 32 -s 16 --clean --no-visibility-bitmask -o mountain.json
```

将 `mountain.json` 传给 `RayMarchingPass` 的 `voxelScene` 属性。对照三角网格渲染时，两边使用同一相机和光照。

## 按场景比例设置网格

`--min-resolution R` 指定最短轴的体素数，R 必须是正的 2 的幂。每轴使用 R 或 2R 个立方体体素。烘焙器按场景的世界空间包围盒选择留白最少的网格。例如 R 为 512 时，比例为 1∶1∶2 的场景使用 `512 × 512 × 1024`，接近立方体的场景可使用 `512 × 512 × 512`。超过 2∶1 的场景会在短轴上留白。日志中的 `Grid` 给出实际 XYZ 体素数、体素边长和树深。

```powershell
.\build\Release\LargeSceneVoxelization.exe "..\Scene\SimplePlane\simpleplane.fbx" -o "..\resource\SimplePlane_fitted.bin" --min-resolution 512
```

`-r N` 选择立方网格。已有体素布局时，`--grid-layout minX minY minZ pitch nx ny nz` 按给定原点、立方体素边长和三个轴的体素数烘焙。每个轴的格数须为 2 的幂，输入几何应位于指定范围内。例如 `--grid-layout -500 -1.953125 -500 3.90625 256 1 256` 对应一层厚的地面原型。三种布局均使用同一 `.bin` 格式。

## 从 GLB 摆放体素实例

[渲染端用法与 Greasewood 双实例示例](../docs/usage/voxel-instances.md)

将每个源 mesh 在自身局部坐标中烘焙一次，按源 mesh 索引命名为 `mesh_000.bin`、`mesh_001.bin` 等，并与相应的材质和可见性文件放在同一目录。从仓库根目录运行以下命令生成 `RayMarchingPass` 的 `voxelScene` 清单。导出器遍历 GLB 的活动场景，将父子节点变换累乘为原型到世界的矩阵，共享同一 mesh 的节点引用同一份网格。

```powershell
python scripts/python/export_voxel_instances.py Scene/metropolis/Metropolis.glb resource/comparison_bakes/Metropolis/instanced-max256/grids resource/comparison_bakes/Metropolis/instanced-max256/instances.json
```

## 用 CPU 一次裁剪多个精确 LOD

在磁盘模式下，`--clip-backend cpu -l N` 让每个实例三角形只遍历一次八叉树，同时写出叶层和请求的 N 个粗层。每个节点直接使用原三角形裁剪，并按该层的尺度写出顶点。随后按层合并和分析，可以与 Slang 投影、可见材质及掩码一起使用。例如在 `LargeSceneVoxelization` 目录运行

```powershell
.\build\Release\LargeSceneVoxelization.exe "..\Scene\Metropolis\Metropolis.glb" --min-resolution 128 -t 16 -s 256 -l 2 --clip-backend cpu --projection-backend slang --tmp-dir ".\build\metropolis-tmp" --clean -o ".\build\metropolis.bin"
```

每个工作线程为每个目标层保留 64 KiB 分片写缓冲。裁剪结束时，各层尚未合并的分片同时占用临时磁盘空间。合并器一次读取一层，完成后释放该层分片。`--keep-temp` 可保留每层合并后的索引和多边形供检查。`[Clip] CPU scene scans` 给出遍历次数、层数和处理的实例三角形数。

## 用 Slang 裁剪三角形并烘焙投影、可见材质和掩码

在 `LargeSceneVoxelization` 目录构建和运行：

```powershell
cmake -S . -B build -DLSV_ENABLE_SLANG=ON
cmake --build build --config Release --target LargeSceneVoxelization
.\build\Release\LargeSceneVoxelization.exe "..\Scene\BoxBunny\Bunny.obj" --min-resolution 64 -s 1024 -l 1 --clip-backend slang --projection-backend slang -o ".\build\bunny-slang.bin"
```

`SLANG_ROOT` 默认指向仓库的 `../external/packman/slang`。Windows 构建从同仓库的 `dxcompiler` 包部署 DXC，运行库及着色器随可执行文件部署。默认后端为 `cpu`，构建独立的 CPU 版本可设置 `-DLSV_ENABLE_SLANG=OFF`。

`--clip-backend slang` 单独启用 GPU 裁剪。CPU 将三角形变换到体素坐标，对包围盒较大的三角形先剔除空八分区。GPU 对每个候选单元沿八叉树路径执行裁剪和面积判定，返回按原绕序排列的顶点。每批最多处理 32,768 个候选，跨越多个批次的三角形会继续处理。裁剪专用的设备缓冲为 5.5 MiB，另有共 5.5 MiB 的上传和回读缓冲。场景、磁盘合并索引及分析阶段分别使用自己的内存。

Slang 裁剪在磁盘模式下使用相同的 64 KiB 缓冲器写出 GPU 回读结果，对每个请求的粗层独立裁剪。`--in-memory` 可在仅烘焙叶层时使用，多层请求自动走磁盘流程。两种模式都支持矩形网格，并沿用各自的面顺序及 `--max-polygons-per-node` 上限。日志中的 `[Slang clip]` 给出本层的输入三角形、候选单元、输出多边形和批次数。

`--projection-backend slang` 独立启用 GPU 节点分析。GPU 为每个实心节点计算两张各含 16 个方向系数的表。椭球投影使用 `-s` 指定的射线采样数。多边形可见投影在每个采样方向的 64 × 64 栅格上合并覆盖，同一像素只计一次。CPU 负责场景加载、纹理采样和椭球拟合。

- 可见材质写入 `.bin.vmat`。GPU 对最多八个材质主方向做深度光栅化，按像素最近的多边形累加可见法线、颜色和粗糙度，再拟合方向权重。
- `--mirror-normal-spread` 可在烘焙器和 Inspector 中单独启用理想镜面展宽。对可见样本的原始粗糙度均为零的方向瓣，CPU 在 64×64 深度投影的命中点插值源着色法线，有法线贴图时按命中点 UV 取样。对同一切平面内的斜率中心化，取平均半径乘以 2/π，得到各向同性 GGX 的有效 α。常量法线和小于渲染器原有宽度下限的结果沿用原粗糙度。CPU 与 Slang 后端共用这项可选统计。
- 默认生成与材质配对的 `.bin.vbm`，`--no-visibility-bitmask` 可省去掩码。CPU 构造体素内 BVH，Slang 计算着色器遍历它并做射线与三角形的遮挡测试，无需 DXR。GPU 按双精度面积分布采样，和 CPU 使用相同的种子与候选面顺序。设备缺少双精度支持时，CPU 烘焙材质和掩码，GPU 继续计算两张投影表。浮点舍入可能影响边界命中和个别掩码位。

工作线程读入节点时就地打包。所有线程共用一套 GPU 缓冲区，每批最多容纳 1024 个节点和 16384 个裁剪后的多边形。可见材质的 8 个主方向每次保留 16 个节点的深度和面编号，占 4 MiB。掩码的临时 BVH 每个多边形占 32 字节，随表面数据上传，整批只读回最终记录及采样统计。单节点超过多边形批容量时，该节点请求的所有输出由 CPU 完整计算。`--max-polygons-per-node` 独立控制裁剪阶段的数量上限。每个请求的层都基于自身裁剪几何拟合材质与掩码。日志中的 `[Slang]` 显示实际处理的材质、掩码节点数，以及批数和 CPU 回退数。

有物理 GPU 的机器可以在配置时加上 `-DLSV_TEST_SLANG_GPU=ON`，然后运行 `ctest --test-dir build -C Release -R Slang --output-on-failure` 对照同一场景的 CPU 与 GPU 裁剪和烘焙。

## CPU 烘焙计时

默认打印 `[Timing]` 各阶段的实际经过时间（`wall`，单位秒）：场景/纹理加载、
Clip、Merge（叶层包含建树）、Analyze、父级生成、写文件与清理。
CPU 精确多层裁剪用 `Clip leaves + exact LODs` 报告一次遍历的总耗时。各层的 Merge 和 Analyze 分别计时，Merge 另列读取、排序和写入耗时。

在现有命令后增加 `--timings`，开启 Analyze 热点与线程统计。例如从 `LargeSceneVoxelization` 目录运行：

```powershell
.\build\Release\LargeSceneVoxelization.exe "..\Scene\Greasewood\greasewood.glb" -o "..\resource\greasewood_profile.bin" -r 512 -s 1024 --lod-levels 4 --tmp-dir ".\tmp_profile" --timings 2>&1 | Tee-Object -FilePath bake-timing.log
```

详细输出包含：

- Analyze 分别统计节点多边形读取、反序列化、分配与复制、几何准备、材质输入采样以及椭球拟合。
- 投影面积分别统计椭球射线采样和多边形可见投影光栅化的时间。
- 可见材质：准备、depth/owner 光栅化、像素材质累积、最终拟合/打包。
- 双向可见性掩码包含加速结构构建、面积分布计算、拒绝采样和逐方向射线遮挡测试。
- Clip 各线程的实例/三角形/多边形数量与耗时；Analyze 各线程的节点/多边形数量与耗时。
- primitive 采样总数、mask 候选次数、最终保留样本数与无效 lobe 数。

`summed worker elapsed` 是各工作线程的经过时间之和，通常大于该阶段的 `wall`。
热点百分比以这个线程累计时间为分母，各项互不重叠；它包含 I/O 等待和线程被调度出去的时间，
**不是操作系统 CPU 使用率**。`max/mean` 是最慢线程耗时除以平均线程耗时，越大通常说明负载越不均衡，
也可能受 I/O 或系统调度影响。`other / timer overhead` 包含未细分的查表、释放、进度输出及计时开销。
mask 的 `retained/candidates` 是最终保留效率：未填满而失效的 lobe，其部分接受样本不会计入 retained。

详细计时使用每线程独立统计，在方向/节点级别取时，不对每条射线或每个像素取时。
测正常吞吐量时去掉 `--timings`。`--in-memory` 也支持叶节点分析计时。

## CPU 投影采样优化

以下优化默认启用，命令行参数和文件布局不变：

- 按 `-s` 缓存 Hammersley 圆盘样本的半球坐标，所有 Analyze 工作线程共享只读数据。
  `-s 1024` 的样本表约占 12 KiB；固定的 64 个 Octahedral 子方向及其基底也只初始化一次。
- 每个节点继续执行原来的射线坐标变换与 AABB 裁剪；采样顺序、样本数量、面积归一化分母保持不变。
- 椭球面积计数使用 `intersectsSegment()`，通过二次函数在线段上的最小值判断命中，
  普通路径省去求根与除法；精确落在浮点边界时回退到原 `clip()`，零长度线段按点处理。
  需要进入/离开参数的调用仍可使用原 `clip()`。

Release 使用 `/fp:fast`（其他编译器对应 `-ffast-math`），缓存中间值和重新组织命中判定会改变
浮点舍入，**投影面积不保证与旧版本逐位相同**。验证包含采样位置误差、相切/端点/退化线段、
双精度几何参考和投影面积差异；减少 `-s` 仍会单独影响采样精度。

```powershell
cmake --build build --config Release --target LargeSceneVoxelization VoxelizationInspector ProjectionTests VisibilityMaskTests InspectorTests
ctest --test-dir build -C Release --output-on-failure

# 可选：读取已有烘焙，均匀抽取约 1024 个叶节点，对照旧采样/仅缓存/缓存加新判定
# 这是投影内核测试，不包含场景加载、Clip、Merge 或其他 Analyze 工作。
.\build\Release\ProjectionTests.exe --benchmark "..\resource\greasewood_visible_lod0.bin"
```

## 可见材质与双向可见性掩码

独立烘焙器默认写出 version 4。`.bin` 保存完整八叉树拓扑，并为叶层及 `--lod-levels` 请求的每一层保存椭球和两张投影面积表。`.bin.vmat` 是配套的 8-lobe 可见材质，`.bin.vbm` 保存默认开启的双向可见性掩码。指定 `--no-visibility-bitmask` 可以只写出几何与材质。

对每个有效材质瓣，烘焙器从属于该瓣的所有裁剪面片中按面积抽样。每个候选点沿球面方向发射射线，跳过源多边形的整组三角扇，其他面片双面遮挡。射线起始距离为体素边长的 `1e-7`，只测试本体素几何。多边形数不超过 4 时直接求交，更多时使用 BVH。至少一个瓣正面方向可见才接受该点，写入全部方向的可见位。每体素默认共 32 个采样槽、16 个方向。投影面积和可见材质拟合仍使用原有流程。

已有光栅掩码仍可加载。要得到射线结果，请使用新烘焙器重新生成网格及配套的 `.vmat`、`.vbm`，并检查批处理脚本是否跳过已有输出。材质文件校验掩码指纹，不能单独替换掩码。

新版 `RayMarchingPass` 也能读取配有 `.vmat` 的 v2/v3 资产。旧近似多层资产可使用已有的可见材质层级，通常只有叶层；要使用独立拟合的父层，需从场景重新烘焙。仅有旧四瓣材质的资产也需要重烘。

```powershell
# 叶节点扩展；从 LargeSceneVoxelization 目录运行
.\build\Release\LargeSceneVoxelization.exe "..\Scene\Metropolis\Metropolis.fbx" -o "..\resource\Metropolis_visible.bin" -r 1024 -s 1024

# 额外为两层父级独立烘焙扩展
.\build\Release\LargeSceneVoxelization.exe "..\Scene\Metropolis\Metropolis.fbx" -o "..\resource\Metropolis_visible_lod2.bin" -r 1024 -s 1024 --lod-levels 2
```

Renderer 中选择文件并按 **Read** 加载材质和配对掩码，选择 **Draw Mode → Default** 查看材质着色。**Internal visibility** 提供 `Bitmask`（1）、`Off`（2），以及烘焙了总投影面积时的 `Projected area ratio`（3）。脚本属性为 `internalVisibilityMode`。实例场景需要每个原型都有配套面积表才能切换到模式 3。

加上 `--projected-area-visibility` 可写出 `.bin.vpa`。文件头占 32 字节，包含几何文件长度和指纹。每个已烘焙节点按紧凑载荷顺序存储一张 4×4 的 float32 总投影面积表，占 64 字节。总面积在 CPU 上由裁剪后的面片直接求和，与可见面积共用每个方向格内的 4 个采样方向。双面几何按 `area * abs(dot(n, wi))` 计算。GPU 先按局部入射方向分别插值两张面积表，再计算 `saturate(visible / total)`，分母为零时取 1。椭球覆盖率和跨体素阴影保持原计算方式。

只需面积比时可同时指定 `--no-visibility-bitmask` 省去 `.bin.vbm`。需要在同一网格比较全部三种模式时保留默认掩码。没有指定 `--projected-area-visibility` 的烘焙不会写出面积表。
选择 `Bitmask` 时，渲染器在 4×4 八面体方向图上为入射和出射方向各取四个相邻掩码，跨接缝连续插值。每个 lobe 的可见性等于加权的共同可见样本数除以加权的出射可见样本数。两个方向重合且有可见样本时，结果为 1。已有的 `.bin.vbm` 可直接使用。
启用 `Off` 或未烘焙掩码时使用 `Q=1`。错配或损坏的文件会报告加载错误。`InternalVisibility` 绘制模式显示指定入射方向与 lobe 的 Q，洋红色表示该方向缺少有效样本。

脚本可以用 `drawMode=0` 查看材质着色。

```python
createPass("RayMarchingPass", {
    "voxelFile": "E:/syc/Falcor/resource/Metropolis_visible.bin",
    "internalVisibilityMode": 1,  # 1=Bitmask, 2=Off
    "drawMode": 0,
    "maxBounce": 3,
})
```

**Draw Mode → Coverage**（脚本 `drawMode=6`）直接输出体素在黑色背景上的线性灰度覆盖率。保持 **Check Ellipsoid**、**Check Coverage** 开启，并将 **Coverage Blend** 设为 0，可查看烘焙的原始方向覆盖率。沿同一条相机射线依次命中覆盖率为 `cᵢ` 的节点时，输出为 `1 − ∏(1 − cᵢ)`。该模式独立于反射次数、直穿轮盘赌和透过阈值。
保持 **Check Ellipsoid** 开启并关闭 **Check Coverage**，即可查看完全不透明的椭球轮廓。导出像素覆盖率时固定相机，将 `RayMarchingPass.color` 直接接到 `AccumulatePass.input`，累积子像素采样后将 `AccumulatePass.output` 保存为线性 EXR。
`RayMarchingPass` 默认输出 1920 × 1080，创建时传入 `{"outputResolution": 512}` 即可按 512 × 512 原生渲染。

**Check Coverage** 默认开启。材质着色先按观察方向的覆盖率 `C` 抽取事件。以概率 `C` 命中表面时，采样直接光照并查询阴影，表面贡献由这次抽签计入覆盖率。以概率 `1 − C` 直穿时，跳过光照采样与阴影查询。可见材质在 **Max Bounce** 为 0 时也能沿空隙直穿，最终命中的表面仍接收直接光照。

直接光照（含环境光）使用随机透过阴影。每条阴影射线抽取一个独立随机数，沿途累计遮挡率，首次超过它时判定遮挡。多个样本的平均可见性收敛到 `∏(1 − cᵢ)`，其中 `cᵢ` 沿用前向着色的方向覆盖率、**Coverage Blend** 和透过阈值。关闭 **Check Coverage** 后，第一个命中的代理即完全遮光。

**Reflection LOD** 默认选 **Inherit hit LOD**，后续射线继承命中节点的层级。选 **Material ray cone** 可按真实反射射线沿途的足迹选择已烘焙的层级。单击 **Material spread scale** 输入非负倍率，按 Enter 应用。脚本可传入 `{"reflectionLodMode": 1, "materialSpreadScale": 1.0, "maxBounce": 3}`。相机仍按像素足迹选层，随机直穿和阴影查询继承出发节点的层级。

倍率默认 1，只缩放本次反射新增的半角。GGX 使用采到的材质瓣的粗糙度，漫反射使用 45° 参考半角。首次真实反射的增量乘 0.25，后续乘 1，出射半角最高为 45°。倍率 0 保留入射锥角，足迹仍随距离增长。对照原有渲染结果时选择 **Inherit hit LOD**。

要对最细 LOD 的直穿查询启用几何占用位图，可在创建 `RayMarchingPass` 时设置
`"transmissionBricks": True`，或勾选 **Transmission leaf bricks (apply with Read)** 后点 **Read**。
加载器从已有烘焙的八叉树底部两层生成 `4×4×4` 块，每块用 8 字节保存 64 个叶格的几何占用位，另用 4 字节保存首个叶格的数据索引。
直穿按位图查找叶格后仍执行原有的椭球求交。主射线、阴影和粗 LOD 查询继续使用八叉树。
此选项默认关闭。Greasewood 的 512³ 烘焙在 RTX 5090、1080p 下，固定帧 313,704 次直穿的 GPU 增量耗时从 1.08 ms 增至 1.28 ms。

可见材质的直穿路径支持俄罗斯轮盘赌。在 `RayMarchingPass` 中设置 `"transmissionRoulette": True`，或勾选 **Russian roulette for straight-through rays** 即可启用。默认关闭，界面调整会在渲染时生效。
默认在抽到同一方向的第 5 次连续直穿时做一次轮盘赌，存活率为 0.75。存活路径以 `1 / 0.75` 的权重继续追踪后续表面或背景。发生反射后重新计算连续直穿次数。
可用 `transmissionRouletteStart` 调整触发次数（1 到 1024），用 `transmissionRouletteSurvival` 调整存活概率（0.01 到 1）。存活率为 1 时与关闭轮盘赌等效。零次反射模式也支持直穿轮盘赌。
**Max null transmissions** 仍限制整条路径的直穿总数。触发次数超过该上限时，路径会先到达上限。

Inspector 读取保留的裁剪多边形，调用与烘焙器相同的 `analyzeNode()` 生成 8-lobe 材质和投影表。使用过 `--spec-gloss` 的场景，在 Inspector 中也应指定相同参数。默认的 `--internal-visibility bitmask` 逐 lobe 应用连续双向可见性，缺少掩码时取 1。`--internal-visibility off` 给出 `Q=1` 的材质消融结果。`--internal-visibility projected-area` 从节点裁剪几何重算面积比，允许同时使用 `--no-visibility-bitmask`。`summary.txt` 记录当前设置、材质参数和已烘焙的掩码。
对比不同版本时可分别指定 `--out`。Inspector 只覆盖本次所选模式的输出文件，同目录中其他实验的图会保留。

`splitting_error.csv` 的 `r` 为逐点材质及局部遮挡的联合积分参考值，`g` 为所选烘焙材质和内部可见性的实际求值，
`b=abs(r-g)`，`a` 为加入入射可见性之前的材质误差。两种响应均包含一次入射余弦，不包含 coverage。
参考积分按多边形面积均匀采样，并保留观察方向可见但背向光源的表面对分母的贡献。
参考值和近似值的 PGM 使用相同的零起点线性范围，范围写入 PGM 注释；CSV 保留原始数值。
投影面积诊断仍用于检查 Octahedral 表：其中 visible 参考是直接 64×64 光栅化，primitive 参考是拟合椭球的采样投影，
两者均不是原网格的高精度 ground truth。NDF 图是面积平均的法线分布诊断，不代表完整可见材质响应。

交互式 Voxel Inspector 默认启用 **Follow renderer settings**，跟随主渲染器的椭球、coverage、内部可见性开关、
coverage blend 和 transmittance threshold，并共用材质求值函数。取消该选项后可独立调整这些 Inspector 控件。
右侧参考仍是所选节点内的裁剪三角形，在 Inspector 的独立方向光下着色；不包含其他体素的遮挡或场景间接光。

扩展布局与内存：

- 主文件的逐层计数之和是拓扑节点数，`GridData.solidVoxelCount` 是主数据记录数。仅用于遍历的节点以 `UINT32_MAX` 标记 `dataIndex`。其余节点按原有广度优先顺序从 0 连续编号。 每条主记录为 176 字节，其中椭球占 48 字节，两张 `4 × 4` FP32 投影面积表各占 64 字节。
- 新烘焙默认写出 VMT2，无需额外参数。`.vmat` 的 80 字节头部后是每节点 12 字节的目录项，依次保存首个 lobe 的全局索引、原始 8 个方向槽位的占用位和面积。目录后按节点顺序写入有效 lobe，同一节点内按槽位从小到大排列。每个有效 lobe 占 44 字节，权重大于零且法线非零。零 lobe 的节点仍保留目录项和面积。
- 含 `N` 个烘焙节点、`L` 个有效 lobe 的 `.vmat` 共占 `80 + 12N + 44L` 字节。每个节点有 2 个有效 lobe 时占 100 字节，8 个槽位全有效时占 364 字节。旧 VMT1 每节点固定占 360 字节。渲染器与 `scripts/debug_voxel.py` 均支持读取两种格式。
- 含实际展宽数据的 VMT2 在 `reserved[0]` 设置第 0 位。原始粗糙度为零且产生展宽的 lobe 使用原有 `rough` 槽保存负的 √α，漫反射和锥角使用原始粗糙度，镜面使用有效宽度。磁盘记录大小保持 44 字节。带此标记的文件需要支持该特性的读取器。开启实验后，所有 lobe 均未展宽的文件仍与默认输出逐字节一致。
- `.vbm` 使用 VBM1，48 字节头部。默认每个可见材质烘焙节点 68 字节，16 个球面方向共享 32 个表面样本。编译宏 `LSV_MASK_RESOLUTION` 控制掩码方向分辨率，取 4 或 8。取 8 时使用 64 个方向，两张投影面积表仍为 16 个方向。`LSV_MASK_SAMPLES` 控制每体素表面样本总数。烘焙器、Inspector 和渲染插件须使用相同的布局，加载时检查方向分辨率、样本数和记录长度。详见[对照实验](../scripts/mask_sampling/README.md)。
- 两个扩展按相同的广度优先顺序从 0 编号，层数取自 `.vmat` 头部的 `lodLevels`。v4 的主文件与材质覆盖相同的烘焙层。两者都校验主文件的长度和哈希，`.vmat` 额外校验配对的 `.vbm`。
- mask 使用完整球面方向编码，和折叠正反方向的 Octahedral 面积表独立。
- GPU 材质记录每节点 140 字节，含两张投影面积表、面积及 lobe 范围。每个有效 lobe 展开为 76 字节的着色参数。具有 `K` 个有效 lobe 的节点占用 `140 + 76K` 字节材质数据。完整拓扑、椭球和可选掩码另占显存。整个分片均无有效 lobe 时，GPU 为绑定空数组保留一个占位元素。旧 VMT1 在加载时也会跳过无效槽位。
- CPU 和 Slang 拟合一个节点时都临时使用 8 个方向槽位。结果进入 `BakedMaterialStore` 时仅保留有效 lobe。64 位 CPU 上每个节点的目录项占 16 字节，每个有效 lobe 占 44 字节，此外还有各工作线程分配页的未用空间、拟合临时数组和可选的可见性掩码。

此功能迁移保留当前分支的文件流程；实验分支已有的 VPW3/SH 主文件不能直接作为这里的输入。

```powershell
cmake --build build --config Release --target LargeSceneVoxelization VoxelizationInspector ProjectionTests VisibilityMaskTests InspectorTests
ctest --test-dir build -C Release --output-on-failure
```

cmake --build build --config Release --target VoxelizationCore VoxelizationInspector LargeSceneVoxelization

# 默认按 MetalRough 解释材质；只有显式传入 --spec-gloss 才使用 SpecGloss 转换
.\build\Release\LargeSceneVoxelization.exe "..\Scene\SimplePlane\simpleplane.fbx" --spec-gloss

# 只生成最精细层级（LOD 0）；默认使用原有安全的单节点多边形上限
.\build\Release\LargeSceneVoxelization.exe "..\Scene\Old tree\OldTree.fbx" -o "..\resource\OldTree.bin" -r 128 -s 256 -t 2

# 为叶层及两个父层独立烘焙材质和掩码。CPU 裁剪一次遍历写出三层，按层分别执行 Merge 和 Analyze。
.\build\Release\LargeSceneVoxelization.exe "..\Scene\Old tree\OldTree.fbx" -o "..\resource\OldTree_exact_lod2.bin" -r 128 -s 256 -t 2 -l 2 --tmp-dir ".\tmp_oldtree_exact" --clean

# 取消单节点多边形截断（可能显著增加当前层 Merge 的内存和磁盘占用）
.\build\Release\LargeSceneVoxelization.exe "..\Scene\Old tree\OldTree.fbx" -o "..\resource\OldTree_unlimited.bin" -r 128 -s 256 -t 2 --max-polygons-per-node 0

# 每个输出 bin 会同时生成同名文本 sidecar：OldTree.bin.meta
# sidecar 记录版本、maxDepth、generatedLodLevels、lodMode、producer 等信息。

.\build\Release\LargeSceneVoxelization.exe "..\Scene\Old tree\OldTree.fbx" -o "..\resource\OldTree.bin" -r 128 -t 2 -s 256 -j 20

.\build\Release\LargeSceneVoxelization.exe "..\Scene\Old tree\OldTree.fbx" -o "..\resource\OldTree.bin" -r 256 -s 256

.\build\Release\LargeSceneVoxelization.exe "..\Scene\Metropolis\Metropolis.fbx" -o "..\resource\Metropolis_1.bin" -r 256 -s 1024

.\build\Release\LargeSceneVoxelization.exe "..\Scene\RainbowCoralReef\coral_reef.glb" -o "..\resource\Coral_reef_lod2.bin" -r 512 -s 1024 --lod-levels 2


# 先生成并保留中间文件。为了查看节点内全部多边形，建议关闭单节点截断：
build\Release\LargeSceneVoxelization.exe "..\Scene\SimplePlane\simpleplane.fbx" -o "build\simple_plane.bin" -r 512 -s 1024 -t 4 --tmp-dir "tmp_inspect" --keep-temp --max-polygons-per-node 0
# 查看叶子节点（LOD 0）：
build\Release\VoxelizationInspector.exe --scene "..\Scene\SimplePlane\simpleplane.fbx" --bin "build\simple_plane.bin" --tmp-dir "tmp_inspect" --lod 0 --cell 263 5 107 --mode all --out "build\inspect_leaf" --dump-polygons
# 其中：
- --lod 0：最精细叶子层，实际 tree level 为 maxDepth
- --lod 1：上一层，实际 tree level 为 maxDepth - 1
- --cell x y z：目标节点在对应层级的坐标，需要替换成你的节点坐标
- --mode all：执行全部分析
- --dump-polygons：额外输出该节点所有多边形到 polygons.txt
# 只查看投影误差：
build\Release\VoxelizationInspector.exe --scene "..\Scene\SimplePlane\simpleplane.fbx" --bin "build\simple_plane.bin" --tmp-dir "tmp_inspect" --lod 0 --cell 263 5 107 --mode projection --out "build\inspect_projection"
# 查看球面函数：
build\Release\VoxelizationInspector.exe --scene "..\Scene\SimplePlane\simpleplane.fbx" --bin "build\simple_plane.bin" --tmp-dir "tmp_inspect" --lod 0 --cell 263 5 107 --mode spherical --spherical-resolution 256 --out "build\inspect_spherical"
# 查看 splitting 和 NDF：
build\Release\VoxelizationInspector.exe --scene "..\Scene\SimplePlane\simpleplane.fbx" --bin "build\simple_plane.bin" --tmp-dir "tmp_inspect" --lod 0 --cell 263 5 107 --mode splitting --block-count 8 --block-size 32 --out "build\inspect_splitting"
build\Release\VoxelizationInspector.exe --scene "..\Scene\SimplePlane\simpleplane.fbx" --bin "build\simple_plane.bin" --tmp-dir "tmp_inspect" --lod 0 --cell 263 5 107 --mode ndf --ndf-resolution 256 --out "build\inspect_ndf"
# 生成两个粗 LOD，并检查上一层：
build\Release\LargeSceneVoxelization.exe "..\Scene\SimplePlane\simpleplane.fbx" -o "build\simple_plane_exact.bin" -r 512 -s 1024 -t 4 -l 2 --tmp-dir "tmp_exact" --keep-temp --max-polygons-per-node 0
build\Release\VoxelizationInspector.exe --scene "..\Scene\SimplePlane\simpleplane.fbx" --bin "build\simple_plane_exact.bin" --tmp-dir "tmp_exact" --lod 1 --cell x y z --mode all --out "build\inspect_lod1" --dump-polygons
# 输出目录中主要包括：
projection.csv
spherical_primitive_*.csv / *.pgm
spherical_polygons_*.csv / *.pgm
splitting_error.csv / *.pgm
ndf.csv / *.pgm
polygons.txt
summary.txt

# spherical_* maps use an N x N upper-hemisphere disk, matching the NDF map:
# the disk center is +Z, the boundary is the XY equator, and pixels outside
# the unit disk are zero. CSV files contain raw values; reference/approximation
# PGM pairs share one zero-based linear range, recorded in their header comments.
