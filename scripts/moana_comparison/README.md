# Moana 整岛相机对照

## D 版海面

在新开的 Release Mogwai 里用 File → Load Script 打开 `open_water_d.py` 进入 M1，或者打开 `open_water_d_overhead.py` 垂直俯视海岸。两者都加载 `mountain-instances/scene-fern-instances.json`，使用全实例自动 LOD、原生天空和六盏面光源。可以在 Selected Camera 中切到 Frame 90。

在 RayMarchingPass 中切换 **Water D** 可比较原材质。切换时会重新构建海面和地形的加速结构，保持已有体素驻留。**Water reference distance** 默认 100 个场景单位，调大可让水更清澈，修改距离无需重建网格。也可以在控制台执行 `m.activeGraph.get_pass("Ray").set_properties({"waterD": True, "waterDistance": 150.0})`。

两端共用 `Source/RenderPasses/Voxelization/MoanaWater.h` 的参数。D 版折射率为 1.333，朝上的波面法线水平分量乘 2 后归一化。每走一个参考距离，线性 RGB 透射率为 (0.45, 0.80, 0.90)。两片海面的连续同向交点只计一次介质切换。加载时会在内存中对齐外海网格匹配的开口边，原始 PLY 和体素清单保持不变。

PBRT 对照使用本项目的定制 CPU 直接光照积分器。下列命令在 Falcor 根目录执行，需要已有的 PBRT 参考构建、Embree 和支持 NumPy、OpenEXR、Pillow 的 Python。

```powershell
python scripts/moana_comparison/build_reference.py --batch --water
python scripts/moana_comparison/water_reference.py --views forest frame90 overhead --spp 64
python scripts/moana_comparison/water_reference.py --views forest frame90 overhead --spp 64 --legacy
```

`water_reference.py` 只加载 7 份地形网格和海面，便于隔离海面误差。要按原始三角形渲染整岛，用 `python scripts/moana_comparison/native_reference.py --water-d --views forest --distance 100 --spp 512`，可加 `--prepare-only` 只生成输入文件。直接运行独立的官方 PBRT 无法启用这里的海面处理。

两个渲染器都假设相机在空气里，最多跟踪 8 次理想水面反射或折射。水下表面的直射阴影沿直线累计至首个出口或光源，未模拟折射焦散与水体散射。PBRT 对 RGB 透射率进行光谱重建，Falcor 逐通道计算，颜色可能略有差别。

## 八叉树内随机接受

在新开的 Mogwai 里加载 `open_water_d_stochastic.py`，或在已加载的实例场景中勾选 **Stochastic octree traversal**。原有脚本默认关闭。切换时会重置累积，无需重新烘焙。

每个实例沿原射线段按 Coverage 决定是否接受当前体素。拒绝后沿用该实例的 LOD 和遍历栈继续前进。不同实例之间按世界空间距离取最近的接受命中，并保留三角形地形和水面的距离限制。若候选遍历的拒绝次数可能超过整条路径的穿透预算，就用同一组随机数按距离顺序重放该像素。

启用后，**Ordered reference (same samples)** 可切到使用相同随机数的顺序遍历，便于用相同帧号核对结果。原版的随机序列不同，应比较收敛后的亮度和误差。控制台也可以使用以下命令。

```python
ray = m.activeGraph.get_pass("Ray")
ray.set_properties({"stochasticTraversal": True, "stochasticTraversalReference": False})
```

适用范围为开启 Coverage 和椭球求交的实例场景正常着色。使用单网格文件、Debug 拾取、足迹输出、其他可视化模式、直行穿透俄罗斯轮盘或将 `maxTransmission` 设为 0 时，自动使用原路径。穿透上限默认为 128，范围为 0 到 1024。

## 检查八叉树的深度和存储

加载后，RayMarchingPass 面板显示整份清单的最大树深和节点缓冲区数量。控制台还会输出 `Octree traversal: maxDepth=10, stackSlots=10, buffers=1`。当前整岛的 80 个原型中，第一棵树深度为 7，最深的 9 棵树深度为 10。

1024³ 网格从根节点（深度 0）到叶节点（深度 10）共 11 层。只有继续向下遍历时才保存父节点，最多使用槽 0 至 8。着色器按清单中最大树深预留 10 个槽。换成更深的网格会重新确定栈大小，烘焙的材质 LOD 数、相机和切换阈值都不影响这个上限。

加载器将各原型的节点连续上传到一块 GPU 缓冲区，保留各自的坐标、子节点索引和 LOD。整岛共 25,621,924 个节点，节点缓冲区约占 293 MiB，材质、可见性和加速结构另计。节点合计超过 1 GiB 时自动改用每个原型独立的缓冲区。现有烘焙文件和启动脚本无需修改。

## MountainA 和 MountainB 实例化实验

在新开的 Release Mogwai 中通过 File → Load Script 加载本目录中的脚本。全实例版可以在 Scene → Selected Camera 中切换 `Frame 90` 和 `M1 - Forest coast 1 to 1`。换清单时重新打开 Mogwai。

| 入口 | 初始相机 | 山体植被 |
| --- | --- | --- |
| `open_mountain_canopy_lod0.py` | Frame 90 | 共享树冠固定在最细层，其余原型自动选择 LOD |
| `open_mountain_fern_instances.py` | Frame 90 | 树木和蕨类全部实例化，自动选择 LOD |
| `open_mountain_fern_instances_m1.py` | M1 | 同上 |

自动 LOD 默认在一个像素覆盖的宽度超过当前体素边长的 √2 倍时切换到父层。以最细体素为单位，四层的分界点约为 1.414、2.828、5.657，等于分界点时保留较细层。原型的 `maxLODLevel` 仍然限制可用层级。

在 RayMarchingPass 面板调节 **LOD switch threshold**，或在 Mogwai 控制台执行 `m.activeGraph.get_pass("Ray").set_properties({"lodSwitchThreshold": 1.0})` 恢复旧阈值。参数范围为 1 到 2，数值越大越晚切粗。用 `{"forcedLOD": 0}` 强制最细层，传 `{"forcedLOD": -1}` 恢复自动选择。切换无需重新烘焙。

实验沿用两座山的三角形地形、独立海面、原生天空和六盏面光源，按 Lambert 直接光照累积 512 spp，画幅为 1280 × 540。树冠和面包果树使用 128³，椰树使用 256³，蕨类使用 32³。每个原型烘焙四层 LOD，投影采样为 1024。树冠共享以当前漫反射近似为前提，未还原 MountainB 的叶片透射。

在 Falcor 根目录执行以下命令。需要已有的 `plant-instances` 整岛清单、原 PBRT 资产和 Release 烘焙器。默认从 `%USERPROFILE%/MoanaVoxelBakes` 寻找资产。网格和清单位于 `resource/comparison_bakes/Moana/mountain-instances`。两个清单共用一套网格。

```powershell
python scripts/moana_comparison/bake_mountain_instances.py --fern-instances
python scripts/moana_comparison/bake_mountain_instances.py --fern-instances --canopy-max-lod 0
python scripts/moana_comparison/verify_mountain_instances.py --instanced-ferns resource/comparison_bakes/Moana/mountain-instances/scene-fern-instances.json --fnv
python scripts/moana_comparison/verify_mountain_instances.py --instanced-ferns resource/comparison_bakes/Moana/mountain-instances/scene-fern-instances-canopy0.json --canopy-max-lod 0
```

对照实验保留树木实例，将 MountainB 的蕨类单独聚合进原有 1024³ 网格。运行 `bake_mountain_ferns.py` 可启动或继续分块烘焙。完成后依次运行本目录的 `bake_mountain_instances.py` 和 `verify_mountain_instances.py`，均无需参数。此时 `open_dunes_instances.py` 和 `open_dunes_instances_frame90.py` 会优先读取新生成的 `mountain-instances/scene-m1.json`。

## 早期整岛对照

默认读入 E 盘岛屿场景的第 90 帧和 C 盘已烘焙的 20 份网格。输出在 `C:\Users\user\MoanaVoxelBakes\comparison\frame90-1024spp`。用浏览器打开 compare.html 拖动分界线，或直接查看 comparison.png。

## 使用最新烘焙的整岛入口

先关闭已加载大型场景的 Mogwai 窗口。在新的 Release 版 Mogwai 中通过 File → Load Script 打开 `C:\Users\user\MoanaVoxelBakes\full-island\open_full_island.py`。默认相机为 `Whole island 27 deg`。在同一个窗口运行 `open_full_m1.py` 切换到 M1 森林视角，两者共用同一份整岛清单，无需点击 Read。也可通过 Scene → Selected Camera 切换机位。

清单沿用 M1 的 12 份网格，包括 MountainB 的 A–G 和挖空后的粗块，并补回其他 15 个子场景。当前整岛有 26 份体素网格，六处不透明地表和海面使用三角形。相机切换不会改变局部加密范围。两个入口都使用原生环境贴图和六盏面光源，1280 × 540，Lambert 直接光照。

### 火山岩三角形

在 Falcor 根目录执行以下命令，第一条重建整岛清单和火山岩网格，第二条仅检查现有文件。两条命令都保留沙滩拆分，均无需重新烘焙。

```powershell
python -B scripts/moana_comparison/prepare_full_island.py --beach-scatter
python -B scripts/moana_comparison/prepare_full_island.py --beach-scatter --check-only
```

脚本将 PBRT 中的 `isLavaRocks` 和 `isLavaRocks1` 按各自的实例变换合并为 `full-island/lava-rocks.ply`，共 98,770 个三角形。它保留顶点法线，使用与项目 PBRT 参考相同的线性漫反射颜色 (0.5, 0.5, 0.5)，不采样 Ptex 颜色与位移。原有 `isLavaRocks.bin` 保留在磁盘上。需要对照旧体素时，在第一条命令后添加 `--voxel-lava`。修改清单后在新的 Mogwai 窗口重新加载。

### 拆分 isBeach 沙滩

在 Falcor 根目录执行第一条命令可启动或续烘。第二条命令只检查已经完成的结果。

```powershell
python -B scripts/moana_comparison/bake_beach_scatter.py --update-full-island
python -B scripts/moana_comparison/bake_beach_scatter.py --update-full-island --check-only
```

脚本沿用旧 isBeach 的世界空间原点、体素边长和 1024³、512³、256³、128³ 四层网格。投影采样为 1024，保留 10 组散布物，包括 xgStones 和 xgGrass。独立的输入、日志和分块检查点保存在 `grids/isBeachScatter`。旧 isBeach 网格和 PBRT 原文件保持不变。

通过检查后，整岛清单把原来的 isBeach.bin 换成 isBeachScatter.bin，并加载两份相同沙地 PLY 中的第一份。沙地使用常量漫反射颜色 (0.59, 0.59, 0.61)，不读取原始 Ptex 颜色和位移。已经打开旧图的 Mogwai 需要重新打开场景。

若要恢复原先混合烘焙的沙滩，重建整岛清单时去掉 `--beach-scatter`。火山岩的表示方式由 `--voxel-lava` 单独控制。

## M1 下单独拆分 MountainB

在空的 Mogwai 窗口中选择 File → Load Script，打开 `C:\Users\user\MoanaVoxelBakes\grids\isMountainBVegetation\open_m1_mountain_b.py`。同目录下的 `open_mountain_b_vegetation.py` 只显示 MountainB 与海面。两个入口使用相同的 M1 相机、1280 × 540 画幅、原生天空和六盏面光源，按 Lambert 直接光照累积 1024 spp。旧入口 `isDunesBVegetation\open_m1_dunes.py` 可以用来对照。

山体由六个原始 PLY 合并成 `mountainB-terrain.ply`，保留 144,020 个三角形。与当前对照场景一致，暂用线性 0.5 灰色，无 Ptex 采样和位移。植被按既有分块存为 `coarse.bin` 和 `A.bin` 到 `E.bin`，每个文件带有 `.meta` 和 `.vmat`。粗块覆盖 1024³ 网格中扣除五个细块后的区域，细块对齐到相同世界范围下的 8192³ 网格。两者的体素边长分别约为 73.98 和 9.25 个场景单位。新文件只存各块最细一层的着色数据，原始四层网格保留。

在 Falcor 根目录可按需执行以下命令。默认输入为已有的 M1 粗、细混合网格以及 PBRT 源文件。可用 `MOANA_GRIDS` 和 `MOANA_PBRT` 指向对应根目录。

```powershell
# 检查现有输出，不启动烘焙
python -B scripts\moana_comparison\bake_mountain_b_vegetation.py --check-only

# 需要复现时，先构建 LargeSceneVoxelization 的 Release 版本，再编译两个辅助程序
.\scripts\moana_comparison\mountain_b\build.cmd
python -B scripts\moana_comparison\bake_mountain_b_vegetation.py --bake
```

增量烘焙按原始 PBRT 对象标记山体占用的叶节点。只含山体的叶子被移除，混合叶子用原始植被三角形重新拟合，其余叶子的几何和材质逐字节保留。这里不能按灰色删除，部分椰子树也使用相同的灰色。脚本按整块跳过已完成的输出。若更换输入或中途退出时留下不完整文件，请用 `--out` 指向新目录。仅需重新生成入口时可省略 `--bake`。为保证坐标与三角形一致，源文件须与旧网格使用同一份岛屿资产。

要独立核对植被占用范围，可在同一工作站再执行以下命令。第二步用 NumPy 逐块核对占用、材质、拓扑和粗细块边界。

```powershell
$root = "$HOME\MoanaVoxelBakes"
$dest = "$root\grids\isMountainBVegetation"
$build = "build\moana-mountainb-bake"
$env:PATH = "$PWD\LargeSceneVoxelization\build\Release;$PWD\build\windows-ninja-msvc\bin\Release;$env:PATH"
& "$build\occupancy.exe" "$dest\source.pbrt" "$root\grids\isMountainB\source.pbrt" "E:\syc\island\island\pbrt-v4" $build
python -B scripts\moana_comparison\mountain_b\verify.py --dir $dest --output "$build\validation.json"
```

### 在 M1 上加密 F 和 G

在空的 Mogwai 窗口中打开 `C:\Users\user\MoanaVoxelBakes\grids\isMountainBVegetationFG\open_m1_mountain_b_fg.py`。同目录的 `open_mountain_b_vegetation_fg.py` 用于单独查看 MountainB 和海面。新入口依赖原 `isMountainBVegetation` 目录中的山体和 A–E 文件，保留原入口即可在两个版本间对照。

F 和 G 共用 MountainB 的世界网格，按每轴 32 等分，分别取零起点索引 `(9, 11, 27)` 和 `(10, 11, 27)`。每块为 256³，体素边长约 9.24758，与 A–E 相同。只对植被做 1024 次投影采样，保留最细层。新粗块从已有粗网格中去掉半开区间 `[288,352) × [352,384) × [864,896)`，避免粗细体素重叠。

在仓库根目录使用带 NumPy 的 Python。用 `--bake` 依次生成缺失的块并装配清单，用 `--check-only` 核对坐标、粗细覆盖、材质和入口。默认复用已完成的块，如更换资产，需要先更新对应的原始网格并指定新的输出目录。

```powershell
python -B scripts\moana_comparison\refine_mountain_b_fg.py --bake
python -B scripts\moana_comparison\refine_mountain_b_fg.py --check-only
```

## 在 Mogwai 中俯视整岛

在 16∶9 窗口通过 File → Load Script 打开同目录的 `open_aerial.py`。从空窗口启动时会加载整岛清单并按 1920 × 1080 渲染。在已经读入整岛的 Moana 或 SimplyRendering 渲染图中执行时，会沿用当前网格和渲染设置。如果只需给现有渲染图更换相机和环境光，可以通过 File → Load Scene 打开 `aerial.pyscene`。

在 Scene → Selected Camera 中切换机位。`Island aerial` 是默认的整岛斜俯视，`Island overhead` 接近垂直向下，`Coast aerial` 和 `Beach aerial` 分别对应海岸与沙滩。`Frame 90` 保留原始构图的水平视野，画面上下包含前述对比图裁去的部分。海面网格的外边界在高空可见。

## 在 Mogwai 中混合渲染海面

先编译 Release 版 `Voxelization` 插件并同步着色器。以下命令从 Falcor 根目录执行。第一行从现有体素清单生成独立入口，已有入口时可以跳过。

```powershell
python -B scripts\moana_comparison\prepare_hybrid.py
& .\build\windows-ninja-msvc\bin\Release\Mogwai.exe --script 'C:\Users\user\MoanaVoxelBakes\hybrid\open_hybrid.py'
```

也可以在新开的 Mogwai 中通过 File → Load Script 选择 `hybrid\open_hybrid.py`。请先关闭已加载整岛的其他窗口，避免显存同时驻留两份整岛数据。启动时脚本自动加载相机、环境贴图、体素和海面，无需再次点击 Read。默认以 1920 × 1080 显示 `Frame 90`，静止时最多累积 1024 spp。通过 Scene → Selected Camera 切换上面的五个机位。

- 使用手动载入时，通过 File → Load Scene 打开 `hybrid\aerial.pyscene`，在 RayMarchingPass 中打开 `hybrid\scene-hybrid.json` 并选择 Default。勾选 `Ocean mesh` 显示三角形海面，取消勾选可以直接查看水下体素。覆盖率、LOD 可视化和体素拾取只用于体素。
- 使用其他目录时，生成命令接受 `--root` 指定含有 `scene.json` 和 `camera` 的烘焙目录，`--ocean` 指定含有两份原始 PLY 的 `osOcean` 目录。脚本只写入烘焙目录下的 `hybrid` 子目录。清单包含绝对路径，移动资源后请重新生成。
- 混合清单移除 `osOcean.bin` 和对应实例，保留其余实例的变换。新增的 `ocean` 对象有 `directory` 和 `eta` 两个字段。加载器按 Moana 原始二进制 PLY 布局读取 `osOcean_geometry_00001.ply` 和 `osOcean_geometry_00002.ply`，使用场景世界坐标。原清单没有 `ocean` 字段，仍走纯体素路径。
- 海面使用硬件三角形求交，按距离与体素交点排序。按菲涅耳概率采样反射或折射，每条路径最多经过八次水体界面。体素的 `maxBounce` 独立计数，设为 0 时也能看到倒影和水下岩石。默认 `Ocean IOR` 为原始 PBRT 水材质的 1.1。水体不额外着色，俯视时能清楚看到海底。
- 默认的直接照明预览在最后一处体素表面使用直线阴影近似，未模拟折射焦散和水体体积散射。下面的 PBRT 对比使用原有漫反射实验设置，不适合作为混合版海面的物理参考。

## Moana 原版天空和 6 盏矩形面光源

在新开的 Release 版 Mogwai 中用 File → Load Script 打开 `C:\Users\user\MoanaVoxelBakes\hybrid\open_native.py`。它使用整岛混合清单、Lambert 漫反射体素和三角形海面，以 1280 × 540 打开 `Frame 90`。在 Scene → Selected Camera 中可选 `Whole island 27 deg` 和 `M1 - Forest coast 1 to 1` 等机位。原始 16∶9 机位保持水平视野，上下裁切。预览使用线性映射，曝光补偿为 0 EV，静止时最多累积 1024 spp。

在 Scene → Render Settings 关闭 `Use analytic lights` 可以只看天空照明。Scene → Lights 可逐盏调整灯光。原来的 `open_hybrid.py` 和 `open_wide.py` 继续使用 cloudy-sunset。

首次在其他机器上部署时，先编译当前版本的 Falcor 和 Voxelization，确保 Release 着色器已同步。以下命令需要已烘焙的网格、原始 PBRT-v4 场景，以及安装了 NumPy、Pillow、OpenEXR 的 Python。只需转换一次天空，无需重新烘焙体素。

```powershell
$env:MOANA_GRIDS = 'C:\Users\user\MoanaVoxelBakes'
$env:MOANA_PBRT = 'E:\syc\island\island\pbrt-v4'
python -B scripts\moana_comparison\convert_island_sky.py --output "$env:MOANA_GRIDS\camera\islandsunVIS-falcor-world.exr"
python -B scripts\moana_comparison\prepare_hybrid.py --ocean "$env:MOANA_PBRT\osOcean"
& .\build\windows-ninja-msvc\bin\Release\Mogwai.exe --script "$env:MOANA_GRIDS\hybrid\open_native.py"
```

`convert_island_sky.py` 将 PBRT 等面积 PNG 按 sRGB 解码、应用天空变换并重采样为 8192 × 4096 的线性半精度 EXR。Falcor 的环境光强度为 1，旋转为零。`native.pyscene` 每次从 `island.pbrt` 读取选定灯具的尺寸、刚体变换和 RGB 辐亮度。选用太阳、3 盏远岸棕榈主光、近岸棕榈主光 0005 和反弹光 0002，共 6 盏，原版共有 22 盏。原版灯板的 alpha 为 0，因此只参与直接采光。体素着色器按入射光强从各盏灯的候选样本中选择一个，再发出阴影射线。整岛预览保持 `maxBounce=0`。

### 同灯光的 PBRT 直接照明参考

在 Falcor 仓库根目录执行以下命令。它们沿用本地 PBRT-v4 CPU Release 构建、Embree 3 和烘焙器的场景读取逻辑。需要先按上一节部署 `hybrid` 目录。PBRT 与 Falcor 都从 `hybrid/native_lights.json` 取灯名，从原始 `island.pbrt` 读取灯光参数。

```powershell
python -B scripts\moana_comparison\build_reference.py --batch
python -B scripts\moana_comparison\native_reference.py
```

默认以 1280 × 540、1024 spp 顺序渲染 `frame90` 和 `forest`，两个机位共用整岛加速结构。可用 `--views frame90` 单独渲染，或用 `--views island --spp 128` 渲染整岛俯视图。输出位于 `captures/moana-native-lighting`。其中的 `pbrt-*.pbrt` 是项目版 PBRT 的相机和灯光头文件。渲染脚本通过 `MOANA_ENTRIES` 传入 20 个几何入口，直接用原版 pbrt.exe 打开这些头文件会缺少整岛几何。

项目版使用 `path` 积分器和 `maxdepth=1`。最多允许 8 次相机路径上的镜面水面事件。遇到首个漫反射表面后只评估直接光，后续射线仅测试可见性，不再计算其他表面的反射。阴影直线穿过海水，与 Falcor 的 `maxBounce=0` 预览一致。原版 PBRT 的路径深度会把水面事件也算进去。PBRT 陆地使用烘焙输入的漫反射颜色，Falcor 使用体素中的漫反射率、法线分布和可见性数据。

运行 `python -B scripts\moana_comparison\render_native.py` 可用 Mogwai 渲染相同机位的 1024 spp 漫反射结果。Mogwai 内嵌 Python 使用的 NumPy 路径可通过 `MOANA_PACKAGES` 设置。输出为 `frame90-lambert-1024.exr` 和 `forest-lambert-1024.exr` 及同名 PNG。两个机位的 PBRT 和 Falcor 结果都存在时，打开 `captures/moana-native-lighting/direct.html` 可拖动分界线对照。已有原体素材质渲染时也可在页面切换。交互窗口中取消勾选 RayMarchingPass → Lambert diffuse (voxels) 即可恢复原体素反射模型。海面仍保留镜面反射和折射。

## 1280 × 540 下接近每像素一个体素的俯视机位

运行上面的 `prepare_hybrid.py` 后，在新开的 Mogwai 窗口通过 File → Load Script 打开 `C:\Users\user\MoanaVoxelBakes\hybrid\open_wide.py`。脚本将帧缓冲、RayMarchingPass 和累积输出设为 1280 × 540，使用同一份混合清单。原来的 `open_hybrid.py` 仍以 1920 × 1080 打开第 90 帧。

在 Scene → Selected Camera 中选择以下机位。俯角从水平线向下计算。

| 机位 | 构图 | 焦距 | 画幅高度 |
|---|---|---:|---:|
| Ridge overhead 74 deg | 默认机位，重点看山脊、谷地和林地，画面下方裁去部分沙滩 | 1100 mm | 24 mm |
| Whole island 27 deg | 完整岛形，保留山顶和近岸轮廓 | 1200 mm | 24 mm |

两台相机都用长焦减小近远处的像素覆盖差异，对准主山 `isMountainB` 的最细网格，体素边长约 73.98 个世界单位。主光线的像素直径约为 `命中距离 × 画幅高度 / (焦距 × 输出高度)`。相机略低于一个像素覆盖一个体素的切换阈值，保留动态 LOD。其他子场景的体素尺寸不同，三角形海面没有体素尺寸。

需要复测时，在 Default 模式下设置 `g.get_pass("Ray").set_properties({"outputVoxelFootprint": True})`，标记并读取未经累积和色调映射的 `Ray.color`。R、G 分别是主光线像素直径除以最细体素边长和当前 LOD 体素边长，B 是从 1 开始的原型编号。A 为 1 表示首次命中体素，背景和三角形海面输出全零。统计基于覆盖率随机采样前的第一次求交，采用主光线锥的近似值，不包含斜面投影拉伸。完成后将 `outputVoxelFootprint` 设回 `False`。

## 1280 × 540 的 M1 海岸和森林机位

在新开的 Mogwai 窗口通过 File → Load Script 打开 `C:\Users\user\MoanaVoxelBakes\hybrid\open_forest.py`。已有旧版混合目录时，可运行 `python -B scripts\moana_comparison\prepare_hybrid.py` 更新脚本和相机，无需重新烘焙。

默认打开 `M1 - Forest coast 1 to 1`，沿用 M1 的 44° 俯角、朝向和目标点。相机沿视线后退，配合长焦减小林地近端与远端的像素覆盖差异。目标平面的取景宽度约为 11789 个世界单位，比原 M1 宽约 8%。通过 Scene → Selected Camera 可以切换到原始 66 mm 的 `M1 - Forest coast`。两个机位都保留森林与海岸全景。

新机位按 `isMountainA` 的最细体素边长约 9.22 个世界单位校准，目标是每个体素边长约占一个像素。动态 LOD 仍开启。读取上节诊断输出时，选取 A 为 1 的像素，对 G 通道取倒数得到当前 LOD 的每体素像素数。用 B 为 1 的像素单独统计当前清单的 `isMountainA`。部分树和地面属于更粗的 `isMountainB` 网格，同一机位下约占 8 像素。海面三角形不参与体素统计。

森林海岸预览使用 +2.75 EV，保留海滩高光和树冠阴影。要恢复 M1 试拍时的亮度，在 Preview 的 ToneMapper 中将曝光补偿改为 +1.5 EV。比较线性亮度时请使用未应用曝光补偿的 EXR。

### M1 远景与 PBRT 的同机位对照

打开 `C:\Users\user\MoanaVoxelBakes\comparison\M1-wide-1024spp\compare.html` 即可拖动分界线。点击区域按钮查看左侧细网格林区、中部粗网格林区、岸边和浅水区。百分比为选框内 Falcor 平均线性亮度除以 PBRT 平均线性亮度再减一。选择原始大小可按 1280 × 540 查看细节。静态上下对照保存在 `comparison.png`，未曝光的线性图保存在 `pbrt-reference.exr` 和 `voxel.exr`。

两边使用 2100 mm 的 M1 远景、24 mm 高的画幅、针孔镜头、1024 spp 和同一张 cloudy-sunset_4K。PBRT 的水平视场角约 1.552045°。展示图统一使用 +2.75 EV。两侧使用相同的陆地基色和曲线细分，但反射模型不同。PBRT 在三角网格上使用 Lambert 漫反射，Falcor 在 19 份体素网格上使用 Frostbite 漫反射和 GGX 镜面反射。亮度差同时受反射模型和体素化影响。

两侧的海面均使用原始 osOcean 网格和折射率 1.1。为匹配直接光预览，独立构建的 PBRT v4 CPU 程序最多允许八次水面反射或折射、一次漫反射，并对环境光阴影采用直线穿过水面的近似。此实验没有还原影片的 Ptex、位移和多次漫反射。

在当前工作站复用 `hybrid/results/forest/M1-wide` 中的 `coast.exr` 和 `metrics.json`，从 Falcor 根目录执行以下命令。几何通过 `pbrt-entries.txt` 注入，单独运行 `m1.pbrt` 只会看到环境光。第 90 帧的构建和结果保留在独立目录中。

```powershell
python -B scripts\moana_comparison\build_reference.py --coast
python -B scripts\moana_comparison\reference.py --coast --test
python -B scripts\moana_comparison\reference.py --coast
& 'C:\Users\user\miniconda3\envs\gaussian_splatting\python.exe' -B scripts\moana_comparison\compare.py --coast
```

`comparison.json` 的 `metrics` 对应全图及矩形选区。若有同一次 Falcor 输出的 `coast-diag.npy`，还会生成 `first-hit-id.png` 和 `first_hit.metrics`。这些分组使用 Falcor 单帧的第一次候选命中，包含向内收缩 2 像素后的统计。编号 0 合并海面和背景。分组反映对应屏幕位置，不能精确分离 1024 次采样中各物体的贡献。

### 细化 isMountainB 的 M1 林区

在新开的 Mogwai 窗口中，通过 File → Load Script 选择 `C:\Users\user\MoanaVoxelBakes\refined\M1-AB\open_refined.py`。该入口使用默认的体素反射模型，纯 Lambert 对照由下面的独立脚本生成。手动加载时使用 `hybrid\forest.pyscene` 和 `refined\M1-AB\scene-refined.json`，分辨率为 1280 × 540。

保持原始包围盒不变，每轴分 16 段，局部烘焙 (4,5,14) 和 (5,5,14)，每块 512³，投影采样 1024，另带三层独立 LOD。旧网格使用零起点、右端不含的叶层坐标。替换区域为 X [256,384)、Y [320,384)、Z [896,960)。从旧网格副本中剔除这部分的四层数据，其他区域保留原始拟合。原始场景、原始网格和先前的 Lambert 对照均保留。

以下命令在 Falcor 根目录执行，使用已编译且支持 `--grid-block` 的 Release 烘焙器。第一条命令可用同一版程序和参数恢复检查点。粗网格剔除只需运行一次，输出目录须为新目录。已生成 `coarse\isMountainB.bin.meta` 时可跳过剔除步骤。新的清单在细块与剔除后的粗网格通过检查后生成。

```powershell
python -B scripts\moana_comparison\bake_refined.py
$root = 'C:\Users\user\MoanaVoxelBakes'
$out = "$root\refined\M1-AB"
python -B scripts\moana_comparison\cut_coarse.py "$root\grids\isMountainB\isMountainB.bin" "$out\coarse\isMountainB.bin" --min 256 320 896 --max 384 384 960
python -B scripts\moana_comparison\prepare_refined.py
& 'C:\Users\user\miniconda3\envs\gaussian_splatting\python.exe' -B -X utf8 scripts\moana_comparison\render_refined.py --manifest "$out\scene-refined.json" --out "$out\comparison"
```

### M1 只加载指定子场景

选择文件为 `E:\syc\island\island\pbrt-v4\m1-forest-subset.pbrt`。在新开的 Mogwai 中通过 File → Load Script 运行 `C:\Users\user\MoanaVoxelBakes\subset\M1\open_subset.py`。每次运行都会根据文件中启用的 Include 更新同目录的 scene-subset.json 和 pbrt-entries.txt。只手动读 JSON 时不会重新解析 PBRT。

默认保留 isMountainA、isMountainB、isCoastline、isDunesB 和三角形海面 osOcean。isMountainB 对应 M1-AB 的粗网格副本和 A、B 两块细网格。注释 osOcean 行可只加载四块陆地。取消 isPalmRig 行开头的 # 可额外加载独立棕榈树。isMountainB 要求前面有 isMountainA，isDunesB 要求前面有 isBayCedarA1/objects.pbrt。后者只定义可复用的对象。两侧共享这份预设的组件选择，Falcor 使用已烘焙的网格与 forest.pyscene，不会解析任意 PBRT 相机、材质或变换。

首次部署要求已有 M1 对照和 M1-AB 细化清单。在 Falcor 根目录执行以下命令。第一行在 C 盘生成缺失 Ptex 的兼容副本并保留原始资源。后两行分别是项目参考和原版 PBRT 的独立用法，可按需执行。

~~~powershell
python -B scripts\moana_comparison\m1_subset.py --init
python -B scripts\moana_comparison\m1_subset.py --render --spp 1024
& .\build\isMountainA-pbrt-reference-build\Release\pbrt.exe --render-coord-sys world --outfile 'C:\Users\user\MoanaVoxelBakes\subset\M1\stock-1024spp.exr' 'E:\syc\island\island\pbrt-v4\m1-forest-subset.pbrt'
~~~

只更新清单时运行 `python -B scripts\moana_comparison\m1_subset.py`。用于数值对比的项目参考仍通过 moana-pbrt.exe 和 MOANA_ENTRIES 读取烘焙时的输入及曲线三角化结果。reference-header.pbrt 只提供相机和环境光。原版 PBRT 直接打开选景文件，缺失的 Ptex 颜色取 0.5、位移取 0，其他原生材质、曲线和水面路径仍与项目参考有差异。Mogwai 交互入口使用当前 Release 的默认反射模型。移除子场景也会移除它们产生的遮挡、阴影及透过海面可见的几何。

原版配置将路径深度设为 3，为水面折射的进入和离开留出路径长度。项目版沿用深度 1 的直接照明设置，单独处理水面穿透。两者水面亮度可能有明显差别。当前子集没有独立的 isBeach 等组件，M1 画面下方能看到地表边界。若要比较体素化本身，建议用项目版参考并将体素反射模型设为 Lambert。

### M1 树冠细节与 LOD 对照

在 `C:\Users\user\MoanaVoxelBakes\subset\M1\detail` 打开 `compare.html` 可查看同一相机下的三组 1024 spp 结果。原入口 `open_subset.py` 保持自动选层。新开 Mogwai 后，载入 `open_leaf.py` 只限制 isDunesB 使用最细层，或载入 `open_detail.py` 同时细化右上角的 isMountainB。二者仍从同一份 PBRT 文件选择组件。

体素清单中每个 prototype 可指定非负整数 `maxLODLevel`，省略时沿用烘焙的可用层数。0 表示该原型只用叶层，保留原有文件和所有已上传的 LOD 数据。此上限也影响访问该原型的次级射线。固定叶层适合本次 M1 对照，切换到更远的摄像机仍会使用叶层。

右上角 C 为 256³，D、E 各为 128³，体素边长均与 A、B 相同。以下步骤复用已完成的 M1-AB 及子集。前三个细块只需烘焙一次。最后一条命令要求默认四块陆地、海面和已有的项目参考 pbrt-32spp.pfm，使用编译了原型 LOD 上限的 Release 版插件。

```powershell
python -B scripts\moana_comparison\bake_refined.py --corner
python -B scripts\moana_comparison\prepare_refined.py --corner
python -B scripts\moana_comparison\m1_subset.py --variant leaf
python -B scripts\moana_comparison\m1_subset.py --variant detail
& 'C:\Users\user\miniconda3\envs\gaussian_splatting\python.exe' -B -X utf8 scripts\moana_comparison\compare_detail.py
```

#### 三组纯 Lambert 对照

在已有的三组默认着色结果上，运行下面的命令。两次渲染按顺序执行可降低提交内存峰值。已有相同子场景的 1024 spp 项目版 PBRT 参考时可以跳过第一行。

```powershell
python -B scripts\moana_comparison\m1_subset.py --render --spp 1024
& 'C:\Users\user\miniconda3\envs\gaussian_splatting\python.exe' -B -X utf8 scripts\moana_comparison\compare_detail.py --lambert
```

输出在 `C:\Users\user\MoanaVoxelBakes\subset\M1\detail\lambert`。打开 `compare.html` 检查三种 LOD 与局部细化方案，`brdf.html` 对照细化场景的默认着色和 Lambert，`pbrt.html` 对照同一选景的项目版 PBRT。缺少对应的 PBRT 文件时只输出 Falcor 对照，补齐后在第二行加 `--report-only` 可以重新导出页面和指标。更换子场景、机位或环境光后，需要重新渲染对应的参考图和默认着色图。

三组渲染均在临时的 Release 副本中把陆地可见瓣的反射项设为单面 Lambert，保留原始法线分布、覆盖率、可见性、采样与匹配的概率密度以及三角形海面。每组都检查相机、网格清单和着色器摘要，并逐像素比对原始首命中诊断。Mogwai 日常使用的 Release 着色器保持不变。EXR 保存线性 RGB，PNG 和对照页面统一使用 +2.75 EV。

### M1 三角形沙滩和体素植被

在新版 Release Mogwai 中选择 File → Load Script，打开 `C:\Users\user\MoanaVoxelBakes\subset\M1\detail\lambert\hybrid\open_coast.py`。脚本自动加载 M1 远景、`scene-coast.json`、环境光、Lambert 着色和 +2.75 EV 预览。原来的 `open_detail.py` 仍使用体素沙滩。

- 复用原 `scene-detail.json` 中的山体与沙丘设置。海岸原型替换为 `isCoastlineVegetation.bin`，保留 xgGrass、xgFibers、xgPalmDebris。这个网格沿用原海岸的原点、体素间距、1024³ 分辨率和四层 LOD。
- 新清单的 `coast.file` 指向 `isCoastline_geometry_00001.ply`。原 PBRT 的两份沙滩 PLY 在同一位置、同一材质且内容相同，只需一份。着色采用 `coast.albedo` 的线性 RGB 漫反射率。加载器使用这个场景的二进制 PLY 布局，需要同时配置 `ocean.directory`。不要再叠加原 `isCoastline.bin`。
- 海面和沙底参与最近交点排序，直接光的阴影穿过水面、受沙底与体素遮挡。取消勾选 Ocean mesh 可单独观察沙底。体素拾取、LOD 与覆盖率诊断仍只显示体素。RayMarchingPass 的 `lambertDiffuse` 默认关闭，启用后只切换体素的反射模型，沙底始终采用 Lambert。

在已有 M1 局部细化、Lambert 和 PBRT 参考结果的机器上，可从 Falcor 根目录重现。先编译 Release 的 Voxelization 插件并同步着色器。植被烘焙支持从分块检查点续跑，原始 PBRT 文件与旧体素清单保持不变。

```powershell
$python = 'C:\Users\user\miniconda3\envs\gaussian_splatting\python.exe'
& $python -B -X utf8 scripts\moana_comparison\bake_coast_vegetation.py
& $python -B -X utf8 scripts\moana_comparison\coast_hybrid.py
```

`coast_hybrid.py` 默认渲染 1024 spp 并调用本机 `flip.exe`。可用 `MOANA_FLIP` 指定可执行文件。加 `--prepare-only` 仅生成清单和入口，加 `--spp 8` 可在独立目录快速预览，加 `--report-only` 则根据已有图像重做报告。输出目录中的 `compare.html` 对照新旧沙滩，`pbrt.html` 对照 PBRT，`flip.csv` 保存原始 EXR 与 +2.75 EV PNG 的 FLIP 结果。

若水线附近的植物碎屑仍呈格状，可再执行以下两步。需要支持一起使用 `--grid-layout` 和 `--grid-block` 的新版 LargeSceneVoxelization。

```powershell
& $python -B -X utf8 scripts\moana_comparison\refine_coast_vegetation.py
& $python -B -X utf8 scripts\moana_comparison\coast_hybrid.py --refine
```

细化版从植被粗网格副本中移除叶格索引范围 `[480,608) × [448,576) × [496,624)`，使用同一批输入几何重烘此区。新网格体素间距约 9.496 个世界单位，保留四级数据，在当前 M1 视角锁定为最细一级。合并前会检查边界和同尺度占据格。使用 `hybrid\refined\open_coast.py` 打开，两个版本的图像和清单分别保存。

## 单独查看 isMountainA 聚合植被和三角形山体

在新的 Release Mogwai 窗口中通过 File → Load Script 打开 `open_mountain_vegetation.py`。也可以打开 `C:\Users\user\MoanaVoxelBakes\grids\isMountainAVegetation\open_mountain_vegetation.py`。入口选择 1280 × 540 的 M1 长焦视角，使用原生天空、六个面光源和 Lambert 直接光照，静止时最多累积 1024 spp。

单个稀疏网格包含树冠、椰子树和面包果树。沿用原 `isMountainA.bin` 的世界原点和最细边长 9.2165966，四层分别为 1024³、512³、256³、128³。最细层在 M1 约占一个像素。独立场景借用 `coast.file` 加载 `isMountainA_geometry_00001.ply` 作为不透明山体，漫反射率为原场景的 0.22，并保留三角形海面。下方的 M1 沙丘入口同时加载山体、沙底和沙丘。

在 Falcor 根目录运行以下命令可独立复现完整的 CPU 烘焙，使用原始 PBRT 几何、1024 次投影采样和分块断点。已有成品时只校验并更新该实验的清单和入口。仅检查现有网格时加 `--check-only`。设置 `MOANA_GRIDS` 和 `MOANA_PBRT` 可切换数据根目录。

```powershell
python -B scripts\moana_comparison\bake_mountain_vegetation.py
```

## isDunesB 沙丘地形与体素植被

在新开的 Release Mogwai 中用 File → Load Script 选择 `C:\Users\user\MoanaVoxelBakes\grids\isDunesBVegetation` 下的一个入口。

- `open_dunes_vegetation.py` 单独查看沙丘、植被和海面。
- `open_m1_dunes.py` 加载 M1 精细子集。A 山、海岸沙底和 DunesB 沙丘各自使用三角形地形和独立的漫反射率。B 山仍用旧的混合网格和 A–E 细块。

两者均使用 1280 × 540 的 M1 长焦机位、原生天空、六个面光源和 Lambert 直接光照。两个原始沙丘 PLY 都使用 soilSimple。合并后共 38,642 个三角形，线性 RGB 为 (0.49, 0.43, 0.39)。新 `coast` 支持在同一个海面场景中提供多个带有 `file` 与 `albedo` 的地表对象，兼容旧的单对象格式。它们按清单顺序共用一份地形 BLAS。需要配套的 Voxelization 插件和 Ocean.slang、RayMarching.ps.slang。

植被保留 xgTreeSkyLine、xgTreeFill、xgRoots、xgTreeSpecific 和 xgPandanus 五组。M1 固定使用 1024³ 最细层，体素边长 8.65333176。已发布数据复用 1,406,307 个纯植被叶节点，剔除 253,714 个纯地形叶节点并重拟合 19,413 个混合叶节点。独立烘焙可能有浮点差异。原四层混合网格仍在原目录中。

下列命令分别校验现有数据或生成两个入口。若无成品，第二条命令会从原始 PBRT 三角形进行完整的最细层 CPU 烘焙。只生成烘焙源与命令可用 `--prepare-only`。需要独立四层时指定 `--lod-levels 3` 与另一空的 `--out` 目录。生成 M1 组合清单需要原有 M1 精细海岸清单和已拆分的 A 山。

```powershell
python -B scripts\moana_comparison\bake_dunes_vegetation.py --check-only
python -B scripts\moana_comparison\bake_dunes_vegetation.py --m1
```

在 `captures/moana-dunes-m1/compare.html` 查看两组 1024 spp 对照。M1 前后对照仅切换沙丘的表示，A 山和海岸两边都已经拆分。

## 估算整岛按世界坐标分块的数量

在 Falcor 根目录用安装了 NumPy 的 Python 运行。脚本只读取现有网格并生成规划报告，保留原来的场景和烘焙结果。

按 M1 长焦机位的 1280 × 540 画面规划整岛时，最细边长取原 `isMountainB` 的 1/8。每块的世界空间范围固定，四层依次为 512³、256³、128³、64³，所有层共享块坐标。这里的 `--levels 4` 对应 CPU 烘焙器的 `-l 3`。

```powershell
python -B scripts\moana_comparison\plan_world_grid.py --pitch 9.247580528259277 --block-size 512 --levels 4 --block-lods --output captures\moana-world-grid\m1-blocks.json
```

报告中的 `candidateBlocks` 每块只列一次。`xyz` 对应 `--grid-block 32 X Y Z` 的三个索引，`candidateSources` 按 `voxelSources` 的父目录名标识可能相交的几何来源。用原始几何做最终筛选，避免按旧网格裁掉漏采的三角形。统一网格的原点不同于旧的局部烘焙，旧块不能按索引直接拼入。

如需比较每层单独分块的方案，可省略 `--block-lods`。

```powershell
python -B scripts\moana_comparison\plan_world_grid.py --pitch 8 --block-size 256 --levels 4 --output captures\moana-world-grid\plan-m1.json
```

`--pitch` 指定最细体素的世界空间边长，`--block-size` 指定每块沿一轴的体素数，`--levels` 包括最细层。每升一级，体素边长和块的世界空间边长都翻倍，块坐标按各轴整除 2 合并。此处估算的是独立分块的各级数量，现有烘焙器的 `-l 3` 则在同一个块内生成三个额外层级。

报告中的 `voxelSources` 列出独立的 PBRT 烘焙入口，海岸仅使用 `isCoastlineVegetation`。各级共用 `trianglePass` 下的海面和海岸沙底。单独的 `isBeach` 仍参与体素化。候选块按旧网格非空叶格的包围盒统计，实际分块仍需按原始几何求交。报告仅用于规划，不能直接在 Mogwai 中加载。

## 第 90 帧局部细化（1280 × 540）

在上面的 M1 海滩混合细化版和 `comparison/frame90-1024spp/camera.json` 已就绪时，从 Falcor 根目录运行以下命令。使用带 NumPy 的 Python 和支持同时指定 `--grid-layout`、`--grid-block` 的烘焙器。

```powershell
& $python -B -X utf8 scripts\moana_comparison\refine_frame90.py
```

脚本按原始 `isMountainB` 叶格坐标截取两个立方体，从原三角形重新烘焙，每块保留四级 LOD 和 1024 投影采样。右侧从 `(480,344,928)` 起取 64³，细化为 256³。中央从 `(512,408,560)` 起取 256³，细化为 512³。两个立方体都避开了 M1 已有的 A 至 E 区域。

输出在 `MOANA_GRIDS/refined/frame90` 下。中断后重复命令可复用分块断点。`--region right` 或 `--region center` 只处理指定细块。`--assemble-only` 用两个已完成的细块和单独裁剪的粗网格生成清单，不重新烘焙。使用 Mogwai 打开该目录下的 `open_frame90.py` 查看 Lambert 结果，保留原来的三角形海面和沙滩。

需要离线渲染时，在清单生成后用安装了 NumPy、OpenEXR 和 Pillow 的 Python 运行以下命令。

```powershell
& "$env:LOCALAPPDATA\Python\pythoncore-3.14-64\python.exe" -B -X utf8 scripts\moana_comparison\render_frame90.py
```

脚本先通过首命中编号检查两个新网格是否可见，然后重置累积器，按第 90 帧的水平视场角和镜头参数渲染 1280 × 540、1024 spp 的 Lambert 图像。在 `refined/frame90/render` 中，`frame.exr` 为未曝光的线性 RGB，`preview.png` 为同一帧加 1.5 EV 的 sRGB 预览，`capture.json` 记录相机、场景清单与首命中统计。脚本会保留已有的 `frame.exr`。

## 第 90 帧比较条件

- 两侧读取 island.pbrt 中启用的 LookAt、FOV、screenwindow、光圈半径和对焦距离，输出 1920 × 804，每像素 1024 个样本。Falcor 在 1920 × 1080 内扩展垂直视野，再取第 138 到 941 行，不缩放。Falcor 每帧采样一次镜头圆盘并朝向焦点，近似 PBRT 的逐样本薄透镜。
- 两侧只使用 cloudy-sunset_4K 环境光的直接照明。PBRT 使用等面积环境贴图和 path 积分器，maxdepth 为 1。Falcor 使用对应的经纬度贴图和 RayMarchingPass，maxBounce 为 0。两张图都没有按亮度单独归一化。
- PBRT 参考图使用项目烘焙时的曲线细分、三角形、实例变换和常量漫反射材质。贴图回退、无位移和环境光设置与烘焙实验一致。原始影片的 Ptex、面光源及多次反弹不在本次对照中。
- 参考程序复用本机的 PBRT v4 相机、zsobol 采样器、三角形表面交互、材质、光源、积分器与胶片。为容纳整岛，在独立构建目录中接入 Embree 3 和烘焙器的 PBRT 读入函数。frame90.pbrt 只定义相机及照明，几何由 pbrt-entries.txt 指向的场景文件提供。应使用 reference.py 启动。
- 绝对误差在原始线性 RGB 下逐像素计算。明度采用 Rec.709 权重。区域坐标从左上角开始，右下角不含在内。展示图统一增加 1.5 EV 后截断到 0 到 1 并进行 sRGB 编码。difference.png 显示线性 RGB 绝对差放大 4 倍后的结果。

## 在当前工作站重现第 90 帧

从 Falcor 根目录执行。需要现有的 Mogwai、VoxelizationCore 和 PBRT v4 Release 构建、VS 2022、dyagn 的 Embree 3 及先前转换的 HDR 环境贴图。输入根目录可分别用 MOANA_GRIDS 和 MOANA_PBRT 修改。重新执行会更新同名对照文件。

```powershell
python -B scripts\moana_comparison\build_reference.py
python -B scripts\moana_comparison\reference.py --test
$script = (Resolve-Path scripts\moana_comparison\voxel.py).Path
$dst = 'C:\Users\user\MoanaVoxelBakes\comparison\frame90-1024spp'
New-Item -ItemType Directory -Path $dst -Force | Out-Null
& .\build\windows-ninja-msvc\bin\Release\Mogwai.exe --headless --script $script --logfile "$dst\falcor.log" *> "$dst\falcor-stdout.log"
python -B scripts\moana_comparison\reference.py
& 'C:\Users\user\miniconda3\envs\gaussian_splatting\python.exe' -B scripts\moana_comparison\compare.py
```
