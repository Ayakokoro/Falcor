# isBayCedarA1 的三角网格 PT 与烘焙 GPIS

[isBayCedar.pyscene](isBayCedar.pyscene) 加载整棵树。树皮有 7,820,760 个三角形，叶片有 7,544,448 个三角形。地面额外使用两个三角形。相机位置来自模型附带的 `isBayCedarA1_world_final.ini`，取景按 16∶10 画幅调整。

原始 VKS 给出了两个材质的逐面索引和顶点法线，UV 恒定。目录里的两张 VKT 分别是恒定的高光和法线数据，没有反照率贴图。此场景使用自设的棕色树皮、绿色双面薄叶、环境光、方向光和接收阴影的地面。可以在场景文件中修改这些设置。

## 准备几何

若已有 `geometry/model.json` 和 171 个 PLY 文件，可直接渲染。其他机器需要从原始资产重新生成几何。在仓库根目录使用带 NumPy 的 Python 运行

```powershell
python Scene/isBayCedar/PrepareBayCedar.py "D:\scene\isBayCedar\isBayCedarA1\isBayCedarA1.vks"
```

转换脚本针对该模型附带的 VKS v1。它将坐标和法线映射到 OBJ 的 Y 向上坐标系，按材质划分网格，合并位置和法线均相同的顶点，并核验索引能还原原始三角形。生成的本地文件约 414 MiB，保存在 `Scene/isBayCedar/geometry`，不加入 Git。运行场景时无需访问原始 VKS 或 OBJ。

## 三角网格 PT

在 Mogwai 中加载 [RenderPT.py](RenderPT.py)，或在已编译的 Falcor Python 环境中运行以下命令。使用内置 VBufferRT、PathTracer、AccumulatePass 和 ToneMapper，最多 12 次表面反弹，启用俄罗斯轮盘赌。各几何块独立构建光线追踪加速结构。

```powershell
$bin = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$bin;$env:PATH"
$env:PYTHONPATH = "$bin/python;$env:PYTHONPATH"
python Scene/isBayCedar/RenderPT.py --width 1920 --height 1200 --samples 1024 --detail --output build/isBayCedar/cedar-pt-1920.png
```

`--detail` 会在全树图之后使用同一场景渲染枝叶近景。每张 PNG 对应一个保存色调映射前线性 RGB 的 NumPy 数组。省略所有参数时只渲染 1280 × 800 的全树图，每像素 256 个样本。

## 离线烘焙与 GPIS 渲染

在仓库根目录、已配置的 VS2022 构建和上述 Falcor Python 环境中运行。已有 VDB 时可以跳过编译和烘焙，直接用 [RenderGPIS.py](RenderGPIS.py) 加载。渲染只需相机、环境图和烘焙场，无需原网格。Mogwai 加载该脚本时默认打开 385³ 版本。

```powershell
cmake --build build/windows-vs2022 --config Release --target FoliageGPISBake LatticeGPISPass
$out = "build/isBayCedar"
New-Item -ItemType Directory -Force $out | Out-Null
& "$bin/FoliageGPISBake.exe" Scene/isBayCedar/geometry "$out/cedar-385.vdb" 385
python Scene/isBayCedar/RenderGPIS.py --detail
```

最后一个烘焙参数是每轴节点数 N，范围为 65 到 769。实际可用分辨率受内存、显存以及能否解析树干限制。每个文件对应一个分辨率和 (N−1)³ 个几何单元。385³ 的节点间距为 0.220774，513³ 为 0.164926，单位与原网格相同。VDB 文件分别约 43.6 和 78.1 MiB，GPU 还需展开几何场并加载材质。

[FoliageGPISBake](../../Source/Tools/MeshSDFBake/FoliageGPISBake.cpp) 专门读取 PrepareBayCedar 生成的分材质二进制 PLY。它按块读取三角形，检查总面数和表面积守恒。单个场的均值、振幅、相关长度随空间位置变化。以 h 表示节点间距。

- 主干与可解析的粗枝使用截断到 h 的最近三角形距离。三个轴向做有向交点扫描，忽略进出不平衡的扫描线，至少两票判为内部。振幅取 0.035h，相关长度取 0.55h。
- 叶片为开放薄片。烘焙器将三角形递归二分到最长边不超过 0.8h，再将每片面积按质心的三线性权重分到八个节点。用局部叶面积和未解析枝条面积估算各向同性的射线进入率 λ = (0.5 A_leaf + 0.25 A_twig) / h³。复用密度场的 normalizedMean 函数，令 μ/σ = normalizedMean(√(2π) ℓ λ)，σ = 0.24h，ℓ = 0.32h。树干内部保留实心，外部在两种候选均值中取较小者，并使用相应的核参数。
- 以上核参数是经验值。两种区域共享一维 Lattice 求交和分段三次 Hermite 插值。步长为 0.16h，核支撑半径为 3ℓ。每个 VDB 的 sdf 和 mean_L1 共享同一份均值，filtered 启用空间变化的随机项，meanOnly 将振幅置零。这里使用固定网格，没有运行时 clipmap 切换。
- 材质按局部表面积平均线性 RGB，使用漫反射着色，几何与颜色的回归系数为零。单片叶子的方向、透射和高光没有保留。方向光、环境贴图和地面尺寸匹配 PT 设置。地面由渲染器解析求交，未写入 VDB。

## 对照与验证

在上面的 PT 参考和 385³ GPIS 全景、近景都完成后，继续运行

```powershell
& "$bin/FoliageGPISBake.exe" Scene/isBayCedar/geometry "$out/cedar-513.vdb" 513
python Scene/isBayCedar/RenderGPIS.py --detail --mean-only
python Scene/isBayCedar/RenderGPIS.py --detail --asset "$out/cedar-513.vdb" --output "$out/cedar-gpis-513.png"
python Scene/isBayCedar/RenderGPIS.py --detail --primary --samples 64
python Scene/isBayCedar/RenderGPIS.py --detail --primary --samples 64 --mean-only
python Scene/isBayCedar/RenderGPIS.py --detail --primary --samples 64 --asset "$out/cedar-513.vdb" --output "$out/cedar-gpis-513-primary.png"
python Scene/isBayCedar/ValidateGPIS.py
```

[ValidateGPIS.py](ValidateGPIS.py) 将指标写入 `build/isBayCedar/gpis-metrics.json`。覆盖率图用 640 × 400、64 spp，原网格 GBufferRT 仅统计 y > 0.0001 的首碰，GPIS 的 `--primary` 关闭地面，可能额外看见少量地下树根。两者像素采样滤波也有差异。已有网格覆盖率时可用 `--reuse-mesh` 跳过重新加载几何。

覆盖率是全图首碰概率的平均，覆盖率 MAE 是逐像素概率差的绝对值再平均。光照图将 1920 × 1200、1024 spp 的 PT 在线性 RGB 中按 3 × 3 像素平均，再与 640 × 400、128 spp 的 GPIS 比较，包含材质、光照与几何近似的共同影响。

| 表示 | 全景覆盖率 | 近景覆盖率 | 全景覆盖率 MAE | 全景线性 RGB MAE |
| --- | ---: | ---: | ---: | ---: |
| 三角网格 | 26.24% | 91.26% | — | — |
| 385³ 仅均值 | 14.99% | 52.02% | 11.36% | 0.0921 |
| 385³ GPIS | 24.58% | 91.08% | 2.54% | 0.0279 |
| 513³ GPIS | 24.47% | 90.54% | 2.43% | 0.0274 |

随机项显著恢复了树冠覆盖，但稀疏细枝仍然偏淡，近景叶缘趋于平滑。平均覆盖率相近不能说明单片叶子的形状或遮挡顺序相同。

## 一个像素对应一个体素

[RenderVoxelScale.py](RenderVoxelScale.py) 用相机目标点所在的垂直于视线的平面作为基准。设目标距离为 D，相机感光面高度为 S，焦距为 f，体素边长为 h，则理想图像高度为 D × S / (f × h)。取最接近的 5 的整数倍作为高度，保持 16∶10。透视下，靠近相机的体素占据更多像素。

| 烘焙网格 | 体素边长 | 全景分辨率 | 全景像素边长 | 近景分辨率 | 近景像素边长 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 385³ | 0.22077 | 472 × 295 | 0.22090 | 80 × 50 | 0.21714 |
| 513³ | 0.16493 | 632 × 395 | 0.16497 | 104 × 65 | 0.16703 |

准备好上述两份 VDB 和网格后，在 Falcor Python 环境中运行

```powershell
python Scene/isBayCedar/RenderVoxelScale.py pt
python Scene/isBayCedar/RenderVoxelScale.py gpis
python Scene/isBayCedar/RenderVoxelScale.py compare
```

两条路径均在各自的目标分辨率直接渲染 256 spp。结果在 `build/isBayCedar/voxel-scale`。比较脚本检查机位、采样数和图像尺寸，在同尺寸的线性 RGB 数组上计算误差。沿用原先的像素采样方式，PT 在像素内分层抖动，GPIS 使用覆盖邻近像素的帐篷滤波。因此锐度差异也包含像素滤波的影响。
