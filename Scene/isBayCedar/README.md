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

## 由三角网格短射线拟合树冠 GPIS

[BakeVisibilityFit.py](BakeVisibilityFit.py) 读取既有的 `cedar-385.vdb` 和 `geometry`，依次编译两个小工具、导出基础场、采集三角网格监督、运行 CUDA PyTorch 优化并回写独立资产。需要安装 CUDA 版 PyTorch，VDB 回写和 Falcor 渲染沿用上面的 Release 环境。训练保留原始 VDB，生成的 `cedar-fit-385.vdb` 可直接作为 `RenderGPIS.py --asset` 的输入。可用 `--stage tools`、`prepare`、`fit`、`publish` 单独运行各阶段。

```powershell
$d = "build/isBayCedar/visibility-fit"
python -B Scene/isBayCedar/BakeVisibilityFit.py
python -B Scene/isBayCedar/RenderGPIS.py --asset "$d/cedar-fit-385.vdb" --detail --output "$d/preview.png"
```

### 拟合目标与适用范围

- [CedarRays.cpp](CedarRays.cpp) 把原始三角形按包围盒索引到规则网格。在每个随机树冠节点周围边长为 h 的立方体内均匀抽取 32 个中心，方向在球面均匀分布。每条弦长 8h，双面求交记录两侧各 4h 是否碰到任意三角形。两半都未命中时，整段透射标签为 1。开放薄叶没有封闭体的内部，本次直接监督短弦可见性，未使用双板的体内占据标签。
- [FitVisibility.py](FitVisibility.py) 固定空气、已解析木质节点、材质及相关长度。排除离散采样点插值涉及已解析木质节点的弦，在余下的树冠和空气上使用 ℓ = 0.32h，Δ = 0.5ℓ。先按初始均值及周围 27 个节点的平均值共享一组修正，再对每个树冠节点优化均值的加性修正和振幅的对数修正。两步均带二次正则项。
- 训练时对一条弦上的 101 个点构造归一化离散高斯卷积矩阵 W。令 e 为正的单位常量向量，b = We，z = W(I − eeᵀ)ξ，其中 ξ 是独立标准正态向量。给定 z 后，每个弦段所有离散场值为正的概率为 Φ(minᵢ ((μᵢ/σᵢ + zᵢ)/bᵢ))。空气正均值、零振幅处用很小的正分母作数值保护。前半、后半与整段复用同一组噪声。用独立的正负噪声对之间的误差乘积估计概率平方误差，三个目标的权重依次为 0.25、0.25、0.5。
- 每个节点的第一条随机弦留作验证。385³ 测试生成 43,674,976 条弦，剔除混合木质区域的弦后有 31,014,346 条训练弦。从留出集中抽取 262,144 条，用加权 Brier 分数选择迭代轮次。结果写入 `full/fit.json`。此处记录的是离散近似的误差，实际图像仍使用原来的分段三次求交器。

### 渲染验证

需要上面已有的 `cedar-mesh*.coverage.npy` 和 `cedar-pt-1920*.npy` 两组参考。若只缺网格掩膜，可在 `Scene/isBayCedar` 目录执行 `python -B -c "from ValidateGPIS import capture_mesh_coverage; capture_mesh_coverage()"`。验证图像全程未参与优化。从仓库根目录运行以下命令，离线对比页写入 `$d/report.html`。

```powershell
$prior = "prior=build/isBayCedar/cedar-385.vdb"
$fit = "cedar-fit-385=$d/cedar-fit-385.vdb"
python -B Scene/isBayCedar/ValidateVisibilityFit.py --out "$d/coverage" --samples 64 --asset $prior --asset $fit --asset "pooled=$d/pooled.vdb" --asset "step75=$d/step75.vdb" --asset "step100=$d/step100.vdb" --asset "step25=$d/step25.vdb"
python -B Scene/isBayCedar/ValidateVisibilityFit.py --out "$d/lit" --samples 128 --lit --asset $fit --asset $prior
python -B Scene/isBayCedar/ReportVisibilityFit.py
```

原始场、分组修正和逐节点拟合均用 0.5 倍最短相关长度的格距。`step25`、`step75`、`step100` 仅把逐节点拟合后的格距改为 0.25、0.75、1.0 倍。覆盖率 MAE 衡量逐像素误差，平均覆盖率反映总体遮挡偏差，两者可能朝不同方向变化。光照指标还包括原有的材质简化、像素滤波和采样误差。

## 体素与像素等尺度的 LOD 外观实验

[RenderVisibilityLOD.py](RenderVisibilityLOD.py) 用同一网格分别拟合 385³ 和 196³ 两档，保留原始树冠材质和 Δ = 0.5 ℓmin。烘焙器的节点间距为最长边除以 N − 7，因此 196³ 的间距正好是 385³ 的两倍。这里的粗档来自原三角网格的独立拟合。此实验没有测试直接从已拟合细场生成粗场的能力。

| 节点数 | 体素边长 | 全景 | 近景 |
| --- | ---: | ---: | ---: |
| 385³ | 0.220774 | 472 × 295 | 80 × 50 |
| 196³ | 0.441548 | 240 × 150 | 40 × 25 |

在以上 Release、PyTorch 和模型环境中，完成 385³ 拟合后执行以下步骤。原始与拟合后的 196³ 资产已经存在时可跳过前两行。

```powershell
& "$bin/FoliageGPISBake.exe" Scene/isBayCedar/geometry build/isBayCedar/cedar-196.vdb 196
python -B Scene/isBayCedar/BakeVisibilityFit.py --resolution 196
python -B Scene/isBayCedar/RenderVisibilityLOD.py pt
python -B Scene/isBayCedar/RenderVisibilityLOD.py coverage
python -B Scene/isBayCedar/RenderVisibilityLOD.py lit
python -B Scene/isBayCedar/AnalyzeVisibilityLOD.py
```

主实验每张图 256 spp。复测 40 × 25 的近景时，在三个渲染命令后分别添加 `--samples 2048 --detail-check` 再运行一次，最后重新执行分析脚本。复测使用另一段 GPIS 随机种子，写到独立子目录。输出为 `build/isBayCedar/visibility-lod/report.html` 和 `metrics.json`。

- 通过相机目标平面的像素边长匹配体素大小，保持相机、焦距和 16∶10 画幅。每个输出分辨率直接渲染，无需缩放高分辨率图像。在 196³ 对应的小画幅上额外渲染同视角的 385³ 拟合场，用于在固定图像分辨率下比较两个 LOD。
- 三角网格使用 GBufferRT 的首碰，PathTracer 计算光照。相机抖动在一帧内全图共享，每帧由实际命中位置重投影恢复并检查。额外渲染一圈像素，保持内部射线方向，为边缘提供完整的帐篷滤波支撑。同一批样本同时输出像素内均值和单位帐篷滤波的参考。默认对比后者，使参考和 GPIS 使用相同的像素滤波。两者的采样序列不同。
- 每个视角单独计算线性 RGB 和首碰概率的 MAE、RMSE。相邻像素覆盖率差的均方根表征边缘对比强度，GPIS 项通过 8 批样本的方差校正，网格参考固定。它只能反映整体强度，不能判断每个空隙的位置是否正确。地面处理和材质近似仍沿用本场景原有约定。

## 区分基础色、法线和材质模型的影响

[RenderNormalMaterial.py](RenderNormalMaterial.py) 和 [AnalyzeNormalMaterial.py](AnalyzeNormalMaterial.py) 使用上一节同一套拟合资产、相机及光照数组，需先完成主实验和 40 × 25 的 2048 spp 复测。按以下顺序运行，报告保存在 `build/isBayCedar/normal-material/report.html`。

```powershell
python -B Scene/isBayCedar/RenderNormalMaterial.py mesh
python -B Scene/isBayCedar/RenderNormalMaterial.py gpis
python -B Scene/isBayCedar/AnalyzeNormalMaterial.py
```

- 网格用同一条主射线取得着色法线、树木命中和树皮或叶片的基础色。GPIS 通过 `normalDepth` 和 `color` 取得同一次实现的法线和反照率。两种场景均使用帐篷滤波，各自的随机实现及首碰位置不同。
- 对无阴影 Lambert 直射，逐像素比较命中条件下反照率 a 与受光余弦 c 的均值及协方差。以两种方法命中率的较小值为共同覆盖率。先分解 E[ac] 的差，再乘以共同覆盖率与光照强度。超出的覆盖概率单独计算。各项绝对值不可相加当作误差占比。透射列采用双半球漫反射与漫透射的简化估计。
- 完整路径对照保持网格不变，依次用原始 PT、关闭叶片漫透射、再把叶片和树皮折射率设为 1 的 PT 与固定 GPIS 图比较。脚本只在内存中临时切换材质参数。第三组的标准材质仍有别于 GPIS 的 Lambert，剩余误差还包括阴影、遮挡、反弹等因素。

## 透射率和首碰法线联合拟合

这组测试从已有的 196³ 透射率拟合结果开始。相机、材质、已解析木质节点与一维格距 Δ = 0.5 ℓmin = 0.16h 固定。每组追加三轮训练。各向同性组只更新 μ 和 log σ，方向核组还学习对称正定的精度矩阵 Q。两组分别测试法线损失权重 λ = 0、1、8。λ = 0 的同轮次对照用来区分额外训练和法线监督的作用。

### 监督和估计

- [CedarRays.cpp](CedarRays.cpp) 接受可选的最后一个输出路径。原 8 个 float 的射线记录不变。附加文件每条射线含 4 个 float，分别为沿 +d 遍历从 −4h 到 +4h 的首碰插值着色法线和相对中点的有符号距离 t/h。法线朝向 −d，未命中时全部写零。
- [FitJointNormal.py](FitJointNormal.py) 保留原来的透射率目标。对每个方向 ω，联合响应为 C(ω) = E[H max(0, n·ω)]，H 指示整段是否命中，n 是首次进入时的单位法线。未命中的目标为零。在 12 个球面分布的探测方向上平均预测 C 与网格样本的平方误差，乘 λ 后加到透射率损失。两项均用独立噪声对之间的误差乘积估计。首碰法线项只用初始场在起点满足 μ > 5σ 的射线。起点已经在内部的质量单独处理，不给它指定法线。
- 给定正交剩余噪声 z，记 xᵢ = (μᵢ/σᵢ + zᵢ)/bᵢ，Sᵢ = Φ(minⱼ≤ᵢ xⱼ)。首次进入区间 i 的条件概率为 pᵢ = Sᵢ₋₁ − Sᵢ。在每个 pᵢ > 10⁻⁶ 的区间抽 U ∈ (Sᵢ,Sᵢ₋₁)，用同一个 Z = −Φ⁻¹(U) 恢复两端场值与导数，计算三次 Hermite 首根和轴向导数，再按当前核补采横向梯度。各区间响应按 pᵢ 求和。区间质量、抽样上下界和简单根的位置均参与反传，掠射根的导数有数值截限。
- [DirectionalCanopy.py](DirectionalCanopy.py) 在线性插值 Q 后用 ℓ(d) = (dᵀQd)⁻¹ᐟ²。每次更新后将主轴相关长度投影回 [0.32h, 0.55h]。训练在投影精度上预计算 7 个滤波器，相邻滤波器作用于同一组一维系数，插值后重新归一化。法线包含精度变化引起的梯度，随机部分按给定轴向导数的条件分布生成。[CedarField.cpp](CedarField.cpp) 把以体素为单位的 Q 除以 h² 后写到原渲染器支持的两张精度网格，并启用梯度矩元数据。
- 短射线的 101 个离散点可能漏掉相邻正值点之间的穿越，代理三次段也没有在体素边界额外切分。图像验证使用未修改的 Falcor 分段三次求交器。在方向核的数值对照中，0.32h 各向同性极限下使用同一组噪声，两种法线恢复方法平均分量差约 7×10⁻⁹。

### 复现

先完成 196³ 可见性拟合、上一节的近景 2048 spp 参考和法线分析。沿用开头的 Release 环境，在仓库根目录运行。方向核的批大小减半，梯度累积次数加倍，每次优化步使用的透射率射线数相同。每种核内部使用相同的训练顺序和透射率噪声。

```powershell
$b = "build/isBayCedar/visibility-fit-196"
$w = "build/isBayCedar/joint-normal-196"
$src = "build/isBayCedar/cedar-196.vdb"
python -B Scene/isBayCedar/BakeVisibilityFit.py --work $w --stage tools
& "$w/CedarRays.exe" Scene/isBayCedar/geometry "$b/base" "$w/chords32.f32" 32 51257 "$w/normals32.f32"
& "$w/CedarRays.exe" Scene/isBayCedar/geometry "$b/base" "$w/test.f32" 2 918279 "$w/test-normals.f32"

$weights = [ordered]@{control=0; light=1; joint=8; tensor_t=0; tensor_light=1; tensor=8}
foreach ($label in $weights.Keys) {
    $mode = "apply"
    $options = @()
    if ($label.StartsWith("tensor")) {
        $mode = "apply-directional"
        $options = @("--directional","--batch","16384","--normal-batch","2048","--accumulate","48")
    }
    python -B Scene/isBayCedar/FitJointNormal.py --name $label --weight $weights[$label] @options
    & "$w/CedarField.exe" $mode $src "$w/$label/fitted" "$w/$label.vdb" 0.5
    python -B Scene/isBayCedar/ValidateJointNormal.py --model "$w/$label.vdb" --name $label --spp 2048
}
python -B Scene/isBayCedar/TestJointNormal.py --directional control light joint tensor_t tensor_light tensor
python -B Scene/isBayCedar/ReportJointNormal.py
```

[TestJointNormal.py](TestJointNormal.py) 在同一棵树上重新生成的 597,638 条短射线中保留 437,434 条不涉及木质节点的射线。首碰指标使用其中 180,885 条满足起点条件的射线。测试用的 32 个探测方向和太阳方向与训练方向分开。所有组都用相同的评估格点支撑与随机数，差值标准误按生成节点分组估计。相机验证采用 40 × 25 的体素等尺度近景、帐篷滤波和 2048 spp，误差在线性空间计算。[交互报告](../../build/isBayCedar/joint-normal-196/report.html) 可以在完整光照、透射率、首碰受光、法线 Y 分量和误差图之间切换，汇总数据在同目录的 `metrics.json`。

## 相关长度上限与条件法线实验

本节从同一个 196³ 透射率拟合场出发，沿用上面的训练、独立测试射线与 2048 spp 相机参考。约束最短相关长度为 0.32h，保持格距 0.16h。将最长主轴上限从 0.55h 提到 2h 后，离线一维系数范围从 ±36 扩到 ±63，以覆盖短射线两端各 3ℓ 的支撑。保留原来的 7 个滤波器，在长相关长度段增加 13 个按精度对数分布的滤波器。测试时统一使用扩大后的支撑和配对随机数。训练时不同上限对应的噪声向量长度不同，不能认为训练中的每次随机实现都完全相同。

以 p 表示命中概率、C 表示命中后的期望正余弦。联合损失包含透射率和 pC，移除显式透射率项后 pC 仍受可见性影响。因此还单独计算条件损失。它只使用三角网格命中的射线，每条射线的四组噪声对分为两半。每半用受光矩除以对应的首次进入概率估计 C。两半误差相乘后在方向上取平均。任一半估计概率低于 0.02 就跳过该样本。比值估计有有限样本偏差。该实验改变了学习率和正则强度，应与同设置下的事后截断结果一起看。

| 输出名 | 优化目标与控制变量 |
| --- | --- |
| tensor | 上节的 0.55h 联合拟合，作为对照 |
| narrow_n、wide_n | 分别用 0.55h 和 2h 上限，仅拟合 pC，保留原正则 |
| wide_joint | 2h 上限，联合拟合 T 和 pC |
| wide_long | 2h 上限，拟合 pC 七轮，提高学习率、减弱正则 |
| wide_cond | 2h 上限，仅拟合条件 C，提高学习率、减弱正则 |
| clamped | 固定 wide_cond 的 μ、σ 和特征向量，把过长的相关长度截到 0.55h，无额外训练 |
| forced | 从训练网格首碰样本按三线性权重累积法线二阶矩。最大特征值对应的主轴取 0.32h，其余两轴取 2h，固定原始透射率拟合的 μ、σ。未观测节点保留初始核 |

在仓库根目录使用前述环境。构造强制方向对照还需要 SciPy。编译工具时沿用当前的 [CedarField.cpp](CedarField.cpp)，它在 `apply-directional` 中可额外接收以体素为单位的最长相关长度。保持原文件的最短相关长度和格距。

```powershell
$d = "build/isBayCedar/joint-normal-196"
$w = "build/isBayCedar/normal-limit-196"
$src = "build/isBayCedar/cedar-196.vdb"
python -B Scene/isBayCedar/BakeVisibilityFit.py --work $w --stage tools
$fit = @("Scene/isBayCedar/FitJointNormal.py","--work",$w,"--data",$d,"--directional","--weight","8")
$batch = @("--batch","16384","--normal-batch","2048","--accumulate","48")
python -B @fit @batch --name narrow_n --visibility-weight 0
python -B @fit @batch --name wide_n --visibility-weight 0 --max-ell 2
python -B @fit @batch --name wide_joint --max-ell 2
python -B @fit @batch --name wide_cond --max-ell 2 --visibility-weight 0 --conditional --pairs 4 --lr 0.08 --regularization 0.1
python -B @fit --name wide_long --max-ell 2 --visibility-weight 0 --epochs 7 --lr 0.1 --regularization 0.1
python -B Scene/isBayCedar/ForceNormalAxes.py
python -B Scene/isBayCedar/ForceNormalAxes.py --clamp-conditional
foreach ($label in @("narrow_n","wide_n","wide_joint","wide_cond","wide_long","forced","clamped")) {
    $bounds = @()
    if ($label -notin @("narrow_n","clamped")) { $bounds = @("2") }
    & "$w/CedarField.exe" apply-directional $src "$w/$label/fitted" "$w/$label.vdb" 0.5 @bounds
    python -B Scene/isBayCedar/ValidateJointNormal.py --work $w --model "$w/$label.vdb" --name $label --spp 2048
}
python -B Scene/isBayCedar/TestJointNormal.py --work $w --data $d --directional --max-ell 2 tensor narrow_n wide_joint wide_n wide_cond wide_long forced clamped
python -B Scene/isBayCedar/ReportNormalLimit.py
```

[交互报告](../../build/isBayCedar/normal-limit-196/report.html) 中包含近景渲染、条件受光、替换命中率实验、实际主轴长度分位数和独立短射线配对测试。所有实验限定在同一份资产和有限训练预算内，测得的是当前方法可达到的结果，无法证明整个 GP 类的表示极限。

## 两个独立方向核的叠加

沿用前一节的 196³ 透射率场与射线。令 $h$ 为体素宽度，$G_1,G_2$ 为沿同一条射线采样、系数相互独立、逐点方差为 1 的格点噪声，$k_1,k_2$ 为其协方差。当前版本固定方差各占一半，两个核分别拟合对称正定精度矩阵 $Q_1(x),Q_2(x)$，共享均值 $\mu$ 和总振幅 $\sigma$。

$$
F(x)=\mu(x)+\frac{\sigma(x)}{\sqrt 2}\,[G_1(x)+G_2(x)],\qquad
K_F(x,y)=\frac{\sigma(x)\sigma(y)}2[k_1(x,y)+k_2(x,y)].
$$

单位射线方向 $d$ 上，分别从三线性插值的 $Q_i$ 得到 $\ell_i=(d^\top Q_i d)^{-1/2}$。每个主轴长度限制在 $[0.32h,2h]$，共享格距 $\Delta=0.5\ell_{\min}=0.16h$。训练时对两套独立标准正态系数做正交变换，写成 $(\xi+\eta)/\sqrt2$ 和 $(\xi-\eta)/\sqrt2$。只对 $\xi$ 沿常数向量的投影解析积分，保留完整的 $\eta$。首碰概率和法线重建复用同一对噪声。两组矩阵从同一个各向同性初值出发，使用独立噪声估计梯度。正则项对两组矩阵取平均。

Falcor 分别计算两套端点值与导数，先相加再建立一段三次 Hermite 多项式。反弹时对总场值和总斜率做条件采样。命中处保留两套参数的空间导数，沿用轴向斜率约束的横向梯度补采样，材质沿用原有体素反照率。横向协方差使用局部近似 $Q_{\rm eff}=(Q_1+Q_2)/2$。冻结局部参数时，连续高斯核的梯度协方差为 $\sigma^2 Q_{\rm eff}$。同一位置的梯度仍为高斯变量，有限距离的相关性和首碰条件下的统计可以改变。这里的实现限于一维采样与局部梯度补全。

`pair_joint` 与 `wide_joint` 同样拟合透射率和首碰受光，`pair_cond` 与 `wide_cond` 同样仅拟合命中后的条件受光。各训练三轮。`joint_avg` 和 `pair_avg` 分别固定对应双核的均值、振幅，以 $Q_{\rm eff}$ 合并为单核，不再训练。此对照可区分重新训练的影响与保留两套相关长度的影响。`equal` 复制 `wide_joint` 的精度矩阵，验证相同核叠加的分布。

在仓库根目录使用前述 PyTorch 和 Release Falcor 环境，先编译更新后的 LatticeGPIS。复用 `visibility-fit-196`、`joint-normal-196`、`normal-limit-196`、`normal-material` 和 `visibility-lod/check` 的输入和参考渲染。

```powershell
$d = "build/isBayCedar/joint-normal-196"
$prior = "build/isBayCedar/normal-limit-196"
$w = "build/isBayCedar/kernel-pair-196"
$src = "build/isBayCedar/cedar-196.vdb"
python -B Scene/isBayCedar/CheckKernelPair.py
python -B Scene/isBayCedar/BakeVisibilityFit.py --work $w --stage tools
$fit = @("Scene/isBayCedar/FitJointNormal.py","--work",$w,"--data",$d,"--kernel-pair","--max-ell","2")
$batch = @("--batch","16384","--normal-batch","2048","--accumulate","48")
python -B @fit @batch --name pair_joint
python -B @fit @batch --name pair_cond --visibility-weight 0 --conditional --pairs 4 --lr 0.08 --regularization 0.1
python -B Scene/isBayCedar/PrepareKernelControls.py --work $w --reference $prior
foreach ($label in @("pair_joint","pair_cond","equal","joint_avg","pair_avg")) {
    $mode = if ($label -in @("joint_avg","pair_avg")) { "apply-directional" } else { "apply-pair" }
    & "$w/CedarField.exe" $mode $src "$w/$label/fitted" "$w/$label.vdb" 0.5 2
    python -B Scene/isBayCedar/ValidateJointNormal.py --work $w --model "$w/$label.vdb" --name $label --spp 2048
}
python -B Scene/isBayCedar/TestJointNormal.py --work $w --data $d --reference $prior --kernel-pair --max-ell 2 wide_joint pair_joint joint_avg wide_cond pair_cond pair_avg
python -B Scene/isBayCedar/ReportKernelPair.py --work $w
```

[交互报告](../../build/isBayCedar/kernel-pair-196/report.html) 包含三角网格参考、近景图像误差、方向参数差异及独立短射线配对检验。训练和射线测试使用插值滤波器组与离散首碰区间，相机结果来自实际 Falcor 求交器。

双核 VDB 的 `mean_L1` 带有 `gpis.kernelPairVersion=1`，新增 `precision_diag2_L1` 和 `precision_off2_L1`。使用 `sdfLOD="filtered"` 时默认启用两组核。取消勾选 **Two directional kernels** 或设置 `multiscaleACF=False` 会用完整方差的第一核。若要比较平均精度矩阵，请加载相应的 `*_avg.vdb`。额外的方向矩阵按每节点两个 float4 上传，196³ 时约增加 230 MiB，切换勾选状态仍保留这个缓冲区。

## 逐路径选择 GP 分量

[RunMixture.py](RunMixture.py) 在同一个 196³ 树冠上做三组混合高斯过程实验。每个分量保留独立方向精度矩阵，主轴相关长度限制在 $[0.32h,2h]$，格距固定为 $0.16h$。一次相机采样按全局概率 $\pi$ 选择第一分量，否则选择第二分量。整条路径共用这一个选择，包括阴影和反弹。每次飞行仍按原来的一维格点噪声、分段三次 Hermite 求交和局部条件梯度采样实现。每个分量内的场值和法线来自同一次几何采样，材质保持原有均值反照率。跨路径没有共享一份三维随机场。

| 名称 | 两分量的参数 | 第一分量概率 |
| --- | --- | --- |
| shared | 共享均值和振幅 | 0.5 |
| means | 独立均值，共享振幅 | 0.5 |
| full | 独立均值和振幅 | 训练全局 logit，初值为 0 |
| shared_sum | 用 shared 的原始参数进行双核叠加，各占一半方差 | 无离散选择 |

设分量 $k$ 的整段透射率为 $T_k$，首次进入概率为 $p_k$，条件受光为 $C_k$，即命中后法线与指定光照方向的正余弦均值。记 $\pi_1=\pi$，$\pi_2=1-\pi$。对一条短射线的两个半段和整段使用同一个分量，训练对两个条件模型的概率和受光矩求期望。

$$
T=\sum_k\pi_k T_k,\qquad p=\sum_k\pi_k p_k,\qquad
B=\sum_k\pi_k p_k C_k,\qquad C=B/p\quad(p>0).
$$

[MixtureCanopy.py](MixtureCanopy.py) 在合并后计算损失，保留原有解析投影和独立样本对评分。不同分量共用相同的随机数以减少差值方差。对外部起点射线，分母由首次进入区间的概率质量累加得到。这样能够区分射线起点已经在内部的情况。三组都优化加权透射率误差与 12 个方向的 $B$ 误差，受光权重为 8。每组独立训练三轮，单批 8192 条透射率射线和 1024 条法线射线，累积 96 批才更新参数，单次更新的射线预算与旧联合拟合相同。

[InitMixture.py](InitMixture.py) 从训练首碰点按三线性权重向周围节点分配法线。对两个无向轴以 $1-(n^\top a)^2$ 为距离聚类，三轮更新后用相邻投影矩阵的一致性对齐标签。初始化 $\ell_{\min}^2 Q_k=0.76 I+0.22 a_k a_k^\top$，其余初值来自原透射率拟合。旧单核和双核叠加使用不同的初始化与随机样本。用 shared 和 shared_sum 直接比较同一份参数的两种采样方式。

在仓库根目录使用前述 CUDA PyTorch、NumPy、SciPy 和 Release Falcor 环境。先编译更新后的 LatticeGPIS 插件。输入沿用本页已有的 cedar-196.vdb、visibility-fit-196、joint-normal-196、normal-limit-196、kernel-pair-196、normal-material 和 visibility-lod/check。以下命令按顺序运行，直接执行不带参数的 RunMixture.py 也会完成全部阶段。

```powershell
python -B Scene/isBayCedar/RunMixture.py --stage prepare
python -B Scene/isBayCedar/RunMixture.py --stage fit
python -B Scene/isBayCedar/RunMixture.py --stage references
python -B Scene/isBayCedar/RunMixture.py --stage render
python -B Scene/isBayCedar/RunMixture.py --stage test
python -B Scene/isBayCedar/RunMixture.py --stage report
```

fit 和 render 阶段均可追加 `--model shared`、`--model means` 或 `--model full`。在 [交互报告](../../build/isBayCedar/mixture-196/report.html) 中切换完整光照、透射率、首碰受光、法线和误差图。相机为近景 40 × 25，2048 spp。参考网格和 GPIS 的首碰法线先分箱再做像素滤波。[CheckMixturePaths.py](CheckMixturePaths.py) 额外用同一随机流分别强制两个分量，逐样本核对混合路径的颜色、法线、深度是否共同来自其中一个分量。

在其他图中使用时，选择 `sdfLOD="filtered"` 和 `sdfDirectionalKernel=True`，加载 `build/isBayCedar/mixture-196/full.vdb` 等实验资产。CedarField 的 `apply-mixture` 将版本号 `gpis.mixtureVersion=1` 和第一分量概率 `gpis.mixtureWeight` 写在 mean_L1 上。第二套方向矩阵使用 precision_diag2_L1 和 precision_off2_L1。mean2_L1、sigma2_L1 各自缺省时与第一分量共享对应参数。第一分量的概率来自拟合结果 fitted/mixture.json。原来的单核与双核叠加 VDB 保持各自的渲染方式。

## 强制分离两个几何分量

[RunSeparation.py](RunSeparation.py) 从上一节的 shared 模型出发，固定等权选择、材质、格距和体素分辨率。目标是检查两个 GP 在空间插值后仍明显不同时，是否更好地重现树叶首碰法线。图像和独立射线都只用于验证。

- [SeparationTargets.py](SeparationTargets.py) 复用训练首碰与已对齐的两组无向轴。在每个角点按绝对点积最大的轴分组，按三线性权重计算每组的法线二阶矩 $M_k=E[nn^\top|k]$。开放双面叶片取两种符号等概率、单位梯度，故将 $M_k$ 作为局部梯度协方差代理。反转法线符号不会改变这个矩。用于均值拟合的轴符号由邻点一致性选取，无法从双面叶片唯一恢复。
- [ForceSeparation.py](ForceSeparation.py) 只在两个簇的累计权重均大于 $10^{-6}$ 的节点施加强制约束。moment 将 $M_k/(\sigma/h)^2$ 的特征值截到 $[2^{-2},0.32^{-2}]$，得到以体素为单位的精度。axes 将夹角小于 60° 的两轴绕锐角平分线对称张开，再沿各自主轴使用 $0.32h$、其余两轴使用 $2h$ 的相关长度。axes_sum 用同一份参数将两个核各以一半方差相加。限制作用于网格节点，在实际命中位置重新测量。
- split 继承 axes 的核。设 $m$ 是共享均值，$h$ 是体素宽度，$\mu_{1,2}=m\pm h\delta$。令 $G_j$ 为训练命中位置的三线性插值梯度算子，坐标以体素宽度计。$a_{jk}$ 是由支持角点插值得到的定向单位轴，$w_j$ 是支持角点的权重和。保持两场中心固定使两组梯度的最小二乘目标化为

$$
\min_{|\delta_i|\leq\sigma_i/h}\sum_j w_j
\left\|G_j\delta-\tfrac12(a_{j1}-a_{j2})\right\|^2
+\sum_i\lambda_i\delta_i^2.
$$

这里 $\lambda_i=0.1(\sum_j w_jG_j^\top G_j)_{ii}+0.01$。用带盒约束的迭代求解得到可积的梯度差。双面符号、积分约束及振幅上界都会影响结果。

[CalibrateSeparation.py](CalibrateSeparation.py) 对 split 和原始 shared 分别执行相同的三轮透射率校正，得到 calibrated 与 refit。只训练一张叠加到两个均值的共同偏移场，保留逐节点的振幅、方向矩阵和均值差。两组使用相同射线、随机数与更新预算。比较 refit 与 calibrated 可以隔离透射率再拟合的影响。

完成上一节的 RunMixture.py 后，从仓库根目录执行

```powershell
python -B Scene/isBayCedar/RunSeparation.py
```

可通过 `--stage` 分别运行 `prepare`、`calibrate`、`diagnostics`、`render`、`test`、`report`。结果位于 [分离实验报告](../../build/isBayCedar/separation-196/report.html) 和 [指标文件](../../build/isBayCedar/separation-196/metrics.json)。训练命中处的主轴夹角反映模型参数的分离度。相机首碰法线分布使用与网格参考之间的总变差距离 TV。该实验只评估这组轴、均值约束和全局混合概率，不给出任意混合 GP 的表示上界。

## 固定首碰的横向梯度实验

[RunTransverse.py](RunTransverse.py) 固定 `mixture-196/shared.vdb` 的均值、振幅、两个方向核、路径级混合概率、格距 $\Delta=0.5\ell_{\min}$ 和平均材质。沿单位方向 $d$ 的三次多项式在首碰处给出世界单位的斜率 $s$。对每次命中，先构造满足 $d^T g=s$ 的原始梯度 $g$，再归一化并朝向射线起点。该约束保留所有沿线样本，无法单独确定横向的两个自由度。

### 条件分布

设 $b$ 是由均值和局部核参数的空间导数经链式法则得到的梯度项，$M$ 是条件化前的梯度协方差。令 $r=Md/(d^TMd)$，$z\sim\mathcal N(0,M)$。条件高斯可以写成

$$
g=b+r(s-d^Tb)+(I-rd^T)z.
$$

原路径取 $M=\sigma^2 Q$。实验将 $b$ 与 $M$ 分开替换。把 $b$ 设为零仍会保留条件均值 $rs$。树叶的协方差代理由训练首碰的无向法线拟合。每个角点最多有两条单位主轴 $a_i$，将该角点的三线性权重乘以其内部的簇频率得到 $w_i$。在实际 GPIS 命中位置合并至多 16 条轴，构造

$$
M_A=0.95\frac{\sum_i w_i a_i a_i^T}{\sum_i w_i}+0.05\frac{I}{3}.
$$

这里假设梯度均方长度为 1，并加入 5% 各向同性分量稳定条件化。$M_A$ 表示主轴的二阶矩近似。簇内角度分布、叶片投影和前后遮挡都会影响它与真实梯度协方差的差异。独立射线的 `unit` 组另将原协方差归一到单位迹，便于单独判断方向的作用。

| `sdfTransverseMode` | 名称 | 条件化前的梯度项与补采样 |
| --- | --- | --- |
| 0 | baseline | 默认路径，$b,\sigma^2Q$ |
| 1 | mean | 原条件均值，去掉随机项 |
| 5 | recenter | $0,\sigma^2Q$ |
| 6 | keep | $b,M_A$ |
| 2 | moment | $0,M_A$ |
| 3 | projected | 按 $w_i\lvert d^T a_i\rvert$ 抽取一条主轴 |
| 4 | flat | 按 $w_i$ 抽取一条主轴 |

对抽得的轴 $a$，令 $q=d^T a$，使用 $g=sd+s\,\mathrm{sign}(q)(a-qd)/\max(\lvert q\rvert,0.05)$。限幅只影响横向项。未限幅且 $sq\ne0$ 时有 $g=sa/q$，归一化后的方向不再依赖 $|s|$。条件高斯则保留了斜率大小对法线分布的影响。两类替换都只约束沿线样本和命中处的梯度，无跨射线共享三维 GP 的保证。

### 复现与验证

先完成上文的共享混合场和网格参考渲染，使用装有 PyTorch CUDA、NumPy 和 SciPy 的 Python。从仓库根目录运行

```powershell
cmake --build build/windows-vs2022 --config Release --target LatticeGPISPass
python -B Scene/isBayCedar/RunTransverse.py
```

支持 `--stage prepare|test|render|report`，例如 `--stage render --model moment` 只重渲染一组。[BakeTransverse.py](BakeTransverse.py) 从上一节的训练目标生成 `build/isBayCedar/transverse-196/axes.bin`。若不存在训练目标，prepare 会调用 SeparationTargets.py。使用固定的 `sdfLOD="filtered"` 与 `sdfDirectionalKernel=True`。模式 2、3、4、6 额外通过 `sdfTransverseFile` 指定匹配此网格的 axes.bin，GPU 索引和稀疏轴数据合计约 37.17 MiB。插值支持不足或 $|s|<10^{-6}$ 时回退到原补采样。

- [TestTransverse.py](TestTransverse.py) 在训练集之外的多方向射线上复用同一批区间概率、三次根和斜率，验证 $|d^Tg-s|/(1+\|g\|)$。统计 32 个光照方向和单独的太阳方向。诊断组 best、oracle_cap、oracle 在网格命中的测试射线上分别选择最接近真值的可用主轴、限幅的网格法线、无限幅的网格法线。网格未命中时三组沿用基准。它们度量有额外信息时的能力，不参与拟合或渲染。
- [CaptureTransverse.py](CaptureTransverse.py) 用 Falcor 对每组运行 2048 spp、40 × 25 近景。各组共享随机种子，记录逐样本命中掩码、深度和反照率。完整光照下每次反弹都使用所选补采样，后续路径可发生变化。
- [交互报告](../../build/isBayCedar/transverse-196/report.html) 和 [原始指标](../../build/isBayCedar/transverse-196/metrics.json) 分别展示法线分布、条件受光、完整光照及配对差值。此实验只覆盖 isBayCedar 的一个 LOD 和一个相机，附加独立射线验证。

## 四组可见性与首碰着色对照

在同一份 196³ 网格上，用每个活跃节点周围的随机三角形短弦进行监督。A、B 和 C 使用同一套额外的着色法线。C、D 的全部 GP 参数、格距和随机种子相同。另保留 C₀、D₀ 以比较只用可见性拟合的单核 GP。

| 组 | 树冠自由飞行 | 几何监督 | 着色法线 |
|---|---|---|---|
| A | 三线性标量消光 | 透射率 | 叶片主轴 |
| B | Macrofacet 方向进入率，单位振幅 | 透射率 | 叶片主轴 |
| C | 共享均值与振幅的双分量 GP | 透射率与法线响应 | 叶片主轴 |
| D | 同 C | 同 C | 原始 GP 梯度 |
| C₀、D₀ | 各向同性单核 GP，相关长度 0.32h | 透射率 | 分别用叶片主轴和 GP 梯度 |

[FitLocalVisibility.py](FitLocalVisibility.py) 对 A、B 各训练五轮。两者只共享采样位置、训练标签与批次。射线沿单位方向 $d$ 传播，以下用 $h$ 为距离单位。A 使用非负节点消光值。B 三线性插值 $u=\mu/\sigma$ 和 $Q$，以 $g=-d^T\nabla u$、$s=\sqrt{d^T Qd}$ 计算

$$
\chi_B=\frac{\phi(u)}{\Phi(u)}
\left[g\Phi(g/s)+s\phi(g/s)\right],\qquad
T(a,b)=\exp\left[-\int_a^b\chi(t)\,dt\right].
$$

这里 $\phi,\Phi$ 分别为标准正态密度和累积分布。B 将仓库 Macrofacet 的局部进入率扩展到各向异性，沿用其正态函数。A、B 每次飞行抽一次指数光学厚度，逐格中点积分并反演事件距离，步长不超过 $0.25h$。两者沿用相同的树冠漫反射着色。只要单元含已解析木质角点，渲染就保留原 GP 求交和法线。相机、阴影和反弹共用此规则。

[RenderFourWay.py](RenderFourWay.py) 将 A、B 打包为 CEDARLC1 侧载文件，供 LatticeGPISPass 的 `sdfLocalRateFile` 加载。默认空路径使用原求交器。新选项 `sdfTransverseMode=7` 用 $w_i |d^T a_i|$ 抽取朝向射线起点的主轴，缺观测时用 $-d$。此模式只改变着色法线，保留 GP 的原始梯度用于后续飞行的起点条件。原有模式 3 还会改写梯度并限制掠射角斜率。两种实验的光照结果不能直接混用。

### 复现

先生成上文 196³ 的训练弦与独立测试弦、仅可见性 VDB、共享双分量 VDB、横向主轴、全景和近景网格 PT 参考与近景首碰特征。随后从仓库根目录运行

```powershell
cmake --build build/windows-vs2022 --config Release --target LatticeGPISPass
python -B Scene/isBayCedar/FitLocalVisibility.py
python -B Scene/isBayCedar/CompareFourVisibility.py
python -B Scene/isBayCedar/RenderFourWay.py
python -B Scene/isBayCedar/RenderFourWay.py --control
python -B Scene/isBayCedar/ReportFourWay.py
```

渲染脚本自动配置 Release Python 环境，可指定 `--model B --view detail` 或 `--smoke`。烟雾测试输出与正式数据分开。[交互报告](../../build/isBayCedar/four-way-196/report.html) 可切换全景、近景、覆盖率与误差并拖动分界线。原始结果分为 [相机和性能](../../build/isBayCedar/four-way-196/metrics.json) 与 [独立多方向射线](../../build/isBayCedar/four-way-196/visibility.json)。

### 比较口径

- [CompareFourVisibility.py](CompareFourVisibility.py) 固定独立测试集，按原单核起点 $\mu>5\sigma$ 选出 180,885 条外部起点射线。另存全部 437,434 条有效射线。GP 的 101 点代理在起点也检验场值，局部模型按起点透射率 1 积分，主比较使用外部子集。用 32 对反向样本去除 GP 预测方差对 Brier 的偏置。A、B 使用 $0.08h$ 步长，另核验 $0.25h$ 和 $0.04h$。
- 跨段测试以两个 $4h$ 半段重新构造整段透射率。校正中点并保持分量后，预测为 $\sum_k\pi_k T_{1k}T_{2k}/P(F_{mid}>0)$，分母对于共享均值与振幅的两个分量相同。这个对照只移除了给定分量和中点在外部之后的跨段依赖，不能单独证明其他场景的长距离相关性是否重要。
- Falcor 的 GP 路径使用分段三次 Hermite 求交。各组共用相机和线性材质。报告核对 C/D、C₀/D₀ 每个样本的掩码、深度和反照率哈希。GPU 时间为 96 帧 1 spp 的 pass 中位数。按活跃节点计算的参数字节不含索引和公共材质，A、B 在实验程序中还加载 GP 资产以处理木质和材质回退。

### 196³ 实测

线性 RGB 对比同相机三角网格 PT，使用相同帐篷滤波。全景为 240 × 150、256 spp，近景为 40 × 25、2048 spp。以下为 RTX 4060 Laptop 的一次测量。

| 组 | 外部弦 8h Brier | 全景 RGB MAE | 近景 RGB MAE | 近景覆盖率 MAE | 全景光照 ms |
|---|---:|---:|---:|---:|---:|
| A | 0.115187 | 0.019386 | 0.012160 | 0.010637 | 9.17 |
| B | 0.107111 | 0.018984 | 0.009991 | 0.008187 | 7.70 |
| C | 0.109491 | 0.019536 | 0.011868 | 0.008737 | 41.89 |
| D | 0.109491 | 0.022093 | 0.019460 | 0.008737 | 44.43 |
| C₀ | 0.106562 | 0.019278 | 0.012965 | 0.007161 | 24.98 |
| D₀ | 0.106562 | 0.021547 | 0.018426 | 0.007161 | 25.36 |

在这两个视角，B 的 RGB MAE 最低，单核 GP 的近景覆盖率误差最小。D 换到 C 后，全景与近景 RGB MAE 分别降低 11.6% 和 39.0%。校正中点并固定分量后，独立拼接相对连续 GP 的整段 Brier 差为 +0.0000066，节点聚类的配对标准误为 0.0000229。此处未测出稳定的跨段相关性收益。各组参数量不同，单核与双分量的训练目标也不同，结论只适用于本实验配置。
