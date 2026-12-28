# Falcor 的 ReCache GPIS

这是按 [Aguerre, ReCache-GPIS 第 3 节](https://arxiv.org/pdf/2612.25430#page=3) 实现的独立 D3D12 渲染通道。它和原有 Lattice、Macrofacet 共用插件与标量 `.gpis` 资产。该版本论文第 8 页说明审稿期间尚未发布配套仓库。本项目使用 Falcor 的光照代码与本地 Tungsten 场景，无法逐位复现论文的 CUDA 输出。

## 运行

在 Falcor 根目录使用 Release 构建。已有 Dragon、Statue 资产可以直接复用。首次导入云时需要相邻仓库的 `bounded-gpis/data/example-scenes/gpis-cloud`，也可以给导入器指定 `--source`。生成的云均值、参数网格、相机和环境图位于 `build/ReCacheCloud`。

```powershell
./tools/.packman/cmake/bin/cmake.exe --build build/windows-vs2022 --config Release --target LatticeGPISPass
$release = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$release;$env:PATH"
$env:PYTHONPATH = "$release/python"
python -B Scene/ReCacheCloud/Import.py
python -B Scene/DragonGPIS/RenderReCache.py --width 1024 --samples 256
python -B Scene/ReCacheCloud/RenderReCache.py --width 1024 --samples 256
python -B Scene/Statue/RenderGPIS.py --renderer recache --width 1024 --samples 256
```

两个 `RenderReCache.py` 也可以直接在 Mogwai 中打开。原有四个 Tungsten 场景继续默认使用 Lattice。可以在启动 Mogwai 前设置 `$env:FALCOR_GPIS_RENDERER = "recache"`，然后打开原来的 `RenderGPIS.py`。

| 选项 | 含义 |
|---|---|
| `--kappa 2` | 每个相关长度的目标体素数。缓存密度影响插值偏差和性能。CoffeeMug 入口默认 1 以控制显存。 |
| `--octree-sigma 3` | 复用场景入口的参数名，设置静态稀疏块半带宽。此处使用两级网格。 |
| `--max-scatters 2` | 最多两次散射，包含地面，最后仍追踪逃逸射线。 |
| `--tile-bound` | 按论文使用每块均值梯度上界。默认使用更局部的每体素上界。 |
| `--freeze-realization` | 固定一个三维随机场，继续采样路径。仅适合检查单次几何。 |
| `--directional` | Dragon 改用项目原有 GGX 和方向光，默认是铜色理想反射和方形面光源。 |
| `--nee` / `--no-nee` | 默认显式采样连续光源。关闭时由 BSDF 延续路径估计连续光源的直接贡献。方向光始终显式处理。 |
| `--mis` / `--no-mis` | 默认在 NEE 开启时合并光源和 BSDF 采样。单独关闭 MIS 后，由光源采样负责其支持域内的直接贡献。 |
| `--cosine-env` | 使用余弦半球采样环境光。默认使用 Falcor 的等面积 HDR 亮度层级。 |
| `--primary` | 只显示首碰反照率和覆盖率。 |

## FCC 模式

在 `--renderer recache` 下，`--fcc-mode direct` 逐点计算卷积系数，`--fcc-mode cached` 默认缓存各层的完整系数网格。两者都支持 `--fcc-filter gaussian` 和 `--fcc-filter compact`。相关长度变化时自动启用二进制尺度。FCC 使用独立的建场与三次求交路径，`--kappa` 和 `--tile-bound` 仅适用于原始 ReCache。见 [FCC 模型、运行方法和验证](../../tools/GlobalLattice/README.md#非平稳-fcc-的二进制尺度)。

### FCC 稀疏缓存

```powershell
$fcc = @("--fcc-mode", "cached", "--fcc-sparse", "--fcc-tile-size", "8", "--directional", "--width", "1024", "--samples", "8")
python -B Scene/DragonGPIS/RenderReCache.py @fcc
python -B Scene/DragonGPIS/RenderReCache.py @fcc --no-fcc-piece-bounds
python -B Scene/DragonGPIS/RenderReCache.py @fcc --no-fcc-piece-cache --no-fcc-hierarchy
python -B Scene/DragonGPIS/RenderReCache.py @fcc --no-fcc-realization-cull --no-fcc-adaptive --no-fcc-piece-cache --no-fcc-piece-bounds --no-fcc-hierarchy
python -B Scene/DragonGPIS/RenderReCache.py @fcc --fcc-wavefront --max-scatters 2
python -B Scene/ChessSet/RenderGPIS.py --renderer recache --fcc-mode cached --fcc-sparse --fcc-tile-size 16 --octree-sigma 3 --width 192 --samples 8
```

`--fcc-sparse` 只适用于 FCC Cached。每个物体用最短相关长度确定最细格距，各块根据局部相关长度范围选择所需的尺度，仅为活跃块及其重建所需的邻域分配系数页。相邻块共用同一层的全局格点系数。

* `--fcc-tile-size` 设置块边长，以最细 FCC 笛卡尔格距为单位，默认 16，范围为 1 到 256。较小的块可以更精细地筛选尺度和空区，也会增加块索引与遍历开销。
* `--octree-sigma` 设置静态筛选的半带宽，默认 3σ。窄带外仍可能出现低概率交点。可增大带宽并与稠密缓存对照，详见 [Iris 验证](../CorrelatedLayers/README.md#非平稳-fcc-稀疏缓存对照)。
* `--fcc-realization-cull` 在静态筛选之后，按本次采样的随机场进一步剔除块。默认开启，可用 `--no-fcc-realization-cull` 关闭。
* `--fcc-adaptive` 启用自适应遍历。默认开启，可用 `--no-fcc-adaptive` 关闭。
* `--fcc-piece-cache` 在生成随机场后预计算 FCC 四面体的三次多项式，让相机、反弹和阴影射线复用。默认开启，可用 `--no-fcc-piece-cache` 改回沿射线组装多项式。评估速度时应把建缓存的时间计入每个样本的成本。
* `--fcc-piece-bounds` 在多项式缓存和逐场裁剪同时启用时生效。GPU 对每个四面体的 20 个三次 Bernstein 控制值取最小值和最大值，再合并同一 FCC 立方体内 5 个四面体的范围。细格裁剪将相交立方体的噪声范围与细格均值范围相加，排除不含零的区间。默认开启，可用 `--no-fcc-piece-bounds` 保留多项式缓存并改用原始卷积系数范围。
* `--fcc-hierarchy` 在开启逐场裁剪且当前物体每个块沿每轴至少划分 4 个细格时启用两级 DDA。每组 4³ 个细格若全部被裁为同一符号，射线可一次跳过整组。默认开启，可用 `--no-fcc-hierarchy` 切回单级遍历。

上面五条 Dragon 命令固定方向光和 GGX，前四条依次使用默认优化、仅关闭 Bernstein 范围裁剪、仅保留逐场裁剪和自适应、关闭这五项加速。静态 3σ 筛选始终保留。最后一条额外开启 GPU 射线重排。对照实验见 [FCC 追踪缓存与两级遍历](../CorrelatedLayers/README.md#fcc-追踪缓存与两级遍历)。

`--fcc-wavefront` 仅对稀疏 FCC Cached 的完整光照生效，默认关闭。每次散射后，GPU 按物体包围盒的射线入口位置和方向八分区分别组织阴影射线和后续路径。队列存储像素编号，路径随机数仍由原像素和帧号确定。每一帧的所有射线共享同一份随机场。先累加直接光，再处理后续路径。启用多项式缓存时，普通路径与队列路径在最后一次散射后都只检查到环境或面光源的遮挡。逐射线组装多项式的普通路径保留原有的首碰求交，以避免在系数重建过程中动态切换求交模式。首碰法线、深度和反照率预览保持原有调度。

队列和路径状态额外占用每像素 120 字节和约 64 KiB 的固定空间，1024 × 512 时约为 60.06 MiB。小图中每次反弹的分桶和额外调度可能抵消遍历收益。可用 `--no-fcc-wavefront` 作同场景对照。

多项式缓存预算上限为 256 MiB，含目录、索引和可选的范围数据，并受稀疏缓存总预算 4 GiB 限制。目录最多容纳 2²⁴ 项。超限时自动退回稀疏卷积系数路径，逐射线组装多项式，停用 Bernstein 范围裁剪。可查看启动日志中的 `FCC polynomial cache` 确认实际分配或回退情况。

默认结果位于 `build/TungstenGPIS`。稀疏模式的文件名包含 `sparse`、块边长、半带宽、图像尺寸和采样数。关闭加速项时，文件名按设置附加 `-no-realization-cull`、`-no-adaptive`、`-no-piece-cache`、`-no-piece-bounds` 或 `-no-hierarchy`。PNG 与线性 RGBA 的 NPY 旁会保存同名 JSON，其中 `pass_settings` 记录通道请求的 `fccRealizationCull`、`fccAdaptive`、`fccPieceCache`、`fccPieceBounds` 和 `fccHierarchy`。使用 `--output` 可指定 PNG 路径。

## 可复现实验

```powershell
python -B Scene/TungstenGPIS/ValidateReCacheCorners.py
$options = @("--warmup","16","--frames","48","--spp","128","--reference","--compare-bounds","--check-spp","6","--png","--out","build/ReCache/final")
python -B Scene/TungstenGPIS/ValidateReCache.py DragonGPIS --dragon-quad @options
python -B Scene/TungstenGPIS/ValidateReCache.py ReCacheCloud @options
python -B Scene/TungstenGPIS/ValidateReCache.py Statue @options
python -B Scene/TungstenGPIS/ValidateReCache.py DragonGPIS @options
```

在 RTX 4060 Laptop、D3D12、1024×512、2 次散射、κ = 2、3σ 下测试。时间为预热 16 帧后 48 帧的 GPU 中位数，单位为 ms/spp。每帧生成一个新随机场。完整时间含角点、标记和追踪，不含一次性上传、布局、编译、显示与读回。各列分别取中位数。128 spp 预览在计时后另行累积。

| 场景 | 生成角点 | 标记 | 追踪 | 完整 | 块级上界完整 | 关闭动态裁剪完整 | [论文表 3](https://arxiv.org/pdf/2612.25430#page=6) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dragon 面光源 | 1.17 | 0.018 | 4.24 | 5.44 | 7.09 | 31.51 | 6.2 |
| Cloud | 1.24 | 0.016 | 2.12 | 3.38 | 3.14 | 5.47 | 3.9 |
| Statue | 1.55 | 0.032 | 4.67 | 6.25 | 6.16 | 15.13 | 8.6 |
| Dragon 方向光 | 1.18 | 0.018 | 4.80 | 6.02 | 7.77 | 27.49 | — |

论文用 RTX 4080 SUPER 和 CUDA。Dragon 使用现有 Falcor 场的包围盒、平面地面、Schlick 铜色反射与向下的单位方形光源。Statue 延续项目中用方向光加环境贴图近似室内灯光的方案。云使用 Chen 场景 `cloud2.vdb` 重采样到 501×301×301，反照率 0.7，原 JSON 指定的 HDR 不在目录，使用同名 4K EXR。光照、场导出和硬件均有差异，表中数字只能比较量级。

场景入口默认按环境亮度采样，用 `--cosine-env` 切到余弦半球采样。两组 2048 spp 云图中，以线性亮度超过 3×3 邻域中值 1.0 为亮点判据，排除一圈边界，余弦半球采样有 1413 个亮点，环境重要性采样为 0 个。全图平均亮度分别为 0.63266 和 0.63112。未裁剪 HDR 值或使用降噪。

### Lattice、FCC 与 ReCache 的直接光照

下列命令在相同的 Dragon 相机、方向光和环境光下比较三种估计器。最后一条验证命令单独关闭方向光。

```powershell
$lighting = @("--width", "1024", "--samples", "64")
python -B Scene/DragonGPIS/RenderGPIS.py @lighting --renderer lattice --nee --mis
python -B Scene/DragonGPIS/RenderGPIS.py @lighting --renderer lattice --no-nee
python -B Scene/DragonGPIS/RenderReCache.py @lighting --fcc-mode cached --fcc-sparse --fcc-tile-size 8 --directional --nee --mis
python -B Scene/CorrelatedLayers/ValidateLatticeLighting.py --width 128 --spp 128 --renderers lattice fcc recache --modes bsdf nee mis cosine --env-only
```

场景入口将 `useNEE`、`useMIS`、`importanceSampleEnv` 默认设为真。直接创建 `ReCacheGPISPass` 时保留原有的 `importanceSampleEnv=False` 默认值。此前用 `useMIS=False` 关闭环境光提议的脚本应显式设置 `useNEE=False`。

一维 Lattice 每个非镜面顶点可分别采样方向光和连续光源。阴影沿新的一维路径从命中点出发，使用同一份未归一化梯度和原有条件化规则。全局 FCC 与 ReCache 每次从可用光源中选择一个，联合概率包含光源选择概率，阴影沿用当前三维随机场。方形光源的面积密度转换为立体角密度，遮挡查询只进行到光源。两个提议使用相同的光照求值、材质和法线。

令光源与 BSDF 的立体角密度为 $p_L,p_B$。MIS 使用 $w_L=p_L^2/(p_L^2+p_B^2)$ 以及 $w_B=1-w_L$。BSDF 的权重仅用于下一段直接看到的光源，后续表面散射仍使用完整吞吐量。相机和理想镜面直接看到光源时权重为 1。方向光没有连续 BSDF 竞争项。关闭 MIS 后遇到光源提议不覆盖的方向，保留 BSDF 逃逸贡献。

验证脚本在 `build/LatticeLighting` 输出线性 RGB、逐像素亮度方差、预览和统计报告。方差比只比较同一渲染器内的不同估计器。每次先对一整帧求亮度均值，再按帧计算配对标准误，以保留共享随机场造成的像素相关性。

### 一维 Lattice 的镜面横向梯度采样

`--mirror` 启用理想镜面、固定功率方形面光源和黑色环境，关闭地面和方向光。默认灯面边长为 1。未指定该选项时沿用各渲染器原来的场景设置。

```powershell
$mirror = @("--mirror", "--width", "512", "--samples", "64", "--mirror-size", "1")
python -B Scene/DragonGPIS/RenderGPIS.py @mirror --no-nee
python -B Scene/DragonGPIS/RenderGPIS.py @mirror --nee --no-mis
python -B Scene/DragonGPIS/RenderGPIS.py @mirror --nee --mis
python -B Scene/CorrelatedLayers/ValidateMirrorGradient.py --width 256 --spp 128 --seed 21074351 37103917 --size 1 --warmup 5 --frames 21 --check-sigma 4
```

直接创建 `LatticeGPISPass` 时，设置 `shaderballReference=True`、`useMirrorNEE=True`、`useNEE=True`、`useMIS=True`。用 `shaderballSize=1` 和 `shaderballEnvScale=0` 复现实验灯光。为兼容旧图，直接创建通道时保留边长 5、常量环境倍率 1、`useMirrorNEE=False` 的默认设置。该方法适用于具有各向同性横向梯度的普通表格场，支持单层和两种双层模式。织物和联合网格的材质还依赖各核梯度，保留原始反射采样。

固定已实现的一维路径后，令 $d$ 为单位入射方向，$a$ 为交点处 Hermite 多项式对世界距离的导数。横向梯度的二维高斯分布由当前命中的漂移 $m$ 和每轴标准差 $s$ 给出，双层时使用实际混合后的标准差。对指向采样灯点的单位方向 $l$，设 $K=1-d\cdot l$。由镜面反射反解的未归一化梯度和反射方向的立体角密度为

$$
g_* = \frac{a(d-l)}{K},\qquad
p_G(l)=\frac{a^2}{2\pi s^2 K^2}\exp\left(-\frac{\|d\times(g_*-m)\|^2}{2s^2}\right).
$$

灯面均匀采样使用 $p_L=t^2/(A|n_L\cdot l|)$。直接贡献乘以 $p_G/p_L$，开启 MIS 后再乘 $p_L^2/(p_G^2+p_L^2)$。从同一交点向灯面追踪一条阴影射线，起点条件为 $g_*\cdot l=-a$。自然反射保留原始梯度，只对下一段直达方灯的贡献使用互补权重。环境光与后续间接光保留完整权重。轴向斜率或横向方差为零时只保留自然反射。

验证脚本在 `build/FCC/MirrorGradient` 输出预览、逐帧均值、线性 RGB、逐像素方差和 GPU 时间。等时方差比用方差比乘以每帧 GPU 耗时比估算。配对均值检验用于发现亮度偏移，不能证明无偏性。

### FCC 与 ReCache 的全局镜面对照

全局模式下，`--mirror` 使用相同的倾斜灯面和固定反射率。FCC 使用三次多项式的解析梯度，ReCache 使用缓存角点插值得到的着色梯度。镜面直接沿反射方向追踪，每帧生成一个全局随机场，同帧所有像素与反弹共享该场。这个预设使用普通追踪路径，默认最多 20 次散射，从第 3 次开始俄罗斯轮盘赌。

```powershell
python -B Scene/DragonGPIS/RenderReCache.py --mirror --width 512 --samples 64
python -B Scene/DragonGPIS/RenderReCache.py --mirror --width 512 --samples 64 --fcc-mode cached --fcc-sparse --fcc-tile-size 8
```

下面的对照脚本从一维报告中读取灯面边长、相机分辨率、帧种子区间与采样数，并在相同条件下分别渲染两种全局场。

```powershell
python -B Scene/CorrelatedLayers/ValidateMirrorGradient.py --width 512 --spp 64 --seed 4031301 --warmup 3 --frames 9 --out build/FCC/MirrorGradient/preview
python -B Scene/CorrelatedLayers/ValidateGlobalMirror.py --reference build/FCC/MirrorGradient/preview --out build/FCC/MirrorGradient/global64
```

### Dragon 镜面等时测量

按下面的顺序在同一块 GPU 上串行运行，各方法独立计时 300 秒。默认配置为 512 × 256，方灯边长 1，黑色环境，无地面，首个计时种子为 4031301。

```powershell
foreach ($method in @("recache", "fcc", "mis", "bsdf")) {
    python -B Scene/CorrelatedLayers/ValidateMirrorTime.py $method --seconds 300
    if ($LASTEXITCODE -ne 0) { throw "Render failed for $method" }
}
python -B Scene/CorrelatedLayers/ReportMirrorTime.py
```

脚本使用墙钟时间。加载、编译和预热不计时。每种方法单独启动进程，执行 8 帧预热并等待 GPU 完成，再计入场生成、路径追踪、GPU 补偿求和、分批同步和中间读回。使用截止时已完成的最后一批结果，扣除预热帧的累计贡献。若已有同配置的 64 spp 报告，`first64_check` 会给出前 64 个计时样本的线性 RGB 差异。输出保存在 `build/FCC/MirrorGradient/time300`。

对每个像素，令 $y_j$ 为第 $j$ 批的平均线性亮度，$n_j$ 为该批样本数，$B$ 为批数，$N=\sum_j n_j$。最终图像的随机误差可由批均值估计。

$$
\bar y=\frac{1}{N}\sum_{j=1}^B n_j y_j,\qquad
\widehat{\mathrm{Var}}(\bar y)=\frac{\sum_{j=1}^B n_j(y_j-\bar y)^2}{(B-1)N}.
$$

RMS 噪声为上式逐像素取平均后开平方。全图平均亮度的标准误由每批的全图均值计算，以保留同一帧像素间的相关性。两项指标仅衡量各自模型的采样波动，无法衡量不同随机场模型的系统偏差。

## 实现与误差

- [静态布局](../../Source/RenderPasses/LatticeGPIS/ReCacheLayout.cpp) 读取一或两个物体的三线性均值、标准差及相关长度场。在 3σ 带上加入均值梯度余量，计算分块索引与每体素的保守均值范围。每块边长初值为全局最短相关长度的 16/κ 倍，块内每轴分辨率为 ceil(Tκ/ℓmin)，限制在 1 到 16。地址表上限为 400 万项。当前缓存池总量保护为 4 GiB，另需预留场纹理和临时空间。
- [角点计算](../../Source/RenderPasses/LatticeGPIS/ReCacheCorners.cs.slang) 按样本与物体生成独立种子。沿用 Chen 的二倍尺度混合与每格 10 个脉冲，按本地相关长度设置截断半径 3ℓ/√2，梯度和值共用权重。每 256 个线程通过共享内存复用脉冲。每个角点存一个 float4，包含噪声和三维梯度。
- [标记](../../Source/RenderPasses/LatticeGPIS/ReCacheFlags.cs.slang) 将角点噪声极值与均值范围相加，只保留可能包含零的体素和块。[追踪](../../Source/RenderPasses/LatticeGPIS/ReCacheTrace.cs.slang) 对所有射线执行两级 DDA，在候选段内按 max(|F|/L,hμ) 步进，寻找正到负的穿越。每轮并行评估两层二分的三个位置，四轮实现八次二分。法线使用均值中心差分和插值噪声梯度。
- 逐体素上界使用局部均值边差估计，两个原始 FP16 均值极值和一个 FP32 上界合计 8 字节。它保留同一个缓存场。最小步长和有限细分仍可能改变首碰。在各 3,145,728 条主射线中，两种上界的命中状态分别有 Dragon 54、Cloud 66、Statue 55 条不同，共同命中距离的平均绝对差分别为 2.74e-6、2.26e-5、6.24e-6 世界单位。
- `--reference` 关闭本次随机场的块和体素标记，保留同一静态窄带和求交器。以上四组各 6 帧原始 RGBA 均逐位一致。该对照检查动态裁剪，无法度量静态截断、跨分辨率块边界插值差异或最小步长造成的误差。独立种子回放和冻结对照也会自动执行。
- 合成角点测试在两块等分辨率网格上检查共享面，并在 8 个位置与双精度直接求和比较。9826 个角点均为有限值，最大共享面差异 1.04e-7，最大 CPU/GPU 差异 7.72e-7。

## March3D 直接求值

[论文 §3.1 图 3 和 §3.2](https://arxiv.org/html/2612.25430v1#S3.SS1) 描述了每条路径独立抽取三维场的对照。Falcor 的 `ReCacheGPISPass` 默认仍启用缓存。设置 `march3D=True` 时跳过布局、角点分配、标记和 DDA，使用 [March3D.slang](../../Source/RenderPasses/LatticeGPIS/March3D.slang) 在整个物体包围盒内步进。

| 入口 | 场种子 | 求值方式 |
|---|---|---|
| `--march3d` | 每个像素、每个样本独立 | 世界空间逐点三维卷积 |
| `--march3d --march-shared` | 每个样本全屏共享，与缓存模式相同 | 世界空间逐点三维卷积 |
| 默认 | 每个样本全屏共享 | 角点预计算和三线性插值 |

三个入口都保留路径内的 Global 语义。相机射线、反弹、阴影使用同一个场种子，求值不依赖查询顺序。`freezeRealization` 固定场种子的样本序号，仍更新相机和光照采样。共享直接求值可用于配对检查缓存，差异还包含裁剪、步进和起点处理。

```powershell
python -B Scene/TungstenGPIS/ValidateReCacheCorners.py
python -B Scene/TungstenGPIS/ValidateReCache.py DragonGPIS --march3d --primary --check-step --check-spp 16 --width 128 --frames 3 --warmup 1 --spp 16 --png
$options = @("--width","128","--dragon-quad","--warmup","2","--frames","4","--spp","16","--png","--save-linear","--out","build/March3D")
python -B Scene/TungstenGPIS/ValidateReCache.py DragonGPIS --march3d @options
python -B Scene/TungstenGPIS/ValidateReCache.py DragonGPIS --march3d --march-shared @options
python -B Scene/TungstenGPIS/ValidateReCache.py DragonGPIS @options
```

- `--step-in-ell` 对应 `marchStepInEll`，默认步长为每个物体的 0.125 倍最短相关长度。检查正到非正的变号，末段截到包围盒或光源，最多二分 12 次，保留外侧端点。实际起点已在实体内时吸收，盒外光线在负值处进入包围盒则继续寻找下一次进入。步长和细分次数由本地实现选定。有限步长会漏掉短距离内的双重穿越。`--check-step` 以相同射线、相同随机场将步长减半，报告命中掩码和首碰距离变化。
- 两种计算方式共用 [ReCacheConvolution.slang](../../Source/RenderPasses/LatticeGPIS/ReCacheConvolution.slang)。截断半径为局部 3ℓ/√2，值与法线梯度采用同一组双层权重。着色梯度在求值点固定局部核参数。保留原 Morton 和 PCG 流以便配对，包括 32 位初始状态使每格首个脉冲 z 偏移为零的已知限制。这个对照验证本地稀疏卷积的缓存近似，仍有有限脉冲、核截断和求交离散化误差。
- `--save-linear` 导出 float32 线性 RGB 均值。直接模式默认宽 64，成本随光线长度和步数增加。建议先以小图测量耗时，特别是最短相关长度很小的资产。

## 薄层均值场的可选对照

Iris 的层间距为 4h，原始相关长度为 32h。默认 March3D 一步可跨过整个间距。以下两个 `ReCacheGPISPass` 属性同时适用于缓存追踪和直接步进，可在 Python 创建 pass 时设置，或在 UI 中切换，默认均为关闭。

- `sampleMeanFaces=True` 将候选步进截到下一张均值体素边界，显式检查狭窄谷底。三线性场在体素内部可能出现同号双穿越，仍应做步长收敛检查。
- `cellMeanGradient=True` 在命中单元内对三线性均值求解析梯度，避免 ±h 中心差分跨过薄层两侧。噪声梯度沿用原算法，法线会影响次级路径和偏移方向。

[对比页](../../build/March3D/Iris/index.html) 和 [复现说明](../../build/March3D/Iris/README.md) 包括三种相关长度下的主射线透射率、首碰统计、共享场对照和完整光照。
