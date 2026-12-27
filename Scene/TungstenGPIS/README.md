# Tungsten GPIS 场景

三维共享随机场可以通过 [ReCacheGPISPass](ReCache.md) 渲染。用 Mogwai 打开 [Dragon 的 ReCache 入口](../DragonGPIS/RenderReCache.py)，或给原有渲染脚本添加 `--renderer recache`。原来的默认渲染器保持不变。

在 Mogwai 中打开对应目录的 `RenderGPIS.py`。它会加载同名的 `.gpis` 网格与 `.pyscene`，并创建 LatticeGPISPass、累积和色调映射。单独打开 `.pyscene` 时只能看到相机、环境和辅助网格。原来的 `Scene/Dragon` 仍可用于三角形网格渲染。

| 入口 | 隐式对象 | 均值网格节点数 | 世界步长 | 最短与最长相关长度 |
|---|---|---|---|---|
| [ChessSet](../ChessSet/RenderGPIS.py) | 黑棋 | 462 × 115 × 114 | 0.003 | 0.13997 – 0.18210 |
| 同上 | 白棋 | 462 × 115 × 113 | 0.003 | 0.002433 – 0.015981 |
| [CoffeeMug](../CoffeeMug/RenderGPIS.py) | 杯子、碟子和蒸汽 | 213 × 213 × 213 | 0.008962 | 0.0025 – 0.005 |
| [DragonGPIS](../DragonGPIS/RenderGPIS.py) | 龙 | 1709 × 737 × 1173 | 0.00125 | 0.0316 – 0.223 |
| [Statue](../Statue/RenderGPIS.py) | Rhino | 442 × 646 × 679 | 0.002950 | 0.032 – 0.09883 |
| 同上 | Bressant | 513 × 749 × 788 | 0.002542 | 0.07 – 0.31539 |

默认预览长边为 320 像素。改变画面分辨率不会改变体素间距。Dragon 的均值纹理约占 2.75 GiB 显存。大画幅下单帧计算量较高。

## 命令行渲染

在仓库根目录，使用 Falcor 对应的 Python 环境和 VS 2022 Release 构建。以下命令在 PowerShell 中运行。

```powershell
$release = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$release;$env:PATH"
$env:PYTHONPATH = "$release/python"
python -B Scene/ChessSet/RenderGPIS.py --width 384 --samples 96
python -B Scene/CoffeeMug/RenderGPIS.py --width 240 --samples 160
python -B Scene/DragonGPIS/RenderGPIS.py --width 320 --samples 80
python -B Scene/Statue/RenderGPIS.py --width 352 --samples 128
python -B Scene/TungstenGPIS/Validate.py
```

输出位于 `build/TungstenGPIS`。PNG 使用 Filmic，NumPy 文件保留线性 RGBA。添加 `--primary` 可以查看首碰颜色，Alpha 是覆盖率。验证脚本检查首碰覆盖率、黑白棋子的颜色、蒸汽和两座雕像的命中情况。

## 真实场景的固定上界对照

与单层 Lattice 比较时默认使用 `tracking="fixed"` 的纯 Delta Tracking。运行 [CompareFixedDelta.py](CompareFixedDelta.py) 可同时获得首碰和完整光照结果。比较入口只运行这两种方法。日常渲染入口的默认设置保持不变。

```powershell
python -B Scene/TungstenGPIS/PrepareDragonScale.py
python -B Scene/TungstenGPIS/CompareFixedDelta.py --cases DragonGPIS Dragon-s16 Dragon-s32 Dragon-s64 Statue ChessSet
python -B Scene/TungstenGPIS/TestMacrofacet.py --fixed-only
```

从仓库根目录使用前述 Release Python 环境。只测单个原始场景可直接运行 `python -B Scene/TungstenGPIS/CompareFixedDelta.py --cases DragonGPIS`。结果在 `build/TungstenGPIS/fixed-delta/`，包括可切换视图的 `report.html`、`results.csv`、计时样本、线性分批结果和 PNG。用 `FixedDeltaReport.py --cases ...` 可从已有记录重新生成报告。每个后端独立运行，便于在有限显存内测试原始网格。

三份 Dragon 变体只将标准差网格分别除以 16、32、64。生成脚本检查其余数据逐字节一致，已有文件先复核再复用。用 `--verify-only` 可单独核验。设体素宽度为 $h$，在均值异号的体素中心按 $\sigma/(h\|\nabla\mu\|)$ 估计法向一倍标准差对应的体素数。该量是局部线性化的扰动尺度。原始 Dragon 的均值梯度模长中位数接近 100，直接取 $\sigma/h$ 会高估位移。

两边使用相同场景相机、GGX 材质、环境光、方向光、地面、1³ 叶节点和 3σ 八叉树。Delta 在正侧跳空，Lattice 使用双侧符号裁剪。Lattice 使用 $\Delta=0.5\ell_{\min}$、3ℓ 核支撑半径、6σ 跨节点跳跃，关闭体素内多步预测。首碰阶段关闭地面和方向光，返回首碰反照率与距离。完整光照开启俄罗斯轮盘赌。运行时只对预热后的 GPIS 通道计时。CSV 里 `fixed_div_lattice` 大于 1 表示 Lattice 较快。跨批次 MSE 去除了对角项，有限样本的估计值可能略小于零。两种模型都没有作为独立真值。

## 解析统计体渲染

[MacrofacetGPISPass](../../Source/RenderPasses/LatticeGPIS/MacrofacetGPISPass.cpp) 是一个独立的 RenderPass，随 LatticeGPISPass 插件编译和注册。它读取同一份三线性 `.gpis` 以及场景相机和 HDR 环境。默认入口仍然使用 Lattice 求交。使用下面的命令切换到新 pass。

```powershell
./tools/.packman/cmake/bin/cmake.exe --build build/windows-vs2022 --config Release --target LatticeGPISPass
python -B Scene/DragonGPIS/RenderGPIS.py --renderer macrofacet --width 512 --samples 16
python -B Scene/DragonGPIS/RenderGPIS.py --renderer macrofacet --phase ggx --width 512 --samples 16
python -B Scene/DragonGPIS/RenderGPIS.py --renderer macrofacet --phase ggx --tracking delta --width 512 --samples 16
```

在 Mogwai 中直接打开 [Dragon 的 RenderMacrofacet.py](../DragonGPIS/RenderMacrofacet.py)。也可以在启动前设置 `$env:FALCOR_GPIS_RENDERER="macrofacet"`，再打开四个 Tungsten 入口之一的 `RenderGPIS.py`。可在面板切换相函数、反弹次数、方向光、地面和八叉树。恢复原入口时设置 `$env:FALCOR_GPIS_RENDERER="lattice"`。图内的 `GPIS.color` 是单样本线性 HDR，`GPIS.coverage` 是可选的单通道体积首碰指示量，地面和天空均为零。接入 AccumulatePass 后再做色调映射。

| 选项 | 含义 |
|---|---|
| `--phase conductor` | 默认。将颜色用作理想导体的法向反射率，主光用解析相函数与 Schlick 菲涅耳。忽略额外的材质粗糙度和漫反射。 |
| `--phase ggx` | 从解析可见法线分布抽一个法线，复用原有 GGX 金属度与粗糙度 BSDF 估计直接光和后续散射。适合对照原材质或渲染含漫反射的 Statue。 |
| `--tracking integral` | 默认。逐体素累加光学厚度，阴影用确定性透射率。 |
| `--tracking delta` | 自由程用 Delta Tracking，太阳阴影用 Ratio Tracking。在 Mogwai 的 Tracking 菜单中也可以切换。 |
| `--tracking fixed` | 纯 Delta Tracking。每个 4³ 体素砖块预计算一个与方向无关的消光上界。所有射线按候选位置的消光率接受，阴影返回二值可见性。支持标准差全程大于 1.001e−12 的三线性 .gpis 场。 |
| `--max-bounces` | 默认最多 20 次路径延续。第 3 次起使用俄罗斯轮盘赌。设为 0 时只保留首段的直接光或未命中的背景。 |
| `--direct-only`、`--primary` | 分别用于只看首碰直接光、只看首碰材质与覆盖率。 |
| `--octree-sigma`、`--octree-leaf-size`、`--no-octree` | Macrofacet 默认用 3σ、4³ 叶块跳过正侧远区，可用 `--octree-leaf-size 1` 细分至单体素。负侧内部仍可能衰减光线。关闭八叉树可检查截断的影响。 |

输运采用 [Macrofacet Theory §4.2](https://arxiv.org/abs/2603.00280) 的局部独立性近似。方向消光由 [共享统计函数](../../Source/RenderPasses/LatticeGPIS/Macrofacet.slang) 计算，符号和量纲见下方统计引导章节。[体路径追踪器](../../Source/RenderPasses/LatticeGPIS/MacrofacetGPIS.cs.slang) 沿射线对每个相交体素做分段积分，在段内将标准化均值线性化，累积光学厚度至随机阈值 $-\log U$，反演得到散射位置。阴影射线向光源积分，权重为 $\exp(-\tau)$。每次散射后独立采样下一段自由程，不需要构造 GP 噪声格点或求三次多项式的根。

对理想导体，设 $v$ 指向上一个路径顶点，$l$ 指向光源，$h=\mathrm{normalize}(v+l)$。主光相函数含菲涅耳的响应为 $F(v\cdot h)D(h)/(4A)$。后续方向按可见梯度抽样，轴向分量的密度为 $x\phi(x-u)/A$（$x>0$），切向分量保留条件高斯分布。镜面反射后只需把菲涅耳乘入吞吐量。此处的消光与相函数来自连续局部模型，沿程相关性、离散格距、相关长度的空间导数及体素内曲率均会导致它与 Lattice 的结果有差异。当前未接入首碰降噪。

```powershell
python -B Scene/TungstenGPIS/TestMacrofacet.py
python -B Scene/TungstenGPIS/ValidateMacrofacet.py
```

第一个测试比较均匀薄层和正反梯度薄层的解析解。第二个实验在 Dragon 下分别渲染 1、4、16 spp 和独立的高采样参考图。它先检查原 Lattice 参数以及三个低采样检查点的逐像素一致性，再复用此前的 2048 spp 参考图。加 `--fresh` 可强制重算。各 pass 预热后单独测量 GPU 中位耗时，不含累积、加载或读回。两个报告在 `build/TungstenGPIS/macrofacet/DragonGPIS/report.html` 和其子目录 `ggx/report.html`。

### 比较积分和 Delta Tracking

两个模式共享同一组 GPIS 参数、八叉树裁剪、体素内线性化、材质和散射逻辑。首次启用 Delta 时，GPU 从解码后的三线性网格[构建上界](../../Source/RenderPasses/LatticeGPIS/MacrofacetMajorants.cs.slang)。每块固定覆盖 $4^3$ 个体素，存一个 32 位浮点数。使用单体素八叉树时，跟踪区间还会在下一个八叉树区域边界处截断。每个体素用角点的 $\mu/\sigma$ 范围、边差分以及最小 $\sigma,\ell$ 约束方向消光率。上界缓存在显存中，换相机、随机种子或切回积分时可以复用，重新载入资产时失效。

[Delta 路径](../../Source/RenderPasses/LatticeGPIS/MacrofacetDelta.slang) 沿块上界 $M$ 采样泊松候选点。设候选所在体素的整段长度为 $d$，原积分器算出的光学厚度为 $\tau$。接受概率为 $p=\tau/(Md)$，阴影射线将透射率乘以 $1-p$。接受后将候选点在段内的相对位置 $u$ 换成局部光学厚度 $u\tau$，用原有逆函数还原位置，保留段内变化的首碰分布。没有候选点的块可直接跳过。振幅接近零、数值极端或上界乘体素宽度超过 4 的块回退到逐格积分。两条路径都保留原有 3σ 截断和局部独立性近似。

```powershell
python -B Scene/TungstenGPIS/ValidateMacrofacetTracking.py --width 256 --spp 256 --batches 16 --frames 32
python -B Scene/TungstenGPIS/ValidateMacrofacetTracking.py --width 256 --spp 256 --batches 16 --frames 32 --level 4
```

报告位于 `build/TungstenGPIS/macrofacet-tracking/DragonGPIS/<phase>-<LOD>/report.html`。默认用原始网格和 GGX，粗层需要已有的相应 LOD 资产。比较脚本在相同相机和成对种子下分别测量首碰覆盖率、条件命中距离、完整光照和每帧 GPU 耗时，计时不含上界预计算。有限采样下两张图的差值包含噪声，报告同时给出分批估计的标准误。

### Dragon 的 Macrofacet 跨 LOD 验证

沿用 Release 环境，先按下文的 LOD 烘焙步骤生成并检查 Dragon 的 L1 至 L4。渲染需要 Falcor，离线分析使用 NumPy 和 SciPy。

```powershell
python -B Scene/TungstenGPIS/ValidateMacrofacetLOD.py
python -B Scene/TungstenGPIS/AnalyzeMacrofacetLOD.py
```

打开 `build/TungstenGPIS/macrofacet-lod/DragonGPIS/report.html` 逐层查看原图、覆盖率和差异图。原始线性 RGB、首碰掩码和采集参数保存在 `raw/*.npz`。离线分析还生成 `metrics.json`、`metrics.csv` 和 `noise.csv`。同一版渲染器中断后可以在采集命令加 `--resume`，改过渲染器、相机或光照后请重新采集。两条命令均可用 `--methods project` 只比较均值投影法。

实验固定相机、环境、主光、地面和 3σ 八叉树，关闭降噪。默认每张图 256×128，512 spp 分为 8 批，各层使用配对种子。Lattice 采用模式 2，每层格距为该层相关长度的 0.5 倍。Macrofacet GGX 和 Lattice 使用相同的材质模型，理想导体用于单独观察解析主光响应。GPU 耗时是预热后 8 帧、每帧 1 spp 的 GPIS 通道中位数。

如果已有下文 `ResolutionStudy.py` 的同尺寸 Lattice L0 深度，且对应样本数下的首碰覆盖率逐像素完全一致，分析脚本还会估计体素投影边长。缺少匹配的深度时会省略该项。

先比较各自 L0，衡量网格变粗对同一渲染器的影响。统一以 Lattice L0 为参考时还包含渲染模型的差异。CSV 的 `same_level_cov_rmse` 在同一网格上与 Lattice 比较。`response_cov_rmse` 先逐像素计算两种渲染器跨层覆盖率变化量之差，再估计其均方根。`partial_cov_rmse` 仅在参考模型的独立 L0 对照图上覆盖率为 5% 至 95% 的像素中计算。CSV 的覆盖率均为 0 至 1 的比例，报告的覆盖率误差乘 100 换算为百分点。

每一批先计算测试图与参考图的差值 \(D_b\)。用不同批次的交叉乘积估计期望图像之间的均方误差 \(\sum_{b\ne c}\langle D_b D_c\rangle/[B(B-1)]\)，尖括号表示取像素及通道平均。该估计用于覆盖率和高斯平滑后的线性 RGB，平滑标准差为 2 像素。按批次做留一法估计标准误。有限样本可能得到非正估计，表中显示未检出，原始 MSE 保留符号。色调映射后的 MAE、PSNR 仍含噪声，另渲染一张独立种子的 L0 用来观察噪声量级。独立对照和配对比较的噪声相关性不同，不宜直接相减。

## 静态视角降噪

沿用上面的 PowerShell 环境。默认 `--denoise off` 保留原来的累积管线。使用 `guided` 开启首碰统计引导，`plain` 只用亮度和方差做对照。两者都使用 [GPISDenoisePass](../../Source/RenderPasses/GPISDenoisePass)，在色调映射前累积和滤波。Tungsten 的四个入口和日出场景都支持这三个选项。

```powershell
./tools/.packman/cmake/bin/cmake.exe --build build/windows-vs2022 --config Release --target LatticeGPISPass GPISDenoisePass
python -B Scene/ChessSet/RenderGPIS.py --width 512 --lattice-mode 2 --samples 4 --denoise guided
python -B Scene/MountainCloud/RenderSunrise.py --width 512 --height 288 --samples 4 --denoise guided --linear
```

在 Mogwai 启动前设置 `$env:FALCOR_GPIS_DENOISE="guided"`，再加载对应的 `RenderGPIS.py`、`RenderSunrise.py` 或 `scripts/LatticeGPIS.py`。恢复原管线可设置为 `"off"` 后重启。使用图工厂时可直接传入 `denoise="guided", denoise_options={"iterations": 4, "strength": 1.0, "luminanceSigma": 2.5}`。

开启后，`GPIS.color` 和三个可选的首碰输出直接接到 `Denoise`。每帧每像素输入一条路径，无须额外追踪或串联 AccumulatePass。`Denoise.raw` 是未滤波的线性均值，`Denoise.output` 是滤波后的结果，只有后者送入 Filmic。Tungsten 入口同时保存 `.raw.npy` 和 `.npy`，日出入口加 `--linear` 保存这两份数据。首碰和体素诊断视图跳过滤波，Alpha 保留原始均值。

滤波器统计 GPIS、地面及天空的命中比例，按 GPIS 命中计算深度均值、深度方差、平均法线和云权重，并按所有有限命中计算反照率、粗糙度和金属度均值。云权重来自首碰处的材质混合。低样本下会降低对随机首碰的信任。相机移动、场景变化、分辨率变化或 GPIS 发出刷新信号时清空历史。当前没有运动重投影。更改重建参数只影响显示，不把滤波结果写回历史。

| 参数 | 默认 | 作用 |
|---|---|---|
| `iterations` | 4 | 1 到 5 层 À-Trous，每层使用 3×3 邻域，默认步长为 1、2、4、8 像素。 |
| `strength` | 1 | 线性混合系数。0 输出原始均值，1 输出完整滤波结果。 |
| `luminanceSigma` | 2.5 | 亮度差相对噪声的容许范围，取值 0.1 到 10。越大越容易跨亮度边缘混合。 |

### Dragon 的统计引导降噪

以下三档适用于三线性 `.gpis` 资产。相机、场、主光或渲染选项改变时，LatticeGPISPass 会在独立的 GPU 调度中沿每个像素中心射线积分一次，静态帧复用五张 RGBA16F 纹理。不开启统计引导时不会生成这些纹理。颜色仍由 Lattice 求交及路径追踪给出，滤波后会引入重建偏差。

| 模式 | 引导信号 |
|---|---|
| `stat-depth` | 首碰概率投到相机深度的 8 个区间，相邻区间线性分配，另有地面、天空两个终止事件。用归一化分布的 Bhattacharyya 系数四次方调整空间权重。 |
| `stat-normal` | 再比较条件可见法线的均值和协方差，覆盖率低时减弱约束。 |
| `stat-specular` | 再比较主光半向量的对数响应。只估计方向变化，未追踪阴影或积分环境光。 |

模型参考 [Huang 等的 Macrofacet Theory §4.2](https://arxiv.org/abs/2603.00280)。令 $v$ 指向相机，$z=\mu/\sigma$，局部各向同性近似下，零等值面上的梯度以 $\sigma/\ell$ 为单位服从 $G\sim N(m,I)$，其中 $m=(\nabla\mu-z\nabla\sigma)\ell/\sigma$。令 $u=m\cdot v$、$A=u\Phi(u)+\phi(u)$，方向消光为 $\chi=\phi(z)A/(\ell\Phi(z))$，每段赋予概率 $T_\mathrm{in}-T_\mathrm{out}$。积分沿用体素 DDA 和正侧八叉树跳空。忽略了相关长度梯度、离散噪声与沿程相关的修正，因此预测的覆盖率可能偏离 Lattice 的实测值。

可见法线矩按 $(G\cdot v)_+$ 加权，再以均方根长度近似归一化。镜面主光引导以 $D(h)/(4A)$ 为基础，其中 $D(h)$ 是梯度沿半向量的径向三阶积分。粗糙度以角宽近似，省略菲涅耳项。代码见 [StatisticalGuides.slang](../../Source/RenderPasses/LatticeGPIS/StatisticalGuides.slang) 和 [Filter.cs.slang](../../Source/RenderPasses/GPISDenoisePass/Filter.cs.slang)。

```powershell
python -B Scene/DragonGPIS/RenderGPIS.py --width 512 --samples 4 --lattice-mode 2 --denoise stat-specular
python -B Scene/TungstenGPIS/ValidateDenoise.py --scene DragonGPIS --width 512 --reference-only --reference-samples 2048 --output build/TungstenGPIS/statistical-denoise
python -B Scene/TungstenGPIS/ValidateStatisticalDenoise.py --frames 12 --repeats 8
```

在 `build/TungstenGPIS/statistical-denoise/DragonGPIS/report.html` 查看同 SPP 与同稳定帧 GPU 时间的比较。每组共用一次路径追踪。计时为公共追踪加上各自累积或滤波 pass 的 GPU 中位数，重建引导的成本另列。使用 `python -B Scene/TungstenGPIS/AnalyzeStatisticalDenoise.py` 可从现有数据重新生成报告。

### 与高采样参考图比较

准备 ChessSet、DragonGPIS 和[日出场景资产](../MountainCloud/Sunrise.md#准备资产)。日出测试复用 `build/sunrise/phase/raw.vdb`。若文件缺失，脚本调用 CloudLayoutBake 生成未预滤波的云布局。

```powershell
python -B Scene/TungstenGPIS/TestDenoise.py
foreach ($scene in "ChessSet","DragonGPIS","SunriseDefault","Sunrise") {
    python -B Scene/TungstenGPIS/ValidateDenoise.py --scene $scene
}
python -B Scene/TungstenGPIS/DenoiseReport.py
```

两个 .gpis 场景用原始分辨率、格点模式 2、格距系数 0.5 和 3σ 八叉树。两组日出测试均先插值密度、精化交点，并在采样前完成 clipmap。SunriseDefault 的云相关长度为 0.052，格距系数为 0.5。Sunrise 匹配此前短相关长度实验，云相关长度为 0.0065，世界格距为 0.0025。只在这个短相关长度测试中可以加 `--reuse-sunrise`，脚本核对参数、首帧均值和参考均值后复用已有的 1024 spp 数据。单独重跑参考或低采样可用 `--reference-only` 或 `--low-only`。

打开 `build/TungstenGPIS/denoise/report.html` 可切换 1、4、16、32 spp，查看绝对误差并同步放大。原图和两种滤波共用低采样路径，参考图是同一 GPIS 场景用独立种子累积的 1024 spp 原图。它仍含有限采样误差。报告按固定 Reinhard 映射和 1/2.2 次幂计算 PSNR、MAE，同时在 `metrics.csv` 保存线性 HDR RMSE、各通道偏差、云团窗口的 PSNR 以及 GPU 分项耗时。测量在图像读回结束后进行，预热 5 帧后取 8 帧中位数。滤波耗时只包括独立的降噪 Pass。

## 格点模式

四个场景均从单层模式启动。双层模式只适用于 `.gpis` 资产。在 Mogwai 的 GPIS 面板中选择 `Lattice mode`，或在加载对应的 `RenderGPIS.py` 后调用 `set_lattice_mode(1)`。把参数改为 2 可试用梯度方差匹配，改为 0 可回到单层。三个模式共用原始参数网格与八叉树，每段都用三次 Hermite 求交。

| `latticeMode` | Mogwai 选项 | 格距与权重 |
|---|---|---|
| 0 | Single level | 每个物体用一个格距，默认为该物体最短相关长度的 0.5 倍。卷积核随局部相关长度变化。 |
| 1 | Two levels (Tungsten) | 选取包围局部相关长度的两个独立平稳格点层，按长度线性插值，再将两个权重的平方和归一为 1。 |
| 2 | Two levels (gradient matched) | 使用与模式 1 相同的两层，调整权重以近似匹配局部平稳核的梯度方差。 |

双层模式的物理相关长度为 \(L_j=b\,2.5^j\)，层号 \(j\) 可取负数。每层的格距为 \(0.5L_j\)。两种双层模式沿用 Falcor 的默认 `kernelRadiusInEll=3`，每层支撑半径为 \(3L_j\)。模式 1 沿用 Tungsten 的混合权重，原项目双层模式的默认支撑半径与此不同。

模式 2 以 \(w_0^2+w_1^2=1\) 和 \(w_0^2/L_j^2+w_1^2/L_{j+1}^2=1/\ell^2\) 为目标，其中 \(\ell\) 为采样位置的相关长度。靠近层边界时会平滑较小的权重，避免导数发散。格点离散、插值和空间变化的权重导数仍会影响实际梯度统计。

场景脚本的 `LATTICE_BASE_ELL` 取自 Tungsten 的 `gaussian_process.covariance.cov.lengthScale`。它通过 `latticeBaseEll` 传给渲染器，两个分量按烘焙文件中的物体顺序分别指定 \(b\)。可以用 `Base ell per object` 调整，填 0 时使用该物体的最短相关长度。单物体场景只使用第一个分量。

| 场景 | 第一个物体 | 第二个物体 |
|---|---|---|
| ChessSet | 黑棋 0.2 | 白棋 0.02 |
| CoffeeMug | 杯子、碟子和蒸汽共用 0.025 | — |
| DragonGPIS | 龙 1 | — |
| Statue | Rhino 1 | Bressant 1 |

在命令行可将同一视角的三档结果分别保存。默认输出名在模式 1、2 下会添加 `-lattice1`、`-lattice2`，使用 `--output` 时按指定文件名保存。

```powershell
python -B Scene/DragonGPIS/RenderGPIS.py --width 320 --samples 80 --lattice-mode 0
python -B Scene/DragonGPIS/RenderGPIS.py --width 320 --samples 80 --lattice-mode 1
python -B Scene/DragonGPIS/RenderGPIS.py --width 320 --samples 80 --lattice-mode 2
```

### 数值检查和性能对比

```powershell
python -B Scene/TungstenGPIS/ValidateTwoLevelBlend.py --gpu
python -B Scene/TungstenGPIS/ValidateTwoLevel.py --width 320 --samples 10 --frames 8 --check-octree
```

第一条命令先用 CPU 检查权重、导数和局部平稳分量的梯度方差。加上 `--gpu` 会直接调用渲染器的 Slang 函数，检查反弹起点的条件场值与斜率、跨层连续性、非单调相关长度的首次跨层位置和常量边界。每条射线的两层共用一对起点观测量。沿射线经过任一层的格点、体素面或尺度分界时，都从该处重新拟合三次段。

第二条命令在相同相机和种子下比较首碰覆盖率、光照和 GPIS 通道 GPU 耗时，结果写入 `build/TungstenGPIS/two-level/*.json`。测试重复切回单层并检查逐像素一致性。不同模式使用不同的随机场，应对比统计量。三种模式的核形状和首碰分布可能不同。增加 `--scene ChessSet` 可只测棋子场景。

## 单层格点缓存

各场景的 `RenderGPIS.py` 用 `PAIR_CAPACITY` 指定每条射线可复用的高斯系数对数。同一场景的多个物体共用容量设置，每条射线独立缓存系数。直接创建 `LatticeGPISPass` 时，属性 `latticePairCapacity` 默认是 16。

| 场景脚本 | 默认容量（对） | 每个线程组的共享内存 |
|---|---:|---:|
| ChessSet | 64 | 32 KiB |
| CoffeeMug | 16 | 8 KiB |
| DragonGPIS | 64 | 32 KiB |
| Statue | 32 | 16 KiB |

Mogwai 中的 `Lattice cache (pairs)` 可选 16、32、64 对。第一次切换可能需要编译着色器，切换后重新累积图像。网格和八叉树可以继续复用。双层模式无需调整 `latticePairCapacity`。

格距和核支撑范围保持不变。当某个采样位置的核支撑超过容量时，该次求值重新生成全部所需系数。较大的缓存可以减少重复生成，也会占用更多共享内存。可用以下命令临时覆盖场景设置或测量三种容量。

```powershell
python -B Scene/ChessSet/RenderGPIS.py --pair-capacity 32 --width 320 --samples 4
python -B Scene/TungstenGPIS/ValidatePairCache.py --scene ChessSet --width 320 --samples 4 --frames 16
```

验证脚本对相同随机种子的完整光照逐帧比较线性 RGBA，并测量预热后的 GPIS 通道 GPU 耗时，结果保存到 `build/TungstenGPIS/pair-cache/<场景名>.json`。

## 稀疏八叉树

四个场景默认启用 `tabulatedOctree`。Lattice 的 `tabulatedOctreeLeafSize` 默认是 1，即最小叶节点覆盖一个三线性插值体素，设为 4 可恢复原来的 4³ 叶块。Macrofacet 的默认值仍为 4。两者都支持 1 和 4。每个物体独立建树，直接读取已有 `.gpis`，无需重新烘焙。这里的分辨率指原始参数网格中的体素数，与射线上的噪声格距 $\Delta$ 无关。

首次启用时，GPU 对每个 4³ 体素块的 5³ 个角点分类。CPU 每 8³ 个体素只读回一个 32 位字，合并同类节点并生成 16³ 的查询入口。单体素模式下，仅当块内角点的分类不一致时，再由 GPU 检查各体素的八个角点。2³ 子块内分类完全相同时可一次处理八个体素。两种精度的树均按需建立，各自只保留最近使用的带宽。切换视角、累积帧或切回同一带宽和精度时无需重建。

Lattice 默认 `tabulatedOctreeSigma=3`。只有区域内所有角点都满足 μ > 3σ，或全部满足 μ < −3σ，才跳过整个区域。σ 是该角点的局部标准差。两个通道使用相同的非负三线性权重，故插值后的均值也在统计带外，但随机实现仍可能穿越零点。更小的叶块能跳过更多带外体素，也可能丢掉 4³ 模式保留的少量交点。

相机、反弹和阴影射线共用同一棵符号树。带 Renewal+ 条件的射线先在起点体素用上一跳的未归一化梯度约束场值和出射方向导数，从下一体素起即可使用这棵树，无需等到 `birthEnd`。未判定区域的详细求交仍使用条件修正。树按先验均值和标准差分类，条件化可能改变带外区域的穿越概率，因此 ±3σ 裁剪可能漏交，不能保证条件透射率保持不变。

每种精度的符号树使用两份 `uint32` 数组。不同物体共用这两份数组，按物体的入口偏移和三轴尺寸索引。可选的[跨体素统计上界](#八叉树节点统计上界与跨体素求交)直接复用这些入口。

| 数组 | 每项含义 |
|---|---|
| `octreeNodes` | 0 为未判定，1 和 2 分别为正区和负区。值 ≥ 3 时减 3 得到子节点首地址。大于 4³ 的节点有连续八个子节点。混合 4³ 块指向四个字，按 Morton 顺序每个体素存两位，一次读取可判断所选 2³ 子块及其内的单个体素。 |
| `octreeEntries` | 每 16³ 个体素一个入口。低 5 位存节点边长的以 2 为底的对数，高 27 位存节点编码。向下最多两次读取到 4³ 块，遇到混合块再读一次。 |

可以在 Mogwai 的 `Sparse octree`、`Minimum leaf` 和 `Octree band (sigma)` 控件中调整，也可以在命令行对照。

```powershell
python -B Scene/DragonGPIS/RenderGPIS.py --width 128 --samples 6 --no-octree --output build/TungstenGPIS/dragon-full.png
python -B Scene/DragonGPIS/RenderGPIS.py --width 128 --samples 6 --octree-sigma 3 --output build/TungstenGPIS/dragon-tree.png
python -B Scene/DragonGPIS/RenderGPIS.py --width 128 --samples 6 --octree-leaf-size 4 --output build/TungstenGPIS/dragon-brick.png
python -B Scene/TungstenGPIS/ValidateOctree.py --width 128 --samples 6 --frames 9
python -B Scene/TungstenGPIS/ValidateOctree.py --scene DragonGPIS --width 128 --samples 6 --frames 9 --lattice-mode 2
```

`ValidateOctree.py` 在指定的格点模式内切换八叉树，对相同相机和随机种子逐帧比较命中遮罩、首碰距离、反照率和光照 RGB。它正序和反序各测一轮，报告 GPIS 通道的 GPU 耗时中位数，排除加载、建树、着色器编译和读回。结果在 `build/TungstenGPIS/octree/*.json`。双层报告同样带有 `-lattice1` 或 `-lattice2` 后缀。

## 体素内自适应求交

在 Mogwai 选择单层 Lattice 和 `Every voxel face`，用 `Adaptive intersection` 设置最大候选区间长度。命令行使用 `--adaptive-steps`，渲染通道属性是 `latticeAdaptiveSteps`。八叉树先决定哪些体素需要进入求交，随后才检查体素内部的完整格点区间。两项可独立开关。

| 取值 | 求交策略 |
|---|---|
| 0（默认） | 沿用每个细段的三次 Hermite 求交。 |
| 2 | 尝试跳过 $2\Delta$。利用实际 Box–Muller 系数幅度的保守上限 6.2 和预测残差的 1 范数估计余量。 |
| 4 | 先尝试 $4\Delta$，使用预测残差标准差的 4.25 倍作为余量。有疑问时按从左到右的顺序细分到 $2\Delta$、$\Delta$。 |

两种模式均保持 $\Delta=0.5\ell_{\min}$ 的默认噪声格距、随机种子、相位和起点条件。候选区间完全位于一个体素内，要求八角点相关长度相同且匹配物体记录的最小或最大值，振幅均为正。均值和振幅可以在体素内变化。对跨体素面、非恒定相关长度、起点条件影响范围及不足两个完整格距的区间，仍按细段求交。双层 Lattice 和格点插值缓存各自沿用原有逻辑。若整个物体的体素对角线短于两个格距，或一维相关长度剖面处处变化，就不会为该物体构建预测表。

设 $W$ 为沿射线的单位振幅噪声，$z$ 为这条射线使用的格点系数。将候选区间左右端点的 $W,\Delta W'$ 写成 $Y=Az$，内部某格点的同一对量写成 $Bz$。由实际有限支撑卷积核及其导数[预计算](../../Source/RenderPasses/LatticeGPIS/AdaptiveLattice.cpp)

$$
P=BA^\mathsf{T}(AA^\mathsf{T})^{-1},\qquad R=B-PA.
$$

命中测试只用 $PY$ 估计内部格点，用 $R$ 给出安全余量。对每个细段检查其三次 Bézier 控制值 $F_i,\ F_i+\Delta F'_i/3,\ F_{i+1}-\Delta F'_{i+1}/3,\ F_{i+1}$。仅当[全部控制值在计入余量后仍同号](../../Source/RenderPasses/LatticeGPIS/AdaptiveLattice.slang)才跳过。其余区间复用已求出的真实端点并继续细分。最终交点、距离和法线始终由原来的细段求出。

4 步模式带统计风险。理想独立高斯系数和精确算术下，固定候选的三个内部格点各有三个待检查量，单侧并集界 $9\Phi(-4.25)\approx9.62\times 10^{-5}$。此数值只描述固定候选的筛选，不能当成自适应整条射线或 3σ 裁剪的误差保证。2 步模式采用有界系数估计，浮点实现仍有舍入误差。

```powershell
python -B Scene/CoffeeMug/RenderGPIS.py --width 384 --samples 64 --octree-leaf-size 1 --adaptive-steps 4
python -B Scene/TungstenGPIS/TestAdaptive.py
python -B Scene/TungstenGPIS/ValidateAdaptive.py --scene CoffeeMug --width 384 --samples 16 --rounds 6 --frames 12
python -B Scene/TungstenGPIS/ValidateAdaptive.py --scene CoffeeMug --width 384 --samples 16 --counts --save-mean
python -B Scene/TungstenGPIS/ValidateAdaptive.py --scene CoffeeMug --width 192 --samples 8 --stages primary --modes brick uncut four --rounds 0 --output build/TungstenGPIS/adaptive/uncut
```

`TestAdaptive.py` 在临时合成场上检查正负两侧、边界残块、两物体、变振幅、切换带宽、格点缓存和双层模式回退，不依赖场景资产。`ValidateAdaptive.py` 用相同种子逐样本比较首碰法线、距离和完整光照。参考 `fine` 为 1³ 固定步长，`brick` 为 4³ 固定步长，`uncut` 关闭统计八叉树，`two` 和 `four` 在 1³ 上启用自适应。正反交替测量预热后的 GPIS GPU 时间，排除场景导入、建树、编译和图像读回。

加 `--counts` 会单独启用 `GPIS.traversalStats` 输出，四个通道分别记录细查的体素数、`sampleProfile` 卷积求值次数、成功跳过的 2 步区间数和 4 步区间数，包含反弹和阴影。此时不计时。结果默认写入 `build/TungstenGPIS/adaptive/<场景>.json` 和 `<场景>-counts.json`。加入 `--save-mean` 会额外保存逐像素平均 RGBA 或四通道工作量的 NumPy 文件。

## 八叉树节点统计上界与跨体素求交

在 Mogwai 选单层 Lattice、`Every voxel face` 和 `Sparse octree`，勾选 `Cross-voxel node jumps`。`Node margin (sigma)` 对应属性 `latticeNodeSigma` 和命令行 `--node-sigma`。默认 0 关闭，勾选后从 6 开始。对静态三线性 `.gpis`，可与体素内的 `--adaptive-steps` 合用。动态统一 GPIS clipmap 通过 `fieldBandSigma` 开启符号树，同样支持节点跳跃。双层 Lattice、格点插值缓存、原始密度先插值再解码和 Macrofacet 沿用各自的求交逻辑。

- `--octree-sigma 3` 按 $\mu\pm3\sigma$ 静态分类，适用于所有随机实现共用的八叉树。
- `--node-sigma 6` 依据本条射线已经采到的场值，给**场的增量**留出 6 倍标准差的余量。余量越大，跳跃越保守。该选项不会扩大 3σ 壳，也不会改变噪声格距、相位或随机数。

### 存储和构建

[TabulatedGPIS](../../Source/RenderPasses/LatticeGPIS/TabulatedGPIS.cpp) 复用原树的 `octreeEntries` 索引。每个 $16^3$ 入口有一个 [20 字节记录](../../Source/RenderPasses/LatticeGPIS/OctreeBounds.slang) 和一个 4 字节的子节点偏移。未判定或混合入口额外保存八个 $8^3$ 子记录，顺序为 $x+2y+4z$。更细的叶节点沿用包含它的上界，符号仍可细分到 $1^3$。已分类入口只保留父记录。若入口数为 $N$，其中 $A$ 个入口细分，额外显存为 $24N+160A$ 字节。

[GPU 构建程序](../../Source/RenderPasses/LatticeGPIS/BuildOctreeBounds.cs.slang) 对每个 $8^3$ 区域读取 $9^3$ 个角点，包括边界。对 $q\in\{\mu,\sigma,\ell\}$，令 $L_q$ 为三个轴向最大绝对边差分组成的向量的二范数除以体素宽度。三线性插值的每个偏导是该方向四条边差分的凸组合，故对单位射线 $|q'|\le L_q$。记录的五个量为 $\mu_{\min},\mu_{\max},\sigma_{\max},L_\mu,\sqrt M$。父节点对各子节点的下界取最小，对上界取最大。

静态场在首次启用时构建。更改场、八叉树带宽、噪声格距或核支撑半径时更新对应缓存。两种叶块精度各自缓存。调整节点余量、移动相机、换种子或切换累积帧均可复用。关闭节点跳跃后，已分配的缓存保留到相应树失效或释放。

[动态 clipmap](../../Source/RenderPasses/LatticeGPIS/MeshClipmap.cpp) 在每一级的世界对齐 $8^3$ 节点存五个相同的量，每个节点覆盖原八叉树的八个 $4^3$ 查询块。边缘按真实活动窗口截断，使用环形缓存地址及求交器的 `clipTransitionNode` 父层插值。设每轴采样点数为 $r$、层数为 $L$，缓存占 $20L(1+(r-1)/8)^3$ 字节，含覆盖未对齐窗口的额外一行。启动预览有独立缓存。只有已发布层可以参与跳跃。窗口变化会重新归约受影响的层和依赖其边界的细层，参数未变的静止帧复用已有记录。格距或核支撑变化时所有层的记录失效。GPU 归约在发布时执行，原来的 CPU 分帧烘焙预算只控制采点。动态跳跃限制在本级 $8^3$ 节点内，LOD 过渡处保留逐格推进。

### 非平稳离散核的导数上界

沿射线写 $G(t)=w(t)^\top z$，$z$ 为单位高斯系数向量，$w_i=\sigma W_i$。用 [varyingWeight](../../Source/RenderPasses/LatticeGPIS/LatticeNoise.slang) 中带平滑截断窗 $H$ 的权重，$W_i=(2/\pi)^{1/4}\sqrt{\Delta/\ell}\exp(-x_i^2)H(x_i)$，$x_i=(t-t_i)/\ell$，$t_i$ 为带相位的格点。对固定的格距 $\Delta$，

$$
w_i'=\sigma' W_i+\frac{\sigma}{\ell}
\left[W_{i,x}+\ell'\left(-\tfrac12 W_i-x_iW_{i,x}\right)\right],
\quad
\|w'\|_2\le \sqrt M=L_\sigma A_0+
\frac{\sigma_{\max}}{\ell_{\min}}(A_1+L_\ell A_2).
$$

这里 $A_0,A_1,A_2$ 依次约束 $W,W_x,-W/2-xW_x$ 的二范数。设 $s=\Delta/\ell_{\min}$，核支撑半径为 $R$ 倍相关长度，$\tau=\min(0.5,R/2)$。每个非负单峰函数的格点和乘以格距至多为积分加格距乘峰值。对无窗项的平方按单峰区间累加，再对窗导数的两个宽度为 $\tau$ 的区间使用 $|H'|\le 1.5/\tau$，可取

$$
E=0.894\,\frac{1.5}{\tau}\exp[-(R-\tau)^2]\sqrt{2(\tau+s)},\qquad
A_0=\sqrt{1+0.799s},\quad
A_1=\sqrt{1+1.175s}+E,\quad
A_2=\sqrt{0.5+0.725s}+RE .
$$

因此三维变化的 $\sigma$ 和 $\ell$ 均参与上界，节点内无需假设平稳。$\sqrt M$ 的单位为场值除以世界空间距离，$M$ 约束未加条件的噪声沿线导数方差。

### 从当前场值决定跳跃

静态场的[跨体素测试](../../Source/RenderPasses/LatticeGPIS/AdaptiveNodes.slang) 先检查包含起点的 $16^3$ 节点。若候选距离小于四个体素宽，再尝试对应 $8^3$ 子节点，保留可走得更远的结果。每次测试都受对应节点出口约束。设起点的实际场值为 $v$、均值为 $\mu_0$，取

$$
a=\begin{cases}
\mu_0-\mu_{\min}, & v>0,\\
\mu_{\max}-\mu_0, & v<0.
\end{cases}
\qquad
B(d)=d+\tfrac13\min(d,h_{\max}).
$$

$h_{\max}$ 是一个原始细段的长度上界，取格距与体素对角线中较小者并留浮点余量。三次 Hermite 段的 Bézier 控制值来自端点值以及端点值加减段长乘导数的三分之一。三线性均值沿直线限制后，其控制值是角点均值的凸组合。故均值向零点的最大变化可用 $\min(a,L_\mu B(d))$ 约束。对噪声，端点权重差的二范数至多为 $\sqrt M d$，控制柄再贡献至多 $\sqrt M\min(d,h_{\max})/3$。

令 $k$ 为节点余量。Renewal+ 起点条件使系数变为 $z+\delta z$。在其影响范围内，以 $c=\sum_j|\alpha_j|\|r_j\|_2$ 约束 $\|\delta z\|_2$，其中 $r_j$ 是起点场值和方向导数的观测行，$\alpha_j$ 是已求出的修正系数。其余位置取 $c=0$。求解满足下式的距离 $d$，并保留数值余量。

$$
|v|>\min(a,L_\mu B(d))+(k+c)\sqrt M\, B(d).
$$

测试成功时，落点向前一侧对齐到原始 DDA 体素面，并在可能命中的区域前保留一个完整体素，由原求交器生成下一段共享的端点值和导数。没有足够距离时继续原细段求交。全程使用同一条射线的系数，跨过的体素不会被合成一段三次多项式。

**误差范围**　对预先固定的起点和单个控制值，理想独立高斯系数下，未加条件的增量超过双侧 $k$ 倍标准差的概率至多为 $2\Phi(-k)$。实际区间依据已观测的场值自适应选择，沿途还会测试多个控制值、多个节点。这个尾概率不能直接作为整条射线的漏交上界。原有 ±3σ 裁剪本身的误差也不在此比较内。

### 运行和复核

```powershell
python -B Scene/DragonGPIS/RenderGPIS.py --width 384 --samples 16 --node-sigma 6
python -B Scene/TungstenGPIS/TestOctreeBounds.py
python -B Scene/TungstenGPIS/TestAdaptive.py
python -B Scene/MountainCloud/TestClipmapBounds.py
python -B Scene/TungstenGPIS/ValidateAdaptive.py --scene DragonGPIS --width 384 --samples 16 --modes nodes --node-sigma 6 --frames 8 --rounds 4 --save-mean --output build/TungstenGPIS/adaptive/nodes
python -B Scene/TungstenGPIS/ValidateAdaptive.py --scene DragonGPIS --width 384 --samples 16 --modes nodes --node-sigma 6 --counts --save-mean --output build/TungstenGPIS/adaptive/nodes
```

`fine` 与 `nodes` 共用 $1^3$ 叶节点和 ±3σ 带宽。`nodes4` 额外开启体素内四步测试。`--counts` 下，`GPIS.nodeStats` 的四个分量依次为节点测试次数、成功跳跃次数、跨过的轴向平面总数和条件影响范围内的跳跃次数。多轴同时过面时分别计数。`node_setup_sync_ms` 测量首次启用节点的同步墙钟时间，含属性更新、构建程序准备、缓冲区构建和一次颜色读回。常规计时在预热后独立测量 GPIS 通道，不含统计输出。

`TestClipmapBounds.py` 使用随仓库提供的 Ridge 和 CloudBand 资产。该测试选取较长的相关长度，检查移动窗口、预览、回到原视角、随机相位及原始密度模式的回退。已有日出资产时，可用 `python -B Scene/MountainCloud/RenderSunrise.py --band 3 --node-sigma 6 --linear` 测试日出场景。

### 节点余量 6 的实测结果

在 RTX 4060 Laptop GPU 上用 D3D12 Release 测量完整光照。下表两列时间均为 1 spp 的 GPIS 通道中位数。每种模式预热后交错测量 32 帧。ChessSet 的首轮波动较大，表中列出每种模式 200 帧的复测。卷积次数包含相机、反弹和阴影射线，按全图像素和样本数平均。

| 场景 | 图像尺寸 | 逐格 ms | 节点跳跃 ms | 卷积次数变化 | 额外显存 MiB |
|---|---|---:|---:|---:|---:|
| DragonGPIS | 384 × 192 | 395.75 | 105.04 | 429.54 → 94.75 | 17.12 |
| Statue | 256 × 128 | 31.96 | 14.39 | 191.22 → 65.30 | 5.71 |
| ChessSet | 320 × 160 | 34.38 | 39.36 | 101.62 → 71.09 | 0.44 |
| CoffeeMug | 192 × 256 | 15.77 | 15.35 | 32.55 → 32.55 | 0.13 |

四场景分别用 16、8、10、8 spp 比较。首碰和完整光照各 2,347,008 组配对样本，命中、深度、法线和线性 RGB 均未观察到变化。单独对 Dragon 用 256 × 128、16 spp 扫描节点余量，降至 2 时出现 4 次漏交，降至 1 时出现 323 次。这里固定了原树的 3σ 裁剪，所有比较仅反映新增跳跃的影响。

建议先比较逐格耗时和节点跳跃耗时。ChessSet 的卷积减少了约 30%，但耗时增加了约 14%。CoffeeMug 约 177 万次节点测试只触发了 26 次跳跃，单独使用体素内 `--adaptive-steps 4` 的耗时为 12.45 ms。这两种情况都适合保留默认关闭设置。

## 从已有 GPIS 生成和验证粗层

DragonGPIS 和 ChessSet 支持直接从原始 `.gpis` 生成 L1 到 L4。各级独立读取 L0 的统计量，每一级的体素边长为原来的 \(f=2^L\) 倍。保持相机、材质、物体变换与有效包围盒不变。末端不齐的节点按常数延拓，文件尾的 `CLIP` 限制求交范围。当前拟合假设 L0 的振幅和相关长度沿 Z 轴不变，适用于这两个场景。

在上面的 Release 环境中执行以下命令。前两步需要原始场景的 `.gpis` 文件。可通过 `--scene ChessSet --levels 2` 单独烘焙一个层级。生成完整报告时需要两组场景和全部层级的校验与渲染结果。

```powershell
./tools/.packman/cmake/bin/cmake.exe --build build/windows-vs2022 --config Release --target LatticeGPISPass
python -B Scene/TungstenGPIS/BakeLOD.py
python -B Scene/TungstenGPIS/CheckLOD.py
python -B Scene/TungstenGPIS/ValidateGPISLOD.py --scene DragonGPIS --width 160 --samples 256 --frames 16 --lattice-mode 2
python -B Scene/TungstenGPIS/ValidateGPISLOD.py --scene ChessSet --width 160 --samples 256 --frames 16 --lattice-mode 2
python -B Scene/TungstenGPIS/LODReport.py
```

生成文件在 `build/TungstenGPIS/lod/<场景名>/`，总表和交互对照在其上级目录的 `metrics.csv` 和 `report.html`。普通命令行渲染默认使用 L0。显式选择粗层后，默认使用 `project`。下列两行可单独预览粗层。

```powershell
python -B Scene/DragonGPIS/RenderGPIS.py --lod 3 --lod-method project --lattice-mode 2 --width 160 --samples 256
python -B Scene/ChessSet/RenderGPIS.py --lod 2 --lod-method project --lattice-mode 2 --width 160 --samples 256
```

### 烘焙方法

| `--lod-method` | 粗均值 μ | 粗振幅 σ | 粗相关长度 ℓ |
|---|---|---|---|
| `point` | 直接抽取 | 直接抽取 | 直接抽取 |
| `project` | 最小二乘投影 | 直接抽取 | 直接抽取 |
| `variance` | 最小二乘投影 | 补偿残差方差 | 直接抽取 |
| `gradient` | 最小二乘投影 | 补偿残差方差 | 匹配三轴平均梯度方差 |
| `acf` | 最小二乘投影 | 补偿残差方差 | 拟合多个距离的自协方差 |

投影最小化粗网格三线性重建在细网格节点上的平方误差。用实际存储的 FP16 均值重建后，计算残差 \(R=\mu_0-I\mu_L\)。在每个粗节点周围的 \((f+1)^3\) 个细节点上取统计量，补偿后 \(\sigma_L^2=\mathbb E[\sigma_0^2]+\operatorname{Var}(R)\)。

梯度方法用细格边的有限差分，按轴去除平均斜率，令 \(\sigma_L^2/\ell_L^2\approx\mathbb E[\sigma_0^2/\ell_0^2]+\operatorname{tr}(\operatorname{Cov}(\nabla R))/3\)。ACF 方法把局部平方指数核均值和中心化残差自协方差相加，用点对数加权拟合单一相关长度。L1、L2 使用 1、2 个细格的距离，L3 加入 4，L4 再加入 8。两种方法均为局部平稳、各向同性近似。三线性参数场的导数、双层格点的插值和首碰条件可能使渲染统计偏离拟合目标。

### 如何读结果

同一场景固定相机、随机种子和渲染设置，另渲染独立种子的 L0 估计采样波动。首碰通道用 `sdfPrimaryNormals` 和 `sdfPrimaryDistance` 输出世界空间法线和距离，排除地面。完整光照保留地面与环境。报告的覆盖率 RMSE 以百分点为单位，逐像素比较首碰概率。法线与深度误差用双方较小的覆盖率加权。前景颜色误差由 L0 覆盖率加权，报告使用固定的 Reinhard 映射与 1/2.2 次幂，日常预览使用原场景色调映射。

CSV 中的 `coverage_split_mse` 是前半和后半样本分别得到的配对覆盖率差的乘积均值，用于估计系统偏差的均方。有限采样时它可以为负，`split_rms_pp` 先截到非负再开方并换算为百分点。纹理数据量只含 μ、σ、ℓ，未计八叉树与资源对齐。GPU 耗时取预热后 GPIS 通道单帧的中位数。

### 跨图像分辨率对照

先完成两个场景的 `BakeLOD.py` 和 `CheckLOD.py`。使用相同的 Release 环境，在仓库根目录执行以下命令。

```powershell
python -B Scene/TungstenGPIS/ResolutionStudy.py --render
```

渲染中断后，用 `--resume` 代替 `--render` 可以保留已完成的场景与图像尺寸组合。更改了场景资产、着色器或实验设置后，请使用 `--render` 全量重测。

每个场景分别以 128×64、256×128、512×256 和 1024×512 的分辨率渲染。各分辨率都包含 L0、独立种子的 L0、L1 至 L4 的 `project`，以及 L4 的 `point` 和 `gradient`。每组都渲染 128 spp 的首碰和 128 spp 的完整光照，保持双层格点模式 2、每层 0.5 倍相关长度的格距和 3σ 八叉树。每组计时取预热后 8 帧的 GPU 耗时中位数。

结果保存在 `build/TungstenGPIS/lod/resolutions/`。打开 `index.html` 可以拖动分界线、放大同一位置的局部图、查看逐像素覆盖率差异。下方表格按图像分辨率和体素层级排列，点击数值即可切换。另有 `metrics.csv`、各场景的 `-normals.svg` 与 `-lit.svg` 局部对照图。每组原始 PNG 和 NumPy 数据保存在 `<场景名>/<图像宽度>/`。去掉 `--render` 可重新校验已有数据并生成报告。

体素的平均投影边长按 L0 的每像素统计量估算。记相机水平视场角为 \(\theta_x\)，图像宽度为 \(W\)，以像素为单位的焦距为 \(f=W/(2\tan(\theta_x/2))\)。将 L0 的平均首碰距离按像素中心射线换算为轴向深度 \(z\)，体素边长 \(h\) 对应的屏幕平行线段长约为 \(fh/z\) 像素。全图取 L0 命中概率加权的均值。龙和棋子的水平视场角分别固定为 45° 和 25°。若调整相机，需要同步修改 `ResolutionStudy.py` 中的 `FOV_X`。

## 重新烘焙

每个场景的本地 `.gpis` 保存在各自的 Scene 目录中。四个生成文件合计约 1.50 GB，已单独列入 Git 忽略规则。现有文件可以直接渲染。新检出或清理了这些资产时，可从 `sparse-conv-gpis-tungsten/gpis-scenes` 下的原始 VDB 重新生成。

```powershell
./tools/.packman/cmake/bin/cmake.exe --build build/windows-vs2022 --config Release --target LatticeGPISPass
python -B Scene/TungstenGPIS/Bake.py
```

`Bake.py` 默认在相邻的 Tungsten 仓库中查找 VDB。可以用 `--source D:/path/to/gpis-scenes` 覆盖路径，用可重复的 `--scene ChessSet` 等参数限制重烘焙范围。它使用已配置的 VS 环境和 Falcor 的 OpenVDB、TBB、Imath、Blosc 依赖。生成器针对这四个场景固定了原始 JSON 中的几何变换、核公式、材质参数和采样范围。修改源 JSON 后需要同步更新 `SourceField.h`、`Bake.cpp` 和相机脚本。

## 采样与近似

- 源场来自 `chess-set-function-space.json`、`coffee-mug-spatial-average.json`、`dragon-function-space.json` 和 `statue-function-space.json`。转换器在世界坐标中反查原始 VDB，遵循线性或二次插值和各自的均值偏移。单轴参数按原始 log(1+p) 曲线求值。振幅表示标准差。
- 棋子保留原始节点范围，场在有效网格外终止。两座雕像先应用原旋转和平移，再按各自的介质包围盒重采样。这样避免存储大量不会进入渲染的空白区域。包围盒取整可能增加不到一个体素的边缘。
- 杯体均值源网格为 225 × 171 × 225，振幅源网格为 81 × 80 × 81。先分别按两份变换求值，再按 0.05 阈值缩放振幅和相关长度。保留覆盖蒸汽的完整介质包围盒。节点间三线性插值会平滑阈值边界。
- Dragon 使用 `dragon.vdb` 中的活动细节和 `dragon-sdf.vdb` 的宽带数据。采样范围包含细节区及周围的宽带，裁掉较远的背景。采样间距处在细网格 0.001 和宽带网格 0.002 之间。
- 每个对象的均值采用 FP16，振幅和相关长度采用 FP32。只沿一个轴变化的参数只存这一轴的节点，另外两轴在读取时广播。咖啡杯保存完整三维参数。每个节点装配后使用相同的三线性插值和空间导数。文件按连续 8 个 Z 切片分块压缩及上传，格式见 `Source/RenderPasses/LatticeGPIS/TabulatedGPISFormat.h`。
- 每个独立介质沿射线生成自己的一维噪声序列。射线在各自的包围盒内求交，返回最近的命中。不同射线之间不共享全局三维随机场。
- GPIS 使用原始相机的针孔近似、原环境贴图、近似方向光与简化地面，漫反射地面使用过滤后的环境光。材质采用 GGX 及近似金属反射率，雕像使用移植的砂岩和锈迹程序颜色。GPIS 通道不追踪 `.pyscene` 中的任意网格和局部光源。明亮小光源在有限样本数下仍有噪声。
