# Tungsten GPIS 场景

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
| `--max-bounces` | 默认最多 20 次路径延续。第 3 次起使用俄罗斯轮盘赌。设为 0 时只保留首段的直接光或未命中的背景。 |
| `--direct-only`、`--primary` | 分别用于只看首碰直接光、只看首碰材质与覆盖率。 |
| `--octree-sigma`、`--no-octree` | 默认用 3σ 八叉树跳过正侧远区。负侧内部仍可能衰减光线。关闭八叉树可检查该截断的影响。 |

输运采用 [Macrofacet Theory §4.2](https://arxiv.org/abs/2603.00280) 的局部独立性近似。方向消光由 [共享统计函数](../../Source/RenderPasses/LatticeGPIS/Macrofacet.slang) 计算，符号和量纲见下方统计引导章节。[体路径追踪器](../../Source/RenderPasses/LatticeGPIS/MacrofacetGPIS.cs.slang) 沿射线对每个相交体素做分段积分，在段内将标准化均值线性化，累积光学厚度至随机阈值 $-\log U$，反演得到散射位置。阴影射线向光源积分，权重为 $\exp(-\tau)$。每次散射后独立采样下一段自由程，不需要构造 GP 噪声格点或求三次多项式的根。

对理想导体，设 $v$ 指向上一个路径顶点，$l$ 指向光源，$h=\mathrm{normalize}(v+l)$。主光相函数含菲涅耳的响应为 $F(v\cdot h)D(h)/(4A)$。后续方向按可见梯度抽样，轴向分量的密度为 $x\phi(x-u)/A$（$x>0$），切向分量保留条件高斯分布。镜面反射后只需把菲涅耳乘入吞吐量。此处的消光与相函数来自连续局部模型，沿程相关性、离散格距、相关长度的空间导数及体素内曲率均会导致它与 Lattice 的结果有差异。当前未接入首碰降噪。

```powershell
python -B Scene/TungstenGPIS/TestMacrofacet.py
python -B Scene/TungstenGPIS/ValidateMacrofacet.py
```

第一个测试比较均匀薄层和正反梯度薄层的解析解。第二个实验在 Dragon 下分别渲染 1、4、16 spp 和独立的高采样参考图。它先检查原 Lattice 参数以及三个低采样检查点的逐像素一致性，再复用此前的 2048 spp 参考图。加 `--fresh` 可强制重算。各 pass 预热后单独测量 GPU 中位耗时，不含累积、加载或读回。两个报告在 `build/TungstenGPIS/macrofacet/DragonGPIS/report.html` 和其子目录 `ggx/report.html`。

### 比较积分和 Delta Tracking

两个模式共享同一组 GPIS 参数、八叉树裁剪、体素内线性化、材质和散射逻辑。首次启用 Delta 时，GPU 从解码后的三线性网格[构建上界](../../Source/RenderPasses/LatticeGPIS/MacrofacetMajorants.cs.slang)。每块覆盖 $4^3$ 个体素，存一个 32 位浮点数，与最小八叉树叶块对齐。每个体素用角点的 $\mu/\sigma$ 范围、边差分以及最小 $\sigma,\ell$ 约束方向消光率。上界缓存在显存中，换相机、随机种子或切回积分时可以复用，重新载入资产时失效。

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

四个场景默认启用 `tabulatedOctree`。每个物体使用独立的静态八叉树。首次启用时，GPU 从现有均值和振幅纹理读取每个 4 × 4 × 4 体素块的全部 5 × 5 × 5 个节点，包含共享边界。CPU 读取压缩后的符号分类，合并相同的叶节点并生成每 16 × 16 × 16 个体素的查询入口。切换视角和累积帧会复用树，改变带宽会重建树。已有 `.gpis` 文件无需重新烘焙。

默认 `tabulatedOctreeSigma=3`。只有块内所有节点都满足 μ > 3σ，或全部满足 μ < −3σ，才会跳过整块。σ 是该节点的局部标准差。这个条件保证插值均值在统计带外，但高斯扰动仍可能产生穿越。减小带宽会增加漏交风险。遇到未判定块或处于条件采样的影响范围时，求交器继续逐格处理。首碰、反弹和阴影射线都使用该逻辑，沿射线的格距、随机序列和三次 Hermite 求交保持原有设置。

八叉树只在内存中构建，磁盘上的 `.gpis` 保留原有的均值、标准差和相关长度网格。GPU 常驻两份 `uint32` 数组。每个物体独立建树，合用两份数组，按物体的入口偏移和三轴尺寸索引。

| 数组 | 每项含义 |
|---|---|
| `octreeNodes` | 0 表示需逐格求交，1 和 2 分别表示可跳过的正区和负区。值 ≥ 3 时，减 3 得到连续八个子节点的首地址。 |
| `octreeEntries` | 每个 16³ 体素区域一个入口。低 5 位存所指节点边长的以 2 为底的对数，高 27 位存节点编码。最多再向下查两层到 4³ 体素块。 |

可以在 Mogwai 的 `Sparse octree` 和 `Octree band (sigma)` 控件中调整，也可以在命令行对照。

```powershell
python -B Scene/DragonGPIS/RenderGPIS.py --width 128 --samples 6 --no-octree --output build/TungstenGPIS/dragon-full.png
python -B Scene/DragonGPIS/RenderGPIS.py --width 128 --samples 6 --octree-sigma 3 --output build/TungstenGPIS/dragon-tree.png
python -B Scene/TungstenGPIS/ValidateOctree.py --width 128 --samples 6 --frames 9
python -B Scene/TungstenGPIS/ValidateOctree.py --scene DragonGPIS --width 128 --samples 6 --frames 9 --lattice-mode 2
```

`ValidateOctree.py` 在指定的格点模式内切换八叉树，对相同相机和随机种子逐帧比较命中遮罩、首碰距离、反照率和光照 RGB。它正序和反序各测一轮，报告 GPIS 通道的 GPU 耗时中位数，排除加载、建树、着色器编译和读回。结果在 `build/TungstenGPIS/octree/*.json`。双层报告同样带有 `-lattice1` 或 `-lattice2` 后缀。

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
