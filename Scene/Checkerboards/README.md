# Checkerboards

根据 Vicini 等人 2021 年论文 [A Non-Exponential Transmittance Model for Volumetric Scene Representations](https://dvicini.github.io/non-exponential-representation/) 的图 11 重新构建的 Falcor 网格场景。棋盘位置、相机、光照和像素滤波宽度由图中视图估计。本目录包含网格、路径追踪参考和独立的 Lattice GPIS 透射率拟合实验。论文中的非指数体积优化没有在此实现。

## 打开场景

在 Falcor 中加载 [Checkerboards.pyscene](Checkerboards.pyscene)，使用正方形视口。也可以在 Mogwai 中运行 [RenderPT.py](RenderPT.py) 加载场景和 PathTracer 渲染图。

| 部件 | 布局 | 三角形 |
| --- | --- | ---: |
| 红板 | 5×5 中的 13 个实格，最下排在地面处截掉半格 | 26 |
| 绿板 | 11×11 中的 61 个实格，底边高于地面 0.10 个场景单位 | 122 |
| 地面 | 独立的浅色漫反射平面，格纹来自红板投影 | 2 |

两板竖直，夹角约 81°。相机垂直视场角为 45°。方向光平行于绿板，白色环境光来自项目中的 `Scene/EnvMap/White.exr`。

[Checkerboards.obj](Checkerboards.obj) 只包含两块棋盘。实格是双面不透明薄片，空格没有三角形。反照率取自 [Albedo.png](Albedo.png) 的左右两块纯色区域。做可见性拟合时只读取这个 OBJ 即可。它是开放网格，依赖封闭内外符号的 SDF 烘焙需要额外处理。

## 生成参考图

在仓库根目录使用与 Falcor Release 构建匹配的 Python 和 NumPy。脚本自动查找 `build/windows-vs2022/bin/Release`，使用 D3D12 无窗口渲染。OBJ 和纹理已附带，只有修改格子或颜色时才需要重新运行生成器。

```powershell
python -B Scene/Checkerboards/Generate.py
python -B Scene/Checkerboards/RenderPT.py --size 1024 --samples 1024
python -B Scene/Checkerboards/RenderPT.py --low-res --samples 1024
```

输出默认在 `build/Checkerboards/`，可用 `--output` 更改。PNG 先将线性亮度裁剪到 [0, 1] 再进行 sRGB 编码，计算图像误差请读取未裁剪的线性 RGB 数组 `.npy`。

- `pt-1024-1024spp.png` 是完整场景参考，使用像素内分层采样和均匀权重。
- `--low-res` 分别在 16×16 和 64×64 上直接追踪，向四周各扩一像素供滤波使用。每个子像素样本按实际抖动位置参与高斯重建，标准差约 0.435 像素，每轴截断在 ±1.5 像素。原尺寸图文件名带 `-gaussian`，并排放大图为 `comparison-1024spp.png`，左侧 16×16，右侧 64×64。
- 两份 `-gaussian.npz` 用同一组射线和滤波权重记录三个互斥事件。`red` 和 `green` 是首碰对应棋盘的概率，`transmittance` 是未击中任何棋盘的概率，包含最终命中地面或环境的射线。三项逐像素之和为 1。

## 对照图 11

从论文 PDF 第 13 页提取 Checkerboards 行的两张 Reference 图，在每个放大像素的中心取色。将本场景的线性参考图裁剪并编码到相同的 sRGB 范围，在所有像素和通道上计算平均绝对误差。下表采用 0 到 255 的色阶。相机和光照等参数使用这些视图做过校准，误差只反映画面复现程度。靠近地面的棋盘格仍比原图暗。

| 分辨率 | 采样数 | 平均绝对误差 | 首碰红板、首碰绿板、穿过两板的概率均超过 5% 的像素 |
| --- | ---: | ---: | ---: |
| 16×16 | 1024 spp | 1.82 | 61 / 256 |
| 64×64 | 1024 spp | 1.99 | 195 / 4096 |

## 拟合 Lattice GPIS

在仓库根目录运行以下命令。烘焙使用 NumPy、SciPy 和 CUDA 版 PyTorch，首次发布 VDB 时会用本项目的 VS 2022 和 OpenVDB 依赖编译 [WriteField.cpp](WriteField.cpp)。渲染仍走原有的 Falcor LatticeGPISPass。

```powershell
python -B Scene/Checkerboards/BakeGPIS.py
python -B Scene/Checkerboards/RenderPT.py --gpis-reference
python -B Scene/Checkerboards/RenderGPIS.py
python -B Scene/Checkerboards/RenderGPIS.py --variant refined --preview 512 --samples 256
python -B Scene/Checkerboards/CompareGPIS.py
```

打开 `build/Checkerboards/gpis/report.html` 查看结果。Mogwai 运行 [RenderGPIS.py](RenderGPIS.py) 默认加载 64 档的 `refined.vdb`。用正方形视口查看。相机、太阳和棋盘一起绕 Y 轴旋转，使地面与 GPIS 的轴对齐方形接收平面重合。地面独立求交，不参与棋盘烘焙。

### 监督信号和模型

1. [BakeGPIS.py](BakeGPIS.py) 复用生成 OBJ 的四边形和颜色。棋盘包围盒最长边划分为 16 或 64 格，记格宽为 h。每侧再补三格空气，实际存储的节点为 23³ 或 71³。将表面积以三线性权重分配给节点，按双面薄片平均投影面积初始化均值。设节点面积为 A，则以标准正态密度和分布函数求解 φ(μ/σ) / Φ(μ/σ) = √(2π) ℓ A / (2h³)。活跃节点初始 σ = 0.24h，固定 ℓ = 0.32h，格距 Δ = 0.5ℓ。均值和振幅随位置变化，相关长度在每档内保持常量。
2. 每个活跃节点附近随机选取中心点和球面均匀方向，生成长 8h 的线段。对两侧各 4h 分别计算真实棋盘几何的双面相交标记，再合并得到整段透射率标签。每个节点留出一条射线验证。相机图像不参与训练。
3. [第一阶段](../isBayCedar/FitVisibility.py) 优化节点均值和对数振幅。前半、后半和整段的透射率平方误差权重为 0.25、0.25、0.50。[第二阶段](RefineGPIS.py) 从第一阶段的场继续优化六轮，将权重改为 0.05、0.05、0.90，并以第一阶段为中心约束参数变化。两阶段之间同时有训练步数和约束的变化。训练用一维有限格点噪声和离散极小值近似，渲染用现有沿线三次多项式求交。
4. 材质按体素八个节点的红绿表面积比例混合线性反照率，全程固定。没有拟合残差梯度与颜色耦合。因而首碰颜色权重只能近似区分同一体素内的红、绿薄片。

### 结果文件

每档的 `prior.vdb`、`fit.vdb` 和 `refined.vdb` 分别对应面积初始化、第一阶段和第二阶段。默认评估采用 1024 spp，网格 PT 和 GPIS 均使用可分离帐篷滤波，独立于前面的高斯滤波参考。每个方法的 `.npy` 为线性 RGB，`-first.npy` 三个通道依次为首碰红板权重、首碰绿板权重和未击中棋盘的概率。GPIS 由同一条路径的首碰材质和命中标记恢复这些权重，地面命中算作穿过棋盘。

## 用 Macrofacet 渲染同一个 GPIS

完成上述拟合和参考渲染后，在 Mogwai 中打开 [RenderMacrofacet.py](RenderMacrofacet.py) 可查看 64 档的结果。批量比较使用以下命令。

```powershell
cmake --build build/windows-vs2022 --config Release --target LatticeGPISPass --parallel 6
python -B Scene/Checkerboards/RenderGPIS.py --renderer macrofacet
python -B Scene/Checkerboards/RenderGPIS.py --renderer macrofacet --variant refined --macro-steps 32
python -B Scene/Checkerboards/RenderGPIS.py --renderer macrofacet --variant refined --preview 512 --samples 256
python -B Scene/Checkerboards/CompareMacrofacet.py
```

结果保存在 `build/Checkerboards/gpis/macrofacet/report.html`。低分辨率图使用 1024 spp。两种方法共用相机、方向光、地面、白色环境光和体素平均反照率。两档 VDB 都来自上述 Lattice 可见性拟合，没有针对 Macrofacet 重新优化。

MacrofacetGPISPass 的 VDB 路径使用带体素材质的 `mean_L1`、`sigma_L1` 和 `ell_L1`，采用 `tracking="integral"` 和 `phase="lambert"`。它沿射线积分局部方向消光率，按光学厚度采样首碰，再从局部可见法线分布抽取法线用于直接光和后续反弹。每个体素内的射线段默认划分成 16 个等长子段，使用中点消光率。将分段数加倍可检查积分精度。原有 `.gpis` 场景仍然支持积分和 delta tracking。

## 跨层联合透射率与带符号共享分量

[RenderGPIS.py](RenderGPIS.py) 的批量渲染默认对每份 VDB 分别运行 Lattice 和 Macrofacet。加 `--renderer lattice` 或 `--renderer macrofacet` 可以单独复查一路。完成上面的构建、原拟合和 PT 参考后，运行以下命令。

```powershell
python -B Scene/Checkerboards/FitJoint.py
python -B Scene/Checkerboards/BakeGPIS.py --stage publish --variant joint signed
python -B Scene/Checkerboards/RenderGPIS.py --variant refined joint signed
python -B Scene/Checkerboards/RenderGPIS.py --variant refined joint signed --profile 32
python -B Scene/Checkerboards/CheckSignedLayers.py
python -B Scene/Checkerboards/DecomposeJoint.py
python -B Scene/Checkerboards/CheckJointPrecision.py
python -B Scene/Checkerboards/CompareJoint.py
```

打开 `build/Checkerboards/gpis/joint-comparison/report.html`。切换场或修改训练参数后应重新生成相应的测试文件。报告会读取已存在的计时、两层对照、相关性分解和高采样数数据。

| 场 | 训练方式 | 变化的节点参数 |
|---|---|---|
| A · `refined` | 原先的 8h 局部线段 | μ，σ |
| B · `joint` | 从 A 继续训练跨板射线束 | μ，σ |
| C · `signed` | 从 A 继续训练同一批射线束 | μ，σ，混合角 φ |

### 联合监督

在两块棋盘的外框内均匀选点，包括孔洞，取连线的随机正向或反向，要求与两个面法线的夹角余弦绝对值都不小于 0.35。每束使用半宽 0.6h 到 2h 的横向帐篷分布，每条子射线按与两个无限平面的交点中点分为前后两段。即使前段被遮挡也测试后段。在 16 和 64 档分别使用 12,288 和 32,768 束，每束 8 条训练子射线，两段分别长 20h 或 56h。保留 512 束选轮次，另用 1,024 束做测试。相机图像不用于训练。

记前段、后段、整段的通过概率为 T₁、T₂、T₁₂。使用同一条子射线及同一次随机几何计算三个概率，先在束内平均，再匹配四种状态的概率向量

\[
p=(T_{12},\ T_1-T_{12},\ T_2-T_{12},\ 1-T_1-T_2+T_{12}).
\]

训练使用独立对偶样本对之间的交叉乘积估计平方损失，并约束 μ、log σ 相对 A 的改变量及 φ 的大小。B 和 C 使用相同的优化步数和采样种子。A 到 B 同时改变了射线分布、目标和训练量。B 到 C 用于检验增加共享变量和可训练混合角的效果。

### 渲染与验证

方案 C 在 `mean_L1` 标记 `gpis.signedPhaseVersion=1`，新增节点网格 `phase_L1`，以弧度存储 φ。训练限制 |φ| ≤ 1.32。保留 ℓ = 0.32h、Δ = 0.5ℓ、固定的体素平均反照率。对一条射线设 G 为原来的单位方差局部格点噪声，Z 为独立的标准正态变量，整段共享。实际场为

\[
F(s)=\mu(s)+\sigma(s)\,[\cos\phi(s)\,G(s)+\sin\phi(s)\,Z].
\]

Lattice 在端点合成场值和导数，每段仍用一个三次 Hermite 多项式求交。反弹时联合约束局部系数与共享变量。每次飞行独立构造沿线 GP，没有跨射线共享的三维 realization。Macrofacet 读取同一混合角，按照连续核近似使用局部梯度协方差

\[
\mathrm{Cov}(\nabla F\mid F=0)=\sigma^2
\left(\frac{\cos^2\phi}{\ell^2}I+\nabla\phi\nabla\phi^\top\right).
\]

它据此更新方向消光率和可见法线分布，并沿射线积分局部消光率。两种渲染器均使用同一份拟合结果，Macrofacet 未单独优化。训练和独立射线束测试采用 0.08h 离散极小值近似，Macrofacet 测试代理以 0.02h 的差分步长积分。报告另列 Falcor 的实际渲染误差。

- [CheckSignedLayers.py](CheckSignedLayers.py) 构造两张间隔 8h 的窄薄层。仅改变后一层的符号，比较局部统计相同的两种场。该对照的系数手动指定。
- [DecomposeJoint.py](DecomposeJoint.py) 在分隔点处于空气中的测试束上，将总协方差拆成子射线间的空间项与固定子射线上的随机项。对每条子射线用两段边际乘积替换联合概率，测量移除随机项引起的误差变化。
- [CheckJointPrecision.py](CheckJointPrecision.py) 另用八批、每批 1,024 spp 复测 B 和 C。透射率以网格逐子射线求交为参考，RGB 用原网格 PT。计时独立使用 256²、1 spp 的 GPU pass 中位数。

## 小夹角交叉棋盘

运行以下命令可复现两种排布的网格 PT、Lattice 和 Macrofacet 对照，原 Checkerboards 场景保持不变。

```powershell
python -B Scene/Checkerboards/Crossed.py --angle 10 --grid 16 32 --size 16 64 --samples 1024
```

也可用 `--stage` 按 `scene`、`bake`、`reference`、`render`、`report` 的顺序单独执行。夹角须大于 0° 且小于 90°。默认结果位于 `build/Checkerboards/crossed10/report.html`，两份可单独加载的场景位于同目录下的 `aligned/Crossed.pyscene` 和 `complement/Crossed.pyscene`。

两板边长均为 2，各有 32 × 32 格。相对于角平分面各旋转 5°，沿各自切向偏移半格，使竖直交线穿过一列棋格的中心。对齐组两板实格的行列编号之和均为偶数，互补组只反转绿板奇偶性。两板在图像左右交换遮挡顺序。棋格边长 0.0625，分别是 16³ 和 32³ 有效网格的半个和一个体素宽度。

小夹角下，独立连接两板上的随机点容易产生掠射。这里在随机一块板的完整外框上采样锚点，再随机采样方向，限制与两板法线点积的绝对值均至少为 0.35。即使子射线从另一板的边缘穿出也保留。B、C 继续使用上面的四状态目标、ℓ = 0.32h 和 Δ = 0.5ℓ。每个拟合场同时交给 Lattice 和 Macrofacet 渲染。

报告分别统计两板共同投影、交线附近和两侧的透射率。交线附近固定为角平分面上距交线不超过 0.125 的区域，便于跨分辨率比较。沿角平分面法线，两板在横向位置 x 的间距为 2|x| tan(夹角 / 2)。10° 时这一区域的间距最多约 0.0219。两段射线的分隔点可能仍在随机几何内部，解读分段协方差时应结合整段透射率。

## 一个体素内的互补遮挡

交叉棋盘的角平分面与深度方向的体素面重合。要隔离单格的表示能力，另取一条固定轴向射线，在同一个单位体素中指定两个目标位置 0.325 和 0.675。按以下顺序复现，报告写入 `build/Checkerboards/single-cell/report.html`。

```powershell
python -B Scene/Checkerboards/BoundSingleCell.py
python -B Scene/Checkerboards/FitSingleCell.py
python -B Scene/Checkerboards/CheckSingleCell.py
python -B Scene/Checkerboards/CompareSingleCell.py
```

1. [数学下界](BoundSingleCell.md)适用于归一化格点卷积的全正事件。轴向射线在中点分段，两段共享中点。两段都以 50% 概率透过时，当前角度和相关长度约束下的可见性协方差大于 0.0148。
2. [参数搜索](FitSingleCell.py)分别拟合四状态，以及在两段透射率接近 0.5 时尽量降低协方差。训练只使用两段的通过状态。独立测试同时记录分段边界的占据率。
3. [GPU 验证](SingleCell.cs.slang)调用 Falcor 的格点噪声、三次 Hermite 下穿求交及 Macrofacet 消光函数。入口在实体内的半段计为阻挡。Macrofacet 只积分局部消光，两者在段首有占据时的边际不等价。
4. 两层位置已知的对照使用单个连续 GP，额外提供体素内部的均值、振幅和混合角剖面。令每层的中心为 cᵢ、半宽为 r，取 vᵢ = max(0, 1 − |s − cᵢ|/r)，bᵢ = vᵢ²(3 − 2vᵢ)。令 μ = 1 − b₁ − b₂，σ = 0.1(b₁ + b₂)。独立设置两个支撑区的混合角，在中间空气区平滑连接。极限情形 φ = ±π/2 给出 F = μ + 0.1(b₁ − b₂)Z。其协方差为单个函数的外积，半正定，两个半段的通过事件分别为 Z > 0 和 Z < 0。此时可见性协方差恰为 −0.25。各层边界和中心作为额外分段点，格距和随机系数保持不变。此剖面只用于测试，现有烘焙器未增加体素内参数。
