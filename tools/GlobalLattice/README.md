# 三维 Global Lattice 求交原型

本目录的 CPU 验证程序使用局部三维卷积生成全局一致的随机几何，调用相邻 Tungsten 项目中的 `CubicDowncrossing.hpp`。Falcor 的 [FCC Direct 和 FCC Cached](#falcor-中的-fcc) 共用同一套五区样条表。

## 随机场

沿用 [Kim、Entezari、Peters 的 FCC 六方向盒样条](https://www.cise.ufl.edu/research/SurfLab/papers/08vis.pdf) 作为空间重建基。令 `j` 遍历坐标和为偶数的三维整数格，`h` 为笛卡尔坐标单位，因此最近邻距离为 `sqrt(2) h`。每个 realization 用世界格点和种子重放标准正态系数。不同射线的场种子相同，路径采样使用独立随机流。

\[
a_j=A\left(Z_j+b\sum_{k\in N_{12}(j)}Z_k\right),\qquad
F(x)=\mu(x)+\sigma\sum_j a_j M_6(x/h-j).
\]

这里 \(N_{12}(j)\) 是 12 个最近邻，\(A=\sqrt{140/(29+183b+774b^2)}\) 使相位平均噪声方差为 1。由独立高斯系数的线性组合可得有限维高斯分布，具体协方差受相位和方向影响。核与目标 SE 有差异。C++ 中已把振幅合并进节点系数。

`basis.py` 通过六个线段卷积的容积定义和包含排除计算权重。在每个单位立方体的五个四面体上求出分片多项式。反射可处理奇校验立方体。每个开片有 16 个有效样条系数，均为总次数至多三的多项式。噪声跨面保持一阶连续。

`global.hpp` 将三组整数坐标面、四组奇数斜面以及独立均值网格的面按射线距离合并。每个区间的两端值与方向导数精确确定该三次式。均值场体素边界使用单侧梯度。每条射线只保留两个定长、带坐标标签的局部缓存，分别有 64 个样条系数槽和 512 个高斯源槽。缓存碰撞时按键重算，数值结果不依赖缓存状态。内存与场景大小无关，槽数并未针对 GPU 优化。

## 复现

在 Falcor 根目录运行以下命令，依赖 CMake、C++17、Python 和 NumPy。默认使用同一父目录的 `sparse-conv-gpis-tungsten`，可通过 CMake 参数 `-DTUNGSTEN_ROOT=...` 指定位置。

```powershell
$out = "build/GlobalLattice"
cmake -S tools/GlobalLattice -B $out -G "Visual Studio 17 2022" -A x64
cmake --build $out --config Release
& "$out/Release/GlobalLatticeProbe.exe" "$out/pieces.csv" | Set-Content -Encoding Ascii "$out/probe.json"
python -B tools/GlobalLattice/verify.py
python -B tools/GlobalLattice/covariance.py
```

## 本机样例

单位长度与单位振幅，使用解析定义的三线性均值网格，网格间距为 1.31。程序查找区间内第一次正到负穿越。初始负值不计为起点命中。测试含负坐标、正向和反向射线、轴向、穿顶点和接近平行的情况。以下结果均为双精度。

* [求交及计时](../../build/GlobalLattice/probe.json) 使用 13 点滤波，取 b = 0.72，h = 0.68。跨射线同一点的最大值差为 4.0e−15。噪声在相邻区间边界的值差和梯度差范数最高为 3.71e−14。
* [独立求根](../../build/GlobalLattice/roots.json) 使用 NumPy 对 18,590 个正向分段逐段求全部根，与 Tungsten 求根结果比较。262 条射线中 207 条发生下降穿越，命中判定全部一致，最大距离差为 3.48e−10。它验证的是同一离散场的求根，不能代替与目标 GP 的首碰分布比较。
* Core i9-13900HX 单线程，4096 条长度为 12 的合成射线，在首次下降穿越处停止。预热一轮后交替计时五轮取中位数。同一 13 点算法关闭和开启局部复用耗时分别为 1819.98 ms 和 243.80 ms，高斯样本生成次数分别为 24,333,088 和 875,209。计时不含路径着色，与 Xu、ReCache、原一维求交的速度关系尚未测试。

## 核精度

[离散协方差结果](../../build/GlobalLattice/covariance.json) 由确定性系数内积计算。独立验证集采用 1024 个相位和随机方向，距离为 0、0.25、0.5、1、1.5、2、3、4 倍相关长度。协方差 RMSE 以单位方差的 SE 为目标。梯度误差是局部梯度协方差相对目标单位矩阵的 Frobenius 范数的均方根。

| 样条系数构造 | 最近邻距离除以相关长度 | 协方差 RMSE | 梯度协方差误差 |
|---|---:|---:|---:|
| 独立系数 | 1.6405 | 0.06708 | 39.51% |
| 13 点滤波 | 0.9617 | 0.00982 | 16.66% |
| 177 点高斯滤波 | 0.5 | 0.03032 | 13.42% |
| 381 点高斯滤波 | 0.5 | 0.00446 | 3.64% |
| 767 点高斯滤波 | 0.5 | 0.00061 | 3.52% |

最后三组的三维高斯滤波半径分别为 1.5、2、2.5 倍相关长度，表中误差来自 Python 离线评估。各配置的采样尺度和滤波器共同变化。梯度协方差的误差与首碰法线分布的误差是两个不同的指标。

## Falcor 中的 FCC

在 Mogwai 中加载 [Iris 渲染图](../../Scene/CorrelatedLayers/RenderGPIS.py)，选择 `Iris - FCC Direct` 或 `Iris - FCC Cached`。默认高斯滤波。两个图沿用资产反照率、方向光与天空，最多两次 Lambert 散射。原有 Lattice 和 Macrofacet 图使用各自的着色配置。

```python
graph.create_pass("GPIS", "ReCacheGPISPass", dict(
    sdfFile=str(path), fccMode="direct", fccFilter="gaussian",
    marchShared=False, seed=21074351, maxScatters=2, sdfBSDF="lambert",
))
```

| 模式 | 随机场的采样单位 | 系数生成与存储 |
|---|---|---|
| `fccMode="direct"` | 每像素每帧一个场 | 按需求值，保留上一分片的 16 个系数，按坐标复用交集 |
| `fccMode="direct", marchShared=True` | 每帧一个场 | 同样按需求值，用于重放 Cached 的随机场 |
| `fccMode="cached"` | 每帧一个场 | 先运行 FCCGenerate，每个 FCC 节点存一个 FP32 系数，X 轴按奇偶压缩，带两格边界 |
| `fccMode="cached", fccSparse=True` | 每帧一个场 | 按静态带宽及局部尺度分配系数页，块间共享边界数据 |
| `fccMode="off"` | 原有模式 | 默认值，`march3D` 决定使用 ReCache 或 March3D |

每条路径的相机射线、阴影和后续散射始终使用同一场。每帧更新种子，`freezeRealization=True` 时只固定场，保留相机抖动和光照采样。Direct 独立模式冻结后，各像素仍有各自的场。GPU 通过整数坐标、对象编号和场种子生成高斯源，与 CPU 原型的随机位流不同。

设对象原点为 \(o\)，FCC 笛卡尔坐标步长为 \(h\)。GPU 重建

\[
a_j=\sigma(o+hj)\sum_k w_k Z_{j+k},\qquad
F(x)=\mu(x)+\sum_{j\in\mathrm{FCC}}a_j M_6((x-o)/h-j).
\]

标量 `.gpis` 场可以使用恒定或随空间变化的相关长度与振幅。每个对象单独选择尺度。快速变化的参数会受样条平滑影响。当前未支持联合材质网格和织物扩展。

* `fccFilter="gaussian"` 取 \(h=0.5\ell/\sqrt{2}\)，最近邻距离为 \(0.5\ell\)。在半径 \(2\ell\) 内取 381 个格点，权重为 \(0.2417216522\exp[-h^2\|k\|^2/(\ell^2-2h^2/3)]\)。
* `fccFilter="compact"` 采用上文 13 点滤波，\(b=0.72\)，\(h=0.68\ell\)。最近邻距离约为 \(0.962\ell\)。滤波和格距一起改变，不能用这组对照单独归因于滤波半径。

[FCCTraversal.slang](../../Source/RenderPasses/LatticeGPIS/FCCTraversal.slang) 合并三组轴对齐面、四组斜面和三组均值网格面。每段内噪声和三线性均值沿射线的次数都不超过三次。端点值及单侧方向导数确定该段多项式，Bézier 控制点同号时早退，其余段按导数的根分成单调区间，寻找首次下降穿越。在命中点取完整三维解析梯度。FCC 单独控制分段和梯度，不使用 March3D 步长、ReCache 每帧体素筛选或八叉树裁剪。Cached 默认覆盖整个对象包围盒，可选择下述稀疏布局。

### 非平稳 FCC 的二进制尺度

每个物体按已声明的最小、最大相关长度自动选择尺度，常量时保留单层路径。第 \(m\) 层有独立的高斯源，\(\ell_m=2^m\ell_{\min}\)，一直生成到覆盖上界的第一层。每层使用与滤波器相配的格距。令 \(h_0\) 为最细层的笛卡尔步长，\(e_x=(1,0,0)^T\)。

\[
h_m=2^m h_0,\qquad o_m=o+(2^m-1)h_0e_x,\qquad x_{mj}=o_m+h_m j.
\]

在 **节点** \(x_{mj}\) 上读 \(\ell,\sigma\)。记 \(r=\ell_m/\ell(x_{mj})\)，混合权重与系数为

\[
b_m^2=\begin{cases}
 (4r^2-1)/3 & 1/2<r\le1,\\
 (4-r^2)/3 & 1<r<2,\\
 0 & \text{其他}.
\end{cases}
\quad
a_{mj}=\sigma(x_{mj})b_m(x_{mj})\sum_k w_k Z_{m,j+k}.
\]

在同一物理位置有 \(\sum b_m^2=1\) 和 \(\sum b_m^2/\ell_m^2=1/\ell^2\)，分别匹配局部平稳、理想 SE 层的方差和方向导数方差。每个位置至多有两个非零权重。实际重建在各层的不同节点处调制，跨越尺度边界的样条支撑可能涉及更多层。最终协方差还受离散卷积和节点调制影响。

* **Direct** 在最细分片内获得各层三次多项式。由于原点平移，粗层全部轴向和斜向边界都嵌入细层边界。对粗层做仿射坐标变换，累加到同一个三次多项式，再与三线性均值相加求交。最细层保留相邻分片复用。粗层逐层按需求值，零权重节点跳过卷积。
* **Cached** 在 [生成阶段](../../Source/RenderPasses/LatticeGPIS/FCCGenerate.cs.slang) 从粗到细累加。将 M6 的六个生成线段各分成两半，粗节点 \(k\) 对细层的贡献位置为 \(2k+e_x+\sum_{i=1}^6(\epsilon_i-1/2)d_i\)，其中 \(d_i\) 是六个 FCC 方向，\(\epsilon_i\in\{0,1\}\)。每种组合的系数为 \(1/8\)。[细化着色器](../../Source/RenderPasses/LatticeGPIS/FCCRefine.slang) 利用偶和约束，分别从 4 或 5 个父节点读取。稠密模式使用两个交替复用的临时缓冲区，最终仅追踪最细层的一个标量网格。该细化在实数算术下精确，浮点运算次序会使两种模式产生微小差异。
* **稠密缓存的内存** 由全物体的 \(\ell_{\min}\) 决定。缓存和临时缓冲区合计上限为 4 GiB。最细层覆盖整个包围盒，相关长度较大的区域也沿最细分片遍历。若细网格过大，可改用 Direct。两种方法都需要充分的单精度坐标精度。

[非平稳结果与误差](../../build/FCC/Multilevel/index.html) 包含 Iris、Dragon 和 ChessSet。Iris 的 \(d\) 为层间距。X 轴从 \(-0.6\) 到 \(0.6\) 在对数空间平滑过渡，外部是固定的 \(4d\) 和 \(16d\)。均值与振幅沿用原场。Mogwai 加载 [RenderGPIS.py](../../Scene/CorrelatedLayers/RenderGPIS.py) 后选择 `Iris - FCC Cached - Varying 4d to 16d`。可在 UI 中切换到 Direct，建议先降低窗口分辨率。

```powershell
python -B tools/GlobalLattice/verify_multilevel.py
python -B tools/GlobalLattice/verify_covariance.py
$test = @("--ratio","4","--size","128","--lit","--warmup","4","--frames","9","--out","build/FCC/Multilevel")
python -B Scene/CorrelatedLayers/ValidateFCC.py @test --varying --spp 16 --require-close
python -B Scene/CorrelatedLayers/ValidateFCC.py @test --varying --spp 16 --filter compact --require-close
python -B Scene/CorrelatedLayers/ValidateFCC.py @test --varying --spp 256 --cached-only
python -B Scene/CorrelatedLayers/ValidateFCC.py --ratio 4 8 16 --size 128 --lit --warmup 4 --frames 9 --spp 256 --cached-only --out build/FCC/Multilevel
$release = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$release;$env:PATH"
$env:PYTHONPATH = "$release/python"
python -B Scene/DragonGPIS/RenderReCache.py --fcc-mode cached --directional --width 512 --samples 128 --output build/FCC/Multilevel/DragonSun.png
python -B Scene/ChessSet/RenderGPIS.py --renderer recache --fcc-mode cached --width 256 --samples 16 --output build/FCC/Multilevel/ChessSet.png
```

[点值验证](verify_multilevel.py) 对照逐层 M6 体积定义，独立检查细化与解析梯度。[协方差验证](verify_covariance.py) 对 6 组距离各采样 1,024 对域内点，通过离散滤波器的自相关计算协方差，对比单位方差非平稳 SE。该计算假设独立单位高斯源，使用理想线性参数插值，不含 GPU 随机数和纹理量化误差。Iris 这组输入下，381 点和 13 点滤波器的协方差 RMSE 分别为 0.0280 和 0.0392。

### 按局部尺度分配的 FCC Cached

开启 `fccMode="cached", fccSparse=True, fccTileSize=16, band=3.`。场景加载或参数变化时建立一次静态布局。每个 realization 更新已分配页的系数，`freezeRealization=True` 时复用已有值。主光线、阴影和间接光使用同一套层级和系数。

1. **空间裁剪**。[块分类](../../Source/RenderPasses/LatticeGPIS/ReCacheLayout.cpp) 扫描与块 \(T\) 重叠的均值体素角点，计算 \(\min(\mu-B\sigma)\) 和 \(\min(-\mu-B\sigma)\)，\(B=\) `band`。任一最小值严格为正时跳过该块，分别标作外部或内部。起点位于被裁剪的内部时光线被吸收。这里的 \(\sigma\) 是输入网格的振幅。高斯变量有尾部，且调制后的 M6 场标准差可能偏离输入振幅，故裁剪可能改变首碰。
2. **局部层级**。块边长以 \(h_0\) 为单位，默认 16，范围 1 到 256。若每个对象的块数超过 400 万，边长自动翻倍直到满足限制。对于仍在使用第 \(m\) 层的块，计算覆盖 \(T+[-2h_m,2h_m]^3\) 的邻域相关长度下界。包括已裁剪邻块。若下界至少为 \(2\ell_m\)，整个支撑内 \(b_m=0\)，可将该块提升到 \(m+1\) 层，重复直至无法提升。该判定会保留尺度过渡带，与带宽裁剪独立。
3. **系数存储**。[页表](../../Source/RenderPasses/LatticeGPIS/FCCSparseLayout.cpp) 记录每个对象各层的全局系数偏移。每个块标记本层及更粗层的 M6 支撑所需页，共享页只生成一次。每页默认 \(4^3/2=32\) 个 FP32 系数，目录超过 \(2^{24}\) 项时增大页边。保留所有已分配层，用同一缓冲区从粗到细细化。系数和元数据合计限制 4 GiB。目录本身稠密，局部长度均匀或活动区占比过大时可能不节省显存。
4. **射线求交**。外层 DDA 合并同层相邻块，跨层复用场值与左侧符号，越过裁剪区后清空端点状态。内层按当前层的 FCC 分片和原始均值体素分段。相邻活动块共享系数，M6 精确细化保持噪声场值与梯度连续。三线性均值在体素面仍取单侧梯度。

```powershell
python -B tools/GlobalLattice/verify_seams.py
python -B Scene/CorrelatedLayers/ValidateSparseFCC.py --scene Iris --width 128 --spp 16 --band 100000 --tile-size 4 --lit --require-close
python -B Scene/CorrelatedLayers/ValidateSparseFCC.py --scene DragonGPIS --width 256 --spp 16 --band 3 --tile-size 8 --lit
python -B Scene/CorrelatedLayers/ValidateSparseFCC.py --scene ChessSet --width 192 --spp 8 --band 6 --tile-size 8 --lit
```

[接缝测试](verify_seams.py) 以双精度检查分片两侧的解析场值和梯度。[GPU 对照](../../Scene/CorrelatedLayers/ValidateSparseFCC.py) 固定场种子和相机路径，分别统计命中掩码、距离、法线及光照差异。Iris 宽带运行应确认日志中所有块都保留。`--sparse-only` 可单独测试超出稠密预算的场景。GPU 耗时包含每个样本的系数生成与追踪，不含场景加载和静态布局预处理。

下表为关闭逐场裁剪和跨均值体素跳过时的缓存布局对照。

[本机稀疏对照页](../../build/FCC/Sparse/index.html) 和 [计时与误差](../../build/FCC/Sparse/metrics.csv) 采用 381 点高斯滤波、方向光和最多两次散射。RTX 4060 Laptop 上的完整光照 GPU 时间如下，稠密缓存包括临时缓冲，稀疏缓存包括页表与工作列表。

| 场景 | 尺寸与 spp | 块边 / h₀ | 半带宽 | 稠密 → 稀疏 MiB | 稠密 → 稀疏 ms/spp | 主射线命中不一致数 |
|---|---|---:|---|---|---|---|
| Iris | 128×128，16 | 4 | 3σ | 0.133 → 0.100 | 3.45 → 2.55 | 0 / 262144 |
| DragonGPIS | 256×128，16 | 8 | 3σ | 5.30 → 1.16 | 39.82 → 19.26 | 0 / 524288 |
| ChessSet | 192×96，8 | 8 | 3σ | 563.06 → 65.82 | 497.88 → 85.04 | 33 / 147456 |
| ChessSet | 192×96，8 | 8 | 6σ | 563.06 → 93.02 | 515.61 → 149.89 | 0 / 147456 |

Dragon 和 ChessSet 的光照都超出逐样本严格容差。Dragon 在 3σ 和全块模式下，线性 RGB 分量差超过 10⁻⁴ 的路径数都为 6070。ChessSet 的 3σ 裁剪会漏掉少量影响很大的高亮路径。将半带宽改到 6σ 后，累积图经过 x/(1+x) 映射的最大分量差从 0.928 降至 0.037。该统计仅适用于本批种子和相机。

CoffeeMug 的稠密分配超过 4 GiB。3σ、块边 16 时，稀疏缓存占 1681 MiB，96×128 下光照耗时约 1672 ms/spp，其中建场约 1647 ms。大场每批最多生成 2²⁴ 个系数，分批提交到 GPU。

### 逐场裁剪与跨均值体素跳过

仅作用于 `fccMode="cached", fccSparse=True`。`fccRealizationCull` 和 `fccAdaptive` 默认皆为真。关闭两者可恢复只按静态带宽和局部层级遍历的路径。两个选项共用子块划分和场景加载期的均值统计。子块只控制遍历，不修改系数、格距、相关长度或随机种子。冻结随机场时同时复用标记。

**空间范围**。每个物体从每块一格开始，按 2 的幂均匀细分，目标宽度不超过 12 个均值格。每轴最多分 32 格，每物体最多 \(2^{23}\) 个标记。子块映射稠密，只有静态带内的块需要保存局部统计。[预处理](../../Source/RenderPasses/LatticeGPIS/ReCacheSetup.cs.slang) 收集与子块 \(V\) 重叠的均值体素的全部角点，记其最小值与最大值为 \(\mu^-_V,\mu^+_V\)。令 \(D_i\) 为沿轴 \(i\) 的最大绝对边差，\(h_\mu\) 为均值格距。由于三线性场各偏导是对应平行边差除以格距的凸组合，

\[
L_{\mu,V}=\frac{\sqrt{D_x^2+D_y^2+D_z^2}}{h_\mu}
\quad\Longrightarrow\quad
|\partial_t\mu(o+td)|\le L_{\mu,V},\qquad \|d\|=1.
\]

**逐场裁剪**。在 [FCCFlags](../../Source/RenderPasses/LatticeGPIS/FCCFlags.cs.slang) 中，令 \(c_j\) 为当前层已合并所有粗层贡献的实际缓存系数。取覆盖 \(V\) 的所有格点模板的并集 \(J(V)\)，它包含反射分片及跨块支撑。记 \(c^-_V,c^+_V\) 为这组系数的极值。由于 M6 非负且权重和为一，

\[
\mu^-_V+c^-_V\ \le\ F(x)\ \le\ \mu^+_V+c^+_V,\qquad x\in V.
\]

仅在整个范围严格同号、并留出浮点余量时剔除，内部与外部分别标记。仅检查八个空间角点的噪声值无法给出这一保证。若子块宽度超过当前层 16 个轴向格距，保留该子块以限制筛选开销。

**自适应跳过**。相邻活动子块处于同一层时合并遍历，取它们的最大 \(L_{\mu,V}\)。在当前 FCC 四面体内，射线上的噪声 \(g(t)\) 为三次式。设这一段为 \([a,b]\)，其一阶导数曲线 \(g'(t)\) 的三个 Bézier 控制值为

\[
q_0=g'(a),\qquad q_2=g'(b),\qquad
q_1=\frac{3(g(b)-g(a))}{b-a}-q_0-q_2.
\]

三个二次 Bernstein 基函数在单位区间上的积分均为 \(1/3\)，代入 \(g(b)-g(a)=\int_a^b g'(s)\,ds\) 即得中间控制值。由凸包性质，\(L_g=\max_i|q_i|\) 是整段方向导数的上界。对已有左端点值 \(F(t)\)，可跳距离满足

\[
0<d\le b-t,\qquad (L_\mu+L_g)d<|F(t)|.
\]

[遍历器](../../Source/RenderPasses/LatticeGPIS/FCCTraversal.slang) 为数值误差预留距离，只跳到满足条件的均值体素面或当前 FCC 分片末端。保留最后一段原有的单侧均值求值顺序。端点异号或恰好为零时撤销本次跳过，余下分片逐段求交。不强制最小步长，也不跨过噪声多项式的有效区间。该推导针对离散 M6 场的实数运算。静态 3σ 裁剪仍有统计误差，浮点实现依赖数值保护和逐射线复测。

[四组消融实验](../../Scene/CorrelatedLayers/ValidateFCCSkipping.py) 以相同的静态带宽和分块比较，测试方法见[运行说明](../../Scene/CorrelatedLayers/README.md#稀疏-fcc-逐场裁剪与自适应跳过)。

### 逐 realization 缓存三次多项式

`fccPieceCache` 只处理稀疏 FCC Cached 的实际追踪层。CPU 按物体、层级与笛卡尔格坐标构建目录。每个立方体由五个四面体组成，相邻块引用相同的立方体记录。GPU 在各层卷积与粗到细合并完成后执行 [FCCPieces](../../Source/RenderPasses/LatticeGPIS/FCCPieces.cs.slang)，供同一 realization 的所有相机、反弹和阴影射线复用。

设 \(w\in\mathbb R^{16}\) 为当前四面体的格点系数，\(A_r\) 为 [M6 样条表](../../Source/RenderPasses/LatticeGPIS/FCCBasis.slang) 对区域 \(r\) 的变换矩阵，\(p=A_rw\)。三次式共有 20 个单项式，以从零开始的数组下标记，

\[
 p_{14}=0,\quad p_{15}=-p_{12},\quad p_{17}=-p_8,\quad p_{18}=-p_6.
\]

因此每片可保留 16 个 FP32 数，每个立方体的多项式为 \(5\times64=320\) 字节。查表后仍以原来的局部坐标、反射方向与尺度求值。单独储存中间系数可能改变编译器的浮点融合，掠射命中及后续路径需要逐样本检查。冻结 realization 时只在第一次生成缓存。切换这些选项会重置布局。

### 四面体 Bernstein 范围与两级 DDA

若同时启用 `fccPieceBounds`、多项式缓存和逐场裁剪，预计算时使用四面体的重心坐标 \(\lambda_0,\ldots,\lambda_3\)，其中 \(\lambda_i\ge0\)，\(\sum_i\lambda_i=1\)。将三次噪声多项式写成

\[
 G_r(\lambda)=\sum_{|\alpha|=3}b_{r,\alpha}
 \frac{3!}{\alpha_0!\cdots\alpha_3!}\prod_{i=0}^3\lambda_i^{\alpha_i}.
\]

这里 \(\alpha\) 是四维非负整数多重指标。将各单项式以 \((\sum_i\lambda_i)^{3-\deg}\) 补至三次，再按多项式系数收集即可得到 20 个控制值。基函数非负且和为一，因此最小与最大控制值封闭整片的噪声值。将同一立方体的五片合并，存储一个 FP32 范围。对细格 \(V\) 汇总覆盖它的立方体范围为 \([g^-,g^+]\)。若

\[
 \mu^-_V+g^->\varepsilon\quad \text{或}\quad \mu^+_V+g^+<-\varepsilon,
\]

整格分别处于正侧或负侧。[分类着色器](../../Source/RenderPasses/LatticeGPIS/FCCFlags.cs.slang) 先试原来的格点包络，对仍未排除且每轴至多覆盖两个立方体的细格再做此测试。裕量包含浮点舍入和边界位置误差。局部坐标下的偏导由控制值一阶差分给出，参考四面体每个轴向的偏导绝对值至多为控制范围宽度的三倍。缺失目录项时保留原判断。该界针对已生成的 M6 场，原有 3σ 空间裁剪的概率误差仍然存在。

`fccHierarchy` 在逐场分类时对齐聚合 \(4^3\) 个同号细格，复用每个子格原有的标签。射线跨过这些空块后回到细网格，保留与原遍历相同的并列面处理以及出生在负内部时的吸收行为。细格划分每轴少于 4 的物体使用原遍历。多项式缓存包含目录、工作列表、可选范围及多项式，预算上限为 256 MiB，目录最多 \(2^{24}\) 项。超过限制时仍可使用两级遍历和原格点卷积系数。

单独复核 [Bernstein 控制表](piece_bounds.py) 可执行以下命令，生成器用整数运算验证重心插值和全部控制权重。GPU 六组对照及冻结重放使用 [ValidateFCCTraceCache.py](../../Scene/CorrelatedLayers/ValidateFCCTraceCache.py)，[运行说明](../../Scene/CorrelatedLayers/README.md#fcc-追踪缓存与两级遍历)。

```powershell
python -B tools/GlobalLattice/piece_bounds.py Source/RenderPasses/LatticeGPIS/FCCPieceBounds.slang
python -B Scene/CorrelatedLayers/ValidateFCCTraceCache.py --width 1024 --spp 4 --require-close
python -B Scene/CorrelatedLayers/ValidateFCCTraceCache.py --scene Iris --freeze --modes baseline all --require-close
```

### 恒定相关长度 GPU 验证

在仓库根目录执行。第一步生成的 Slang 表已随源代码提供，只在更改样条时需要重新生成。

```powershell
python -B tools/GlobalLattice/basis.py Source/RenderPasses/LatticeGPIS/FCCBasis.slang
./tools/.packman/cmake/bin/cmake.exe --build build/windows-vs2022 --config Release --target LatticeGPISPass
python -B tools/GlobalLattice/verify_gpu.py
python -B Scene/CorrelatedLayers/RenderGPIS.py
$common = @("--ratio","8","16","32","--size","192","--lit","--out","build/FCC/Iris")
python -B Scene/CorrelatedLayers/ValidateFCC.py @common --spp 16 --warmup 6 --frames 13 --filter gaussian --require-exact
python -B Scene/CorrelatedLayers/ValidateFCC.py @common --spp 16 --warmup 6 --frames 13 --filter compact --require-exact
python -B Scene/CorrelatedLayers/ValidateFCC.py @common --spp 256 --warmup 4 --frames 8 --cached-only
```

[本机 Iris 对照页](../../build/FCC/Iris/index.html) 和 [数据表](../../build/FCC/Iris/metrics.csv) 使用 RTX 4060 Laptop、D3D12。192 × 192 下，两个滤波器的三组相关长度分别对照 16 spp 的共享 Direct 与 Cached。共 3,538,944 个主射线样本，以及同样数量的光照样本，本机逐样本相同。精确重放检查依赖浮点编译行为，报告同时给出距离、法线与 RGB 的误差。独立 Direct 与 Cached 的收敛比较应计入帧内像素相关性。两者重放一致并不能证明离散 FCC 核与目标 SE 核相等。
