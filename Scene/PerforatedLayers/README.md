# 双层穿孔板的条件可见性

原始 `PerforatedLayers.obj` 的前板有四个矩形孔，后板实心。`RenderGPIS.py` 的默认细层振幅 σ 为 0.002，相关长度 ℓ 为 0.045。两板厚度均为 2/9，中心间距 d 为 0.7。原来的网格、材质和 VDB 烘焙流程保持不变。

## 从三角形网格拟合双尺度 ACF

`ValidateMultiscaleACF.py` 从原始 OBJ 直接烘焙一份含精细场和粗场的 VDB。原始后板为实心，额外的对齐孔版本把前板复制到后板位置，保留后板的纹理颜色。两层始终在同一个场里。精细场、粗均值和单尺度、双尺度两种过滤结果共用相机采样。单尺度与双尺度读取同一个粗场，只有渲染开关不同。该测试独立于后文预先构造的 `.gpis` 孔壁剖面实验。

在仓库根目录执行以下命令。

```powershell
./tools/.packman/cmake/bin/cmake.exe --build build/windows-vs2022 --config Release --target LatticeGPISPass MeshSDFBake FalcorTest
./build/windows-vs2022/bin/Release/FalcorTest.exe -s 'Mesh.*Tests.cpp'
$release = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$release;$env:PATH"
$env:PYTHONPATH = "$release/python"
python -B Scene/PerforatedLayers/ValidateMultiscaleACF.py --size 64 --samples 512 --fine 129 --coarse 17 --rear both
python -B Scene/PerforatedLayers/ValidateMultiscaleACF.py --size 18 --samples 1024 --fine 129 --coarse 17 --rear aligned --output build/PerforatedLayers/multiscale-acf/matched
```

输出在 `build/PerforatedLayers/multiscale-acf/` 和其 `matched/` 子目录中。打开 `report.html` 查看首碰反照率、首碰后板概率和穿过两板的概率。参考图使用精细 SDF 和指定的 GP 先验。测量区域选取投影到 z = 0 时像素中心横纵坐标均在 ±0.85 内的像素，每个分辨率的边界像素覆盖不同。图像指标应在同一分辨率内比较。`metrics.json` 中另有减去采样噪声偏差的分批估计和标准误。

### 固定双板几何场的跨格距实验

在上述 Release 环境中运行。输入为已有的对齐双板资产 `build/PerforatedLayers/visibility-fit/Joint.vdb` 和 `build/PerforatedLayers/volume-acf/fft64.vdb`，可用 `--joint` 和 `--fft` 指定路径。这两份单尺度资产需含相同的细层、粗层精度矩阵和格距元数据。此实验不会重新拟合它们。普通的双尺度 ACF 烘焙产物不能直接作为这两份输入。

```powershell
python -B Scene/PerforatedLayers/ValidateSpacing.py
python -B Scene/PerforatedLayers/ValidateSpacing.py --check-drift
python -B Scene/PerforatedLayers/AnalyzeSpacing.py
```

- `SpacingVariants.cpp` 从粗层对角精度矩阵计算 ℓmin = 1 / √max Qᵢᵢ，另外保留文件中较保守的 `gpis.minEll` 下界。临时 VDB 副本只改动 `sdf` 的两个格距元数据。原生网格加载器按文件下界乘 `gpis.latticeSpacingInEll` 确定世界格距。实验同时包含拟合代理使用的世界格距 0.012。
- 精细参考固定为原始细场和原始格距。每个测试格距都用联合拟合场和 FFT 初始场分别渲染。三类首碰事件按前板、后板和穿过两板统计，法线倾角是命中点上 arccos |n_z| 的均值。相同种子配对相机抖动，改变格距后随机场实现也会改变。
- 输出目录是 `build/PerforatedLayers/spacing-generalization`。`report.html` 可离线打开。`run.json` 记录输入哈希和格距，`timing.json` 保留两轮计时，`metrics.json` 保留逐视角误差及 8 批配对估计。`--check-drift` 另用独立的种子区间和 2048 spp 测试关键档位，结果写至 `drift.json`。采集中断后保持代码、相机和硬件不变，可加 `--resume` 复用已经计时的视角。

### 烘焙与加载

- Python 使用 `falcor.bake_mesh_sdf(mesh, output, 129, fit_lod=True, coarse_resolution=17, moment_fit="surface", multiscale_acf=True)`。命令行使用 `MeshSDFBake.exe mesh.obj output.vdb -r 129 --fit-lod --coarse-resolution 17 --moment-fit surface --multiscale-acf`。材质选项与原来一致。`gradient` 使用体内残差振幅，`surface` 使用表面样本振幅，二者都先拟合表面梯度协方差。
- `falcor.read_mesh_acf_stats(output)` 读取 `mean_L1` 的拟合统计。每个粗节点新增 `acf_split_L1` 中一个 float。加载后复用 GPU 方向精度矩阵记录中的空闲分量。
- 在 `LatticeGPISPass` 中选择 `sdfLOD="filtered"` 并开启 `sdfDirectionalKernel`。包含拟合数据时默认使用双尺度，取消勾选 **Multiscale ACF** 或设置 `multiscaleACF=False` 可切回单尺度。旧文件和未启用多尺度的烘焙维持原有逻辑。该开关与 `.gpis` 的 `latticeMode` 分开。

### 模型和验证范围

固定粗均值、振幅 σ 和方向精度矩阵 Q。对位移 h，令 \(t=\mathbf h^\top Q\mathbf h/2\)。在单个局部平稳窗口内拟合归一化相关函数

\[
\rho_\beta(\mathbf h) =
\tfrac{2}{7}\exp[-(1+2.5\beta)t] +
\tfrac{5}{7}\exp[-(1-\beta)t].
\]

两项方差占比固定。在 β 为零时与单尺度核同分布。两项精度的方差加权平均为 Q，连续核在固定局部参数下保持场值方差 σ² 和梯度协方差 σ²Q。空间插值引入的参数导数、有限格距和核截断会造成实际统计偏差。这族核只能使同一 Q 下的有限距离相关性上升或维持原值，无法拟合负相关。

每个有效节点使用至多 9³ 个细网格点，在 3 个轴向和 6 个面对角方向测量细 SDF 与粗三线性均值的残差。以细网格步长为单位，采样间隔取粗细体素宽度比的四分之一并四舍五入，至少为 1。各位移的重叠点对分别中心化，两端方差和协方差都加上独立细 GP 先验。用 1、2、4 步的归一化相关性按点对数加权，在 [0, 0.84] 中以 0.02 为步长搜索 β，超过 0.84 后用 0.005，默认上限为 0.99。搜索只取上限以内的候选值，并始终包含上限本身。观测不足或 MSE 改善不超过 10⁻⁶ 时保留 β = 0。第 3 步只用于验证距离插值，数据仍来自同一个局部窗口。

渲染时使用两组独立沿线系数，共用 Δ = 0.5 × 保守最短相关长度和 3 倍各自相关长度的支撑范围。两路端点场值和导数相加后每段只生成一个三次 Hermite 多项式。反射射线对两路之和施加一次联合条件约束。每路增量缓存最多 32 对高斯系数，更宽的支撑范围会回退到完整求和。

在 129³ → 17³ 的设置下，轴向最大训练距离为 0.13，而板中心间距为 0.7。局部 ACF 误差下降不保证跨板联合可见性得到恢复，应将后者作为独立的渲染指标。

### 加入跨体素和跨表面的长距离点对

`acf_range_cells` 设置用粗体素宽度计量的最大点对距离。默认 0 复现上述局部拟合，开启时取 2 至 64 的整数，并同时启用 `multiscale_acf`。命令行烘焙器的同名选项为 `--acf-range-cells`。本实验取 8，覆盖 1.04 个世界单位。无需更改材质或渲染器选项。

```python
f.bake_mesh_sdf(mesh, output, 129, fit_lod=True, coarse_resolution=17,
                moment_fit="surface", multiscale_acf=True, acf_range_cells=8)
print(f.read_mesh_acf_stats(output))
```

在已设置上述 Python 环境的终端运行对照实验。分别打开 `build/PerforatedLayers/long-range-acf/report.html` 和 `matched/report.html`。报告同时列出局部 ACF、长距离 ACF、反照率与可见性误差，检查两份文件的格距是否一致。

```powershell
python -B Scene/PerforatedLayers/ValidateMultiscaleACF.py --size 64 --samples 512 --fine 129 --coarse 17 --rear both --acf-range-cells 8
python -B Scene/PerforatedLayers/ValidateMultiscaleACF.py --size 18 --samples 1024 --fine 129 --coarse 17 --rear aligned --acf-range-cells 8 --output build/PerforatedLayers/long-range-acf/matched
```

沿三个坐标轴，在每个粗网格列的横截面取最多 7×7 条平行线，横向半宽为 0.9 个粗体素。用相同横向位置构造两类观测。

- **跨体素**。沿轴向平移 2、4、8 等粗体素宽度，另补上用户指定的最大距离。两端与细表面的距离都不超过一个粗体素宽度，取细、粗三线性场之差。
- **跨表面**。细三线性 SDF 在坐标线的每个细区间上是线性的。求符号变化的根，在各根处取残差 \(g=-\mu_F\)，以实际根间距配对，下限为 1.5 个粗体素。按进入、离开方向组合分组。每个起点最多保留 32 个目标。这里的跨表面指沿线不同的穿越事件，可以来自同一物体的不同面。

两类点对均按轴和两端最近的粗节点分组，分别中心化两端残差并计入细 GP 先验。约四分之一的采样线留作组内验证，训练与验证各自跳过方差退化或样本不足的组。计数为有效观测次数，邻域可能重叠。每组用训练样本的平均实际间距 \(d\) 和两端节点的方向长度来估计沿线相关性。单个分量的预测为

\[
\rho(d;\ell_a,\ell_b)=
\sqrt{\frac{2\ell_a\ell_b}{\ell_a^2+\ell_b^2}}
\exp\left[-\frac{d^2}{\ell_a^2+\ell_b^2}\right].
\]

方向长度按两端各自的 Q 和 β 计算，沿用 2/7 和 5/7 的方差占比。该式近似连续的一维卷积，实际渲染还包含格点离散化、核截断和参数插值。只对两端均有有效局部拟合的点对优化。每个节点分别计算局部、跨体素和跨表面三类均方误差之和，每类内部按点对数加权。固定相邻节点，依次搜索本节点的 β。分别从局部解和最大尺度分离开始，最多各迭代 5 轮，保留包含原解在内总损失最小的一组。局部误差可能因此增加。所有点对与优化表都只在烘焙时使用，最终仍输出同一个 `acf_split_L1`。

### 验证尺度分离上限

在同一方向上，长尺度相关长度为 \(\ell_{\rm long}=\ell_{\rm eff}/\sqrt{1-\beta}\)，其中 \(\ell_{\rm eff}\) 为由 Q 确定的单尺度长度。把 β 上限从 0.84 放宽到 0.99，允许的最大长度从 2.5 倍增至 10 倍。各节点仍由数据确定 β。长尺度支撑范围扩大后，单次求和可能访问更多格点。

启用 `multiscale_acf=True` 时，Python 用 `acf_split_limit` 指定上限，命令行用 `--acf-split-limit`。局部拟合与长距离优化共用这个上限，取值范围为 [0, 0.99]。复现原有实验时，在前面的 `ValidateMultiscaleACF.py` 命令后加 `--acf-split-limit 0.84`。原有 VDB 可直接加载，重新烘焙才会重新拟合 β。`falcor.read_mesh_acf_stats` 返回的 `SplitLimit` 和 `ExtendedNodes` 分别记录上限和 β 超过 0.84 的节点数，对应 `mean_L1` 中的 `gpis.acfSplitLimit` 和 `gpis.acfExtendedNodes`。

以下测试固定 129³ → 17³ 和 8 个粗体素的点对范围，分别烘焙两个上限。前两项使用每份文件自己的 Δ = 0.5 × 最短相关长度下界。第三项用 MSVC 编译 `MatchACFSpacing.cpp`，在单独的 VDB 副本上统一保守的长度上下界和格距，保留全部网格值。两组都用较小的格距。

```powershell
python -B Scene/PerforatedLayers/ValidateACFSplit.py --size 64 --samples 256 --rear both --frames 20
python -B Scene/PerforatedLayers/ValidateACFSplit.py --size 18 --samples 1024 --rear aligned --frames 20 --output build/PerforatedLayers/acf-split/matched
python -B Scene/PerforatedLayers/ValidateACFSplit.py --size 64 --samples 256 --rear aligned --frames 20 --match-spacing --output build/PerforatedLayers/acf-split/common
```

打开 `build/PerforatedLayers/acf-split` 及其 `matched`、`common` 子目录中的 `report.html`。报告分别比较 ACF 验证误差、双板透射率、通过前板后命中后板的条件概率和首碰反照率。GPU 耗时取预热后 20 帧 1 spp 首碰渲染的中位数，排除读回。每帧计时和配对统计见同一目录下的 `metrics.json`。

## 复现实验

从仓库根目录使用已构建 LatticeGPISPass 的 Windows Release 环境。两个渲染器都由该插件提供。CPU 参考及离线分析使用 NumPy。

```powershell
$release = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$release;$env:PATH"
$env:PYTHONPATH = "$release/python"
$env:OPENBLAS_NUM_THREADS = "1"
python -B Scene/PerforatedLayers/LayerGPReference.py
python -B Scene/PerforatedLayers/ValidateLayerCorrelation.py
python -B Scene/PerforatedLayers/LayerCorrelationReport.py
```

打开 `build/PerforatedLayers/correlation/report.html` 切换间距、相关长度、整板视图和孔边区域。同目录的 `edge.csv` 与 `metrics.json` 保存概率、误差和测量参数，概率使用 0 至 1 的比例。保留了原始计数、场和相机。可用 `--part probe` 或 `--part view` 单独采集孔边或整板，`--resume` 复用相同参数下的缓存。改变渲染代码或场生成逻辑后请重新采集。

## 如何隔离两层的相关性

在后板复制前板的四个孔。将两个拉伸体各自的距离场取最小值，作为单个三线性 `.gpis` 对象的均值。两层共享一条射线的随机序列。若拆成两个独立对象，渲染器会使用不同的随机种子。为排除跳空截断，实验关闭八叉树。两种 pass 均读取未着色的二值首碰掩码。

每组保持相同包围盒、种子和核，分别测试前板、后板、两板。对应的通过率记作 T₁、T₂、T₁₂。首碰后板的概率为 T₁−T₁₂，已穿过前板时命中后板的概率为 1−T₁₂/T₁。对于 Lattice，每条射线同时穿过两板的事件应与两次单板通过事件的交集相同，脚本逐样本检查此恒等式。再将后板的单板样本沿帧轴循环移动半个序列，保留两个边缘分布并打破配对，估计独立条件下的后板命中率。Macrofacet 的两层共享光学厚度阈值，脚本直接测双层通过率。

### 固定孔壁处的入射射线

垂直视线恰好位于两层同一条直孔壁时，轴向均值在两段板厚区间内为零，在区间外等于到最近区间的距离。沿横向复制这条剖面，以长焦针孔相机在 128×128 个像素上并行抽样，默认每像素 128 条射线。横向复制排除了孔形、透视和像素内混合带来的相关性，长焦下仍有极小的角度差。固定 ℓ=1.4 的实验只移动后板，固定 d=0.7 的实验改变 ℓ。ℓ=0.045 一组采用原始 σ，其他组使用 σ=0.020。

直接 GP 参考按平方指数核矩阵的特征分解，在两段板厚上的采样点联合生成高斯值。每段至少 16 个间隔，每个相关长度至少 24 个间隔。参考仅检查孔壁区间和端点，忽略壁外斜坡穿零。坡面斜率为 1，而随机导数的标准差为 σ/ℓ，所有测试中斜率至少为该标准差的 8.75 倍。检测点减半只评估区间内离散误差。参考值属于数值近似。

### 整板

保留实心后板对照，并用两种相关长度测试对齐双孔板。使用原相机参数，192×192、1024 spp。按前板表面的像素中心到孔轮廓的距离选取宽度为 ±0.05 的区域，先汇总计数再计算条件率。这里的视线经过不同几何位置，不能直接套用单射线的独立性公式。图像颜色标示首碰层，未计算照明或材质。整板未另设高精度 GP 参考。

## 跨 LOD 联合可见性

沿用上面的环境并生成 CPU 参考。用以下命令编译更新后的插件、生成各层、渲染并离线分析。烘焙复用 TungstenGPIS 的 `BakeLOD.exe`，缺失或源文件更新时自动编译。

```powershell
./tools/.packman/cmake/bin/cmake.exe --build build/windows-vs2022 --config Release --target LatticeGPISPass
python -B Scene/PerforatedLayers/BakeLayerLOD.py
python -B Scene/PerforatedLayers/ValidateLayerLOD.py
python -B Scene/PerforatedLayers/AnalyzeLayerLOD.py
```

报告位于 `build/PerforatedLayers/correlation/lod/report.html`。同目录的 `metrics.csv` 是固定视角分辨率的统计，`matched.csv` 给出匹配投影尺寸的结果。采集支持 `--part probe`、`--part view`、`--part matched`。同一版本中断后可用 `--resume` 续跑。改变着色器、相机或实验条件时请全量重测。

- 从 L0 完整双板场分别烘焙 L1 至 L4。使用直接抽点、均值最小二乘投影、残差方差补偿、梯度与自相关拟合。各层维持原始世界范围和同一 Lattice 基准 ℓ。孔壁剖面是沿横向复制的一维特例，重拟合相关长度仍沿用原烘焙器的三轴统计。
- 两个 pass 同时设置 `sdfPrimaryAlbedo` 和 `sdfPrimaryDistance`，读取颜色 alpha 中的世界距离，未命中记 −1。用真实抖动方向将距离转回轴向位置。以两板中心的中分面划分前后半区。粗网格下撞在板外的样本也按所在半区计入，`ambiguous_full_frame` 是落在空气间隙中间一半的全图首碰数。
- 对孔壁 Lattice 组，保留烘焙后场的全部核参数、包围盒与随机种子，仅将靠近层间中心的一个高正值网格平面之前的均值抬高，测后板单独通过率。检查两次结果在所有穿过前半区的射线上是否相同，统计打乱配对的条件率和通过事件协方差。没有对移除前板后的几何重新拟合。
- 对每条孔边剖面，理想 GP 从头到尾均为正的概率至多为 Φ(min μ/σ)。三线性网格在这个特例上退化为分段线性剖面，σ 为正，μ/σ 在各段的极值出现在端点。烘焙时检查最小值位于有效区间内。若这个上界低于参考双通率，保持当前 μ 和 σ 时调整 ℓ 也不足以恢复双通率。
- 固定分辨率的整板实验用 192×192、256 spp，在原孔边范围比较。另以 96、48、24、12 的正方形图像分别渲染 L1、L2、L3、L4 与对应分辨率 L0，每图 512 spp，前板上约 0.89 像素对应一个粗格。该组统计 x 和 y 坐标均在 [−0.85, 0.85] 的像素中心。两组统计范围不同。三类概率的 TV 是概率差绝对值之和的一半。逐像素 RMS 使用八批配对概率差，对不同批次的乘积取平均以校正采样方差。非正估计保留在 CSV 的 `pixel_mse` 中。
