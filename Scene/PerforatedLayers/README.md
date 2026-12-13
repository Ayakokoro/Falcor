# 双层穿孔板的条件可见性

原始 `PerforatedLayers.obj` 的前板有四个矩形孔，后板实心。`RenderGPIS.py` 的默认细层振幅 σ 为 0.002，相关长度 ℓ 为 0.045。两板厚度均为 2/9，中心间距 d 为 0.7。原来的网格、材质和 VDB 烘焙流程保持不变。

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
