# 双尺度云的独立 Lattice 格距

[查看完整对照](../../build/sunrise/spatial-spacing/report.html) · [连续云场与拟合目标](SpatialCloud.md)

在 Mogwai 打开 `Scene/MountainCloud/RenderSpatialCloud.py`。它优先读取原有 `pair_joint.cloudpair`，没有联合校准结果时回退到 `pair.cloudpair`。云的设置面板中可用 **Cloud lattices** 切换。也可以指定 `FALCOR_CLOUD_SPACING` 环境变量或向渲染脚本传入 `--spacing`。

| 渲染脚本 | Pass 参数 `cloudPairSpacing` | 长核的系数间距 | 长核卷积求值位置 |
|---|---:|---|---|
| `shared` | 0 | $\Delta_S$ | 每个短段端点和命中处 |
| `separate` | 1 | $\Delta_L$ | 每个短段端点和命中处 |
| `cached` | 2，默认 | $\Delta_L$ | 仅长格点，区间内复用三次插值 |

仅对包含两种尺度的 `.cloudpair` 生效。单核、原有 VDB 和其他场景保留原路径。取 $q=$ `latticeSpacingInEll`，默认 $q=0.5$。独立格距为

$$
\Delta_S=q\ell_S=0.0105,\qquad \Delta_L=q\ell_L=0.168.
$$

这里 $\ell_S=0.021,\ell_L=0.336$。长核支撑半径从 96 个系数格距变为 6 个，世界空间支撑半径始终是 $3\ell_L$。两个窗口各自缓存独立系数。两路从同一起点的零号格点开始，空间网格与射线格点互相独立。

## 缓存的数学含义

对长核，先求当前射线的单位随机过程 $Z_L$ 在相邻长格点 $t_i,t_{i+1}$ 的值和物理导数。设 $h=t_{i+1}-t_i$，$v=(t-t_i)/h$。长段的 Hermite 插值为

$$
P_L(t)=(1+2v)(1-v)^2 Z_i + v(1-v)^2 hZ'_i
+(3-2v)v^2 Z_{i+1} -(1-v)v^2 hZ'_{i+1}.
$$

对 $v$ 求导后除以 $h$ 得到 $P'_L(t)$。相邻区间复用公共端点。跨过被裁剪的体素后，用射线距离重新定位长格，避免逐格补算。每个短段只延伸到最近的短格点、长格点或体素面，所以两种长度之比为非整数时也能切分。

沿射线令 $c=\cos\theta(t)$，$s=\sin\theta(t)$，$u(t)$ 为归一化均值。每个短段端点重新评估三线性空间场和单侧导数，用

$$
\begin{aligned}
F/\sigma &= u+cZ_S+sP_L,\\
F'/\sigma &= u'+cZ'_S+sP'_L+\theta'(cP_L-sZ_S)
\end{aligned}
$$

重建总场端点。包含角度的乘积通常不是三次函数。求交器在这些端点上再做一次总场 Hermite 近似，**每个短段只对一条三次曲线求根**。命中时复用同一长段，横向梯度的长核方差按插值后系数权重的平方和计算。

Renewal+ 继续约束总场值和总轴向斜率。令 $A_i$ 为第 $i$ 路对这两个观测的系数矩阵，按本路格距计算，含角度变化项。独立系数向量为 $z_i$，扣除均值后的目标为 $b$。在非退化情形下

$$
g=(A_S A_S^\top + A_L A_L^\top)^{-1}
(b-A_S z_S-A_L z_L),\qquad z'_i=z_i+A_i^\top g .
$$

以修正后的系数构建长核缓存，起点严格位于两路的格点上。实际代码见 [MultiscaleACF.slang](../../Source/RenderPasses/LatticeGPIS/MultiscaleACF.slang) 和 [UnifiedGPIS.slang](../../Source/RenderPasses/LatticeGPIS/UnifiedGPIS.slang)。

## 实验

使用同一份预过滤 Disney 云，固定均值与方差占比、相机、随机种子、3σ 逐格裁剪和路径设置。共用格距的长核系数位置不同，所以主要比较分布。独立格距下的直接卷积与缓存可以逐条射线配对。

| 模式 | 首碰 / 光照 ms，192 × 108 | 首碰 / 光照 ms，512 × 288 | 首碰 CDF RMSE | 终点 T RMSE | 局部 D RMSE |
|---|---:|---:|---:|---:|---:|
| 单核 | 2.32 / 9.92 | 8.99 / 54.93 | 5.634 | 3.880 | 1.834 |
| 共用格距 | 25.47 / 229.74 | 136.97 / 1458.61 | 5.586 | 3.929 | 1.528 |
| 独立格距 | 3.53 / 20.50 | 16.92 / 129.06 | 5.582 | 3.914 | 1.520 |
| 独立格距加缓存 | 3.11 / 13.19 | 14.37 / 85.85 | 5.581 | 3.913 | 1.520 |
| 缓存并重新拟合 | 3.40 / 15.79 | 未测 | 5.504 | 3.882 | 1.532 |

误差单位为百分点。每帧 1 spp 的墙钟耗时取中位数，含同步和读回。小图首碰 256 spp，对照 1,024 spp 的细 VDB 参考。64 spp 的完整光照只在 GPIS 之间比较。大图只测耗时。局部指标 $D=T(AB)-T(A)T(B)$ 由 5,491 组块与轴向组合的独立探针计算，不使用逐格裁剪。重新拟合用相同训练目标，长核系数维度变化会改变随机训练样本，单次结果不足以区分微小改进。

保持原始参数时，缓存与共用格距的逐像素首碰 CDF 差异为 0.187 个百分点 RMSE。缓存与独立格距直接卷积的 5,308,416 条配对射线中，50 条改变了命中或逃逸状态。少数射线仍会出现较大的首碰距离跳变。这个结果只针对当前云和单一机位，不能作为任意场景的误差上界。

## 复现

先用 [SpatialCloud.md](SpatialCloud.md) 的步骤准备 `pair_joint`、`single_joint`、`pt` 和 `probe.csv`。在仓库根目录的 PowerShell 中执行。新增重新拟合会写入单独的 `pair_joint_cached` 文件。离线脚本针对这个 16 倍长短比实验，GPU 支持非整数长短比。

~~~powershell
$dst = 'build/sunrise/spatial-spacing'
$scene = 'Scene/MountainCloud'
python -B "$scene/RefineSpatialCloud.py" --joint --modes pair --spacing cached
foreach ($mode in @('separate','cached')) {
    python -B "$scene/ProbeSpatialCloud.py" --spacing $mode --modes pair_joint --output "$dst/probe_$mode.csv"
}
python -B "$scene/ProbeSpatialCloud.py" --spacing cached --modes pair_joint_cached --output "$dst/probe_cached_fit.csv"
$release = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$release;$env:PATH"
$env:PYTHONPATH = "$release/python"
$env:PYTHONUTF8='1'
$env:FALCOR_DEVMODE='0'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'

foreach ($tag in @('single','shared','separate','cached','cached_fit')) {
    $asset = if ($tag -eq 'single') { 'single_joint' } elseif ($tag -eq 'cached_fit') { 'pair_joint_cached' } else { 'pair_joint' }
    $mode = if ($tag -eq 'single') { 'shared' } elseif ($tag -eq 'cached_fit') { 'cached' } else { $tag }
    python -B "$scene/RenderSpatialCloud.py" $asset --spacing $mode --output $dst --tag $tag
    if ($tag -ne 'cached_fit') {
        python -B "$scene/RenderSpatialCloud.py" $asset --spacing $mode --output "$dst/larger" --tag $tag --width 512 --samples 32 --batches 2
    }
}
python -B "$scene/AnalyzeSpatialSpacing.py"
~~~
