# 三叶结的双尺度 GPIS 外观实验

[打开交互图集](../../build/kernel-study/report.html) · [首碰统计 CSV](../../build/kernel-study/metrics.csv)

本实验直接指定随机场参数，不拟合网格、纹理、材质或透射率。`Knot.pyscene` 提供固定相机。`MakeKernels.py` 生成三叶结中心线及两种均值网格。使用已有的 `.cloudpair` 作为标量场容器，不读取 Disney 云。

## 固定哪些量

记 $d$ 为到三叶结中心线的距离减去管半径 0.205，归一化均值 $u=\mu/\sigma$。半透明体取 $u=0.95+\max(d,0)/0.033$，实体取 $u=d/0.047$。两者裁至 $[-5,5]$，在节点间三线性插值。每组固定均值和 $\sigma=0.085$。两路单位噪声相互独立，方差占比 $w$ 在空间内为常数。理想的连续相关函数为

$$
\rho(r)=(1-w)\exp[-r^2/(2\ell_S^2)]+w\exp[-r^2/(2\ell_L^2)].
$$

所有核共用 $\ell_0=0.04$ 对应的局部方差与方向导数方差。给定 $w$ 和 $\ell_L$ 后，

$$
\ell_S = \sqrt{\frac{1-w}{\ell_0^{-2}-w\ell_L^{-2}}},
\qquad -\rho''(0)=\ell_0^{-2}.
$$

- 固定 $\ell_L=0.60$，取 $w=0,0.50,0.90,0.975$。
- 固定 $w=0.90$，取 $\ell_L=0.08,0.20,0.60$，另附相同的单核对照。

短核长度随上述约束调整。匹配关系针对连续平方指数核，有限支撑、离散格距与三次插值会产生小偏差。求交使用 [独立格距与长核缓存](../MountainCloud/SpatialSpacing.md)，每次传播独立采样一维实现。

## 图像与对照

- `RenderKernels.py` 直接捕获 Falcor 的 `sdfPrimaryNormals`。命中时 RGB 为朝向相机的单位法线，A 为首碰距离，逃逸为 −1。着色前返回。首碰图用线性灰度编码命中频率，白色为 100%。深度图用颜色编码命中时的平均距离，再乘以命中概率。法线图用固定方向的点积线性映射至灰度。
- `LocalControl.py` 沿像素中心射线分格积分局部消光率。记 $b=-\ell_0\partial_t u$，$\phi,\Phi$ 为标准正态密度和累积分布，局部消光率为 $\chi=\phi(u)[\phi(b)+b\Phi(b)]/[\ell_0\Phi(u)]$。取 $1-\exp(-\int\chi\,dt)>0.5$ 的像素作为该均值场内的公共区域。这一步与 GPIS 采样独立。
- `FixedControl.py` 以单核的局部参数构造带常量 $\sigma,\ell_0$ 的 `.gpis`，使用项目中的 `MacrofacetGPISPass` 和固定上界 Delta tracking。该模型使用的局部统计量在每类均值场中保持不变，故每组只有一张局部对照。网格均值在此格式下为 FP16。与像素中心积分相比还存在相机抖动、有限采样、统计裁剪等差别。
- `LightKernels.py` 是独立的补充实验。采用统一的理想漫反射、反照率 0.65、白色方向光和黑色环境，使用 Renewal+ 传播与俄罗斯轮盘赌。不含纹理、拟合的材质项和降噪。对所有线性亮度统一截到 [0,1] 并转为 sRGB。
- `Gallery.py` 与 `Study.html` 生成自包含图集。所有图片在 `build/kernel-study/images` 下，`weights` 和 `lengths` 分别表示两组扫参。`metrics.csv` 提供区域与整幅平均值，`metrics.json` 还包含数值复核。三叶结是合成先验，没有真实场景的参考图，不据此给出模型的精度排名。

## 复现

在 Falcor 仓库根目录执行，需要编译好的 Windows Release、对应的 Python 绑定、NumPy 和 SciPy。依赖现有的 `Scene/MountainCloud` 和 `Scene/TungstenGPIS` 工具。

~~~powershell
$release = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$release;$env:PATH"
$env:PYTHONPATH = "$release/python"
$env:PYTHONUTF8='1'
$env:FALCOR_DEVMODE='0'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$scene = 'Scene/KernelStudy'
$out = 'build/kernel-study'
python -B "$scene/MakeKernels.py"
python -B "$scene/RenderKernels.py" --width 384 --spp 512
foreach ($kind in @('medium','surface')) {
    python -B "$scene/LocalControl.py" "$out/fields/${kind}_one.npz" "$out/${kind}_integral.npy" --width 384 --order 4
}
python -B "$scene/FixedControl.py" --width 384 --spp 512
python -B "$scene/LightKernels.py" --width 320 --spp 384 --modes one w50 w90 w975 near90 mid90
foreach ($case in @('coarse','uncut','refined')) {
    $band = if ($case -eq 'coarse') { 3 } else { 0 }
    $ratio = if ($case -eq 'refined') { 0.25 } else { 0.5 }
    python -B "$scene/RenderKernels.py" --width 144 --spp 64 --band $band --spacing $ratio --modes one w90 w975 --output "$out/$case"
}
python -B "$scene/Gallery.py"
~~~

生成场后，Mogwai 可以打开 `RenderKernels.py` 预览单次首碰法线。环境变量 `FALCOR_KERNEL` 指定文件主干，例如 `medium_w90` 或 `surface_one`。统计图集由上述离线命令生成。
