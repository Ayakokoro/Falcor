# 固定双尺度的空间非平稳云场

本页记录共用格距的原始基线。双核云预览现已默认启用[独立格距和长核缓存](SpatialSpacing.md)，可通过 `cloudPairSpacing=0` 恢复本页设置。

[实验报告](../../build/sunrise/spatial-pair/report.html)包含高度可切换的参数切片、首碰分布、局部相关性、光照和读回耗时。承接[块内拟合](TwoScaleCloud.md)，这次让射线穿过插值场时保持同一组随机系数，整个云场共用两种相关长度。实验仅使用 Sunrise 的 Disney 云，保留原始山体、VDB、clipmap 和其他场景的默认设置。

## 表示与求交

用 $x(t)=o+td$ 表示一次沿单位方向 $d$ 的直线传播。每个节点存归一化均值 $u$ 和混合角 $\theta$，两者各自三线性插值。令 $c=\cos\theta(x(t))$、$s=\sin\theta(x(t))$。短核与长核的方差占比分别是 $c^2$ 和 $w_L=s^2$。名义总标准差固定为 $\sigma=0.085$，实际均值为 $\mu(x)=\sigma u(x)$。

$$
F(t)=\sigma[u(x(t))+cZ_S(t)+sZ_L(t)].
$$

$Z_S,Z_L$ 由独立标准高斯系数序列做一维格点卷积生成，$\ell_S=0.021,\ell_L=0.336$。两路共享固定格距 $\Delta=0.5\ell_S=0.0105$ 和格点相位。每路权重支撑半径为 $3\ell$，在 $2.5\ell$ 到 $3\ell$ 内平滑衰减。记实际离散核为 $k_{i,\Delta}(t,r)=\sum_j h_{i,j}(t)h_{i,j}(r)$，其中 $h_{i,j}$ 是第 $i$ 路第 $j$ 个格点的单位振幅卷积权重。则条件化前

$$
K(t,r)=\sigma^2[c(t)c(r)k_{S,\Delta}(t,r)+s(t)s(r)k_{L,\Delta}(t,r)].
$$

即使两种长度固定，角度随空间变化也会得到非平稳协方差。旋转权重保持名义方差，有限格距与支撑会使两路实际方差略偏离 1。这个构造描述单条射线上的过程，跨射线没有共享三维随机实现。

在格点和体素面上取单侧导数，记 $u'=\nabla u\cdot d$、$\theta'=\nabla\theta\cdot d$，则

$$
F'/\sigma=u'+cZ'_S+sZ'_L+\theta'(cZ_L-sZ_S).
$$

[MultiscaleACF.slang](../../Source/RenderPasses/LatticeGPIS/MultiscaleACF.slang) 合并两路的端点值和导数，仍旧每小段只解一条 Hermite 三次曲线。跨格复用端点随机响应，并按新格的单侧参数导数重算斜率。反弹使用 Renewal+，两路共享由总场值和总斜率约束得到的条件修正。横向梯度沿用各向同性补采样，方差取两路局部噪声方差分别除以 $\ell_i^2$ 后相加。

该实验用独立的预烘焙云网格，未建八叉树。三个模型都按单元角点均值范围做 $\pm3\sigma$ 统计裁剪，保留条件化起始单元，传入 `--band 0` 可关闭。统计裁剪会漏掉部分稀有穿越。长核每侧支撑 96 个格距，超出当前每条射线的随机系数缓存，需重算长核。使用相同格距保证比较时三次插值精度一致，代价是长核较慢。

## 从细密度拟合

1. **块内初始化**。在原始三线性密度上取 $16^3$ 细格为一块，边长 $H=0.336$。每个粗块从六个面各采样 $16^2$ 条轴向子射线，用 16 个前缀透射率和中点分段残差 $D$ 拟合共享的 $u,\theta$，目标见[块内实验](TwoScaleCloud.md)的 $\gamma=1$。单核固定 $w_L=0$。固定占比组先为每个候选占比独立优化各块均值，再按整体损失选择一个全局值，本次为 12.5%。空间变化组每块各选一对参数。将 $35\times6\times32$ 个块心作为节点，外加一圈 $u=4$ 的边界。未观测角度取最近有效节点的值。
2. **跨格校准**。在包围盒内部随机取点，采样均匀球面方向，穿过整个盒子。细密度目标为 $T_r(t)=\exp[-13\int_0^t \rho(x_r(v))\,dv]$，用格距 $\Delta$ 的梯形积分近似。训练时用同一条轨迹的格点最小值构造平滑生存估计 $\hat S_r(t)=\mathbb E[\operatorname{sigmoid}(\min_{j\Delta\le t}F_r(j\Delta)/(0.075\sigma))]$，每八个格距监督一次。穿出点落在两个格点之间时只检查最后一个完整格点。每条射线给所有前缀的平均平方误差 75% 权重，给出口平方误差另加 25%。用不同噪声样本的残差乘积估计平方误差，减轻采样方差对训练的影响。
3. **联合校准**。另取前后两段 $A,B$，定义 $D=T(AB)-T(A)T(B)$。每个 $T$ 都先在横截面上平均。对细密度，同一子射线的两段透射率可相乘，$D$ 恰好等于横向位置造成的协方差。对 GPIS，整段沿用同一次噪声，单测后段时从中点以正侧起步。因此 $D$ 是重启传播引入的差异，包含空间变化和过程记忆，不能直接解读为两段命中指示量的协方差。

[RefineSpatialCloud.py](RefineSpatialCloud.py) 从相同的块内初始化分别训练跨格组和联合组。记 $\mathcal L_{\rm ray}$ 为以上跨格损失，$\bar D$ 为一条轴的正反向 $D$ 均值，$D_{\rm fine}$ 为细密度参考，$u_0,\theta_0$ 为初值。训练目标为

$$
\mathcal L=\mathcal L_{\rm ray}+\lambda_D\,\mathbb E[(\bar D-D_{\rm fine})^2]
 +0.001\,\overline{(u-u_0)^2}+0.002\,\overline{(\theta-\theta_0)^2}.
$$

跨格组取 $\lambda_D=0$，联合组取 2。两者都训练 400 步 Adam，每步 128 条穿云射线，每条抽 24 组噪声。联合组每步额外取 128 组块和轴向，每组 256 条带噪子射线，使用两组独立误差的乘积，并在每组内部排除自身配对。只更新内部节点，限制 $-1.5\le u\le4$ 和 $0\le w_L\le0.9$。单核和固定占比双核只更新 $u$，没有针对每种校准方法重新挑全局占比。训练数据不含测试机位的图像。

## 验证与局限

- [ProbeSpatialCloud.py](ProbeSpatialCloud.py) 选训练透射率在 5% 至 95% 之间的 5,491 组粗块和轴向，重新使用每方向 1,024 个横向 Gauss 位置计算细密度参考。每组蒙特卡洛采样 4,096 次，轴线格点与块边界对齐，复用同一次噪声检查两半段。离线检查包含三次曲线内部最小值，关闭逐格裁剪。每条子射线以 $P(\min F>0)/P(F_{\rm start}>0)$ 计算正侧起步的生存率。独立分组估计乘积与平方误差，正反两向分别计算误差。训练和验证共享云布局与块位置。
- [RenderSpatialCloud.py](RenderSpatialCloud.py) 通过 Falcor D3D12 在 Sunrise 相机上采集 $192\times108$ 像素。细 VDB 参考使用 delta tracking，先独立采集 64 spp 确定掩码，另取 1,024 spp 作为参考。GPIS 取 256 spp 求首碰深度，64 spp 求纯云光照。只对首碰与透射率提供 PT 参考。
- [AnalyzeSpatialCloud.py](AnalyzeSpatialCloud.py) 对有先导命中的像素逐个积分首碰 CDF 的平方差。终点透射率用逃逸频率评估，两项都扣除蒙特卡洛采样方差。光照时间包含整个图执行、同步和读回，按 1 spp 每帧取中位数。当前仅测试一个机位，无法据此推断视角泛化或多次散射精度。

| 同样使用联合校准 | 首碰 CDF RMSE | 终点 T RMSE | 平均 D | D RMSE | 首碰 / 光照 ms |
|---|---:|---:|---:|---:|---:|
| 单核 | 5.634 | 3.880 | 1.670 | 1.834 | 2.71 / 12.37 |
| 固定占比双核 | 5.738 | 3.981 | 2.659 | 2.108 | 25.26 / 210.72 |
| 空间变占比双核 | 5.586 | 3.929 | 2.347 | 1.528 | 25.69 / 227.45 |

表内概率和误差单位为百分点，细密度平均 $D=1.829$。空间变化使 $D$ 的逐块误差降低，但均值仍偏高。整条射线的提升主要来自跨格校准。只优化跨格目标的单核终点误差为 3.754，空间变占比双核首碰 CDF 误差为 5.486。两项均略好于加入 $D$ 约束时的对应结果。

## 复现

在仓库根目录按 [Sunrise.md](Sunrise.md) 准备 Disney 云与项目构建。需要支持 Falcor 的 Python、NumPy、SciPy、MSVC 和 PyTorch，支持 CUDA 时校准和探针会自动使用 CUDA。已有 `filtered_16.npz`、`filtered_ref.npz`、`lut_train.npz` 时可跳过前两个 Python 脚本。

~~~powershell
$cmake = ((Get-Content build/windows-vs2022/CMakeCache.txt | Select-String '^CMAKE_COMMAND:INTERNAL=').Line -split '=',2)[1]
& $cmake --build build/windows-vs2022 --config Release --target LatticeGPISPass VolumeReferencePass
python -B Scene/MountainCloud/PrepareTwoScaleCloud.py
python -B Scene/MountainCloud/TwoScaleSurvival.py --split train
python -B Scene/MountainCloud/BakeSpatialCloud.py
python -B Scene/MountainCloud/RefineSpatialCloud.py
python -B Scene/MountainCloud/RefineSpatialCloud.py --joint
python -B Scene/MountainCloud/ProbeSpatialCloud.py

$release = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$release;$env:PATH"
$env:PYTHONPATH = "$release/python"
$env:PYTHONUTF8='1'
$env:FALCOR_DEVMODE='0'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
foreach ($name in @("pt","single","constant","pair","single_fit","constant_fit","pair_fit","single_joint","constant_joint","pair_joint")) {
    python -B Scene/MountainCloud/RenderSpatialCloud.py $name --spacing shared
}
python -B Scene/MountainCloud/AnalyzeSpatialCloud.py
~~~

输出目录为 `build/sunrise/spatial-pair`。在 Mogwai 中打开 `Scene/MountainCloud/RenderSpatialCloud.py` 即可预览，默认加载 `pair_joint`，只有块内拟合时加载 `pair`。通过环境变量 `FALCOR_CLOUD_PAIR` 指定其他 GPIS 文件名主干。在已有图中也可将 `cloudLODFile` 设为 `.cloudpair` 文件的绝对路径。

[BakeSpatialCloud.py](BakeSpatialCloud.py) 同时写出便于分析的 `.npz` 和供渲染的 `.cloudpair`。后者为小端格式，44 字节头按 `<4s3I7f` 存储标识 GPC1、XYZ 节点数、首节点世界坐标、间距、短相关长度、长相关长度、总标准差。随后依次为 $u,\theta$ 两个 float32 网格，X 方向连续。角度全零时自动使用单核运行路径。
