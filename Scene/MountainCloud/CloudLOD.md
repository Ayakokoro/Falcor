# 云的 GPIS 降采样实验

在仓库根目录运行下列命令。构建沿用项目已有的 CMake 配置，验证脚本使用可导入 Falcor 的 Python 环境。

```powershell
cmake --build build/windows-vs2022 --config Release --target CloudGPISBake LatticeGPISPass FalcorTest
build/windows-vs2022/bin/Release/CloudGPISBake.exe Scene/MountainCloud/CloudBand.vdb build/cloud-lod/CloudBand-512-64.vdb --resolution 512 --coarse-resolution 64 --transmission-samples 64
python Scene/MountainCloud/ValidateCloudLOD.py --width 80 --height 50 --samples 2048
build/windows-vs2022/bin/Release/FalcorTest.exe --test-case CloudGPISLOD
```

在 Mogwai 中打开 `RenderCloudLOD.py`，用 GPIS 面板的 **Cloud LOD** 切换方案。该场景单独显示云，原山体和云共享 Clipmap 的场景仍由 `RenderGPIS.py` 加载。

| 组 | cloudLOD | 采样和存储 |
|---|---|---|
| A | fine | 在世界空间从源 VDB 三线性插值密度，反演细网格的 GP 均值 |
| B | point | 在粗节点直接采样源密度并反演，沿用细场核 |
| C | average | 在粗节点的覆盖盒上积分细密度的三线性插值，再反演，沿用细场核 |
| D | isotropic | 从残差的二阶矩拟合振幅和标量长度，按 C 的消光与新核重新反演均值 |
| E | directional | 与 D 共用均值和振幅，沿每条射线投影三维精度矩阵 |
| F | calibrated | 与 E 共用核，额外保存一份按局部透射率校正的均值 |
| G | averageCalibrated | 以 C 的均值为起点独立校正透射率，保留细场的常量振幅和相关长度 |

源网格应为零背景、非负的 OpenVDB float 密度场。默认读取 `density`，可用 `--grid` 更改。分辨率按每轴节点数计，两层共享覆盖密度插值范围的立方体。`CloudBand.vdb` 有效包围盒为 192×27×100 个节点。A 的 512³ 是重采样参考，无法增加源数据中缺失的细节。

## 核与透射率

默认先验为振幅 0.095、相关长度 0.045、单位密度消光 3.5。命令行参数分别为 `--amplitude`、`--correlation-length`、`--extinction-scale`。所有组共用 0.5 倍细场相关长度的噪声格距。纯真空角点振幅为 0，不参与残差估计。

在每个粗节点的覆盖盒内，以 A 均值减去 C 的三线性插值为残差 $r$。用零延迟协方差和其曲率近似局部平方指数核。

$$
\sigma_c^2 = \sigma_f^2 + \mathrm{Var}(r),\qquad
P_c = \frac{(\sigma_f^2/\ell_f^2)I + \mathrm{Cov}(\nabla r)}{\sigma_c^2}
$$

梯度由细网格中心差分估计，仅采用差分邻居也有云的样本。主相关长度限制在细场的 0.5 至 2 倍之间。D 使用 $\sqrt{3/\mathrm{tr}(P_c)}$。E 和 F 在角点用 $1/\sqrt{v^T P_c v}$ 得到射线方向的相关长度，然后插值，仍按三次多项式逐段求交。

F 和 G 在每个非真空节点附近共用 24 条不同方向的线段，以 0.75 和 1.5 倍粗格宽度为测量距离，上限分别为 4 和 8 倍先验相关长度。对细场和两个粗场使用配对高斯系数，统计起点在自由空间时各段没有穿过零面的概率。用离散采样近似首碰，在 $[-0.4,0.4]$ 内按 0.02 的步长分别选择使两段透射率误差较小的归一化均值偏移，加入弱二次正则项。局部拟合时假设邻域共享同一偏移，最终只写回中心节点。训练不使用验证相机。参数 `--transmission-samples` 指定每条线上的偶数个随机实现，设为 0 会省略 F 和 G。

G 在有云的节点存储 $\mu_G=\mu_C+\sigma_f\delta_G$，保留 C 的真空掩码。渲染 G 只上传一张 `average_calibrated_L1` 均值纹理。旧版六组资产需要重新烘焙才包含该通道。可以在 Mogwai 控制台调用 `set_cloud_lod("averageCalibrated")`。

比较 C 和 G 可以隔离固定核下的校正收益。比较 F 和 G 衡量校正后整套核拟合的影响，其中包含振幅、相关长度和方向性，无法单独归因于各向异性。`paired_noise_corrected_g_minus_f` 报告两组扣除采样噪声后的 MSE 之差及按随机种子配对的 jackknife 标准误。正值表示 F 误差更低，负值表示 G 误差更低。

## 读数约定

验证脚本输出 `metrics.json` 和 `cloud.npz`。相机方向的透射率是无首碰的射线比例。太阳方向透射率使用长焦相机近似平行光，测量整个云层的遮挡。首碰 CDF 的绝对差按世界距离积分，未命中统一截断在远界。独立的细场预采样确定两幅图各自的云区，报告同时提供全图误差。光照使用当前 GPIS 的常量云反照率和漫反射多次反弹。时间包含逐帧 GPU 结果同步回读。
