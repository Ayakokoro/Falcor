# 双颜色 V 形槽板

[GroovedPlate.pyscene](GroovedPlate.pyscene) 可直接在 Falcor 中加载。场景包含一个封闭的三角网格，尺寸为 2 × 1.2，板厚 0.24。50 道 V 槽沿 Z 轴延伸，槽距 0.04、深 0.02、坡度 45°。两个坡面在每个槽底相接，没有水平平台。相机从 +Y 俯视，画面向右为 +X。槽底左侧为纯蓝，右侧为纯红，板底和四周为灰色。

## 运行

使用已编译的 Falcor Python 环境，在仓库根目录执行

```powershell
$bin = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$bin;$env:PATH"
$env:PYTHONPATH = "$bin/python;$env:PYTHONPATH"
python Scene/GroovedPlate/Validate.py --rebake
```

结果位于 `build/GroovedPlate/compare.html`。可省略 `--rebake` 复用 VDB。修改几何参数后，运行 `python Scene/GroovedPlate/Generate.py` 重新生成 OBJ 和三色反照率贴图。生成器检查每条有向边是否有唯一的反向配对边。

在 Mogwai 中打开 [RenderGPIS.py](RenderGPIS.py) 可直接查看带噪声材质的首碰反照率。使用 32 × 20 画幅重现实验。需要切换材质时，在控制台执行

```python
gp = m.getGraph("GroovedPlate").get_pass("GPIS")
gp.set_properties({"sdfLOD": "filtered", "sdfMaterialMode": "mean"})
gp.set_properties({"sdfLOD": "filtered", "sdfMaterialMode": "coupled"})
gp.set_properties({"sdfLOD": "filtered", "sdfMaterialMode": "stochastic"})
```

## 五维联合材质和 GGX

用 Mogwai 打开 [RenderBSDF.py](RenderBSDF.py) 可查看带反弹的槽板。蓝坡为光滑金属，粗糙度为 61/255，金属度为 1。红坡为粗糙非金属，粗糙度为 194/255，金属度为 0。在仓库根目录执行

```powershell
python Scene/GroovedPlate/ValidateBSDF.py --samples 1024 --rebake
```

打开 `build/GroovedPlate/bsdf/compare.html` 查看四组相机与光源对照。目录还包含生成的贴图、VDB、线性 HDR 数组和 `metrics.json`。主实验使用 313³/27³ 几何节点和 312³/26³ 材质单元。参考通过 GBufferRT 取得原始三角形首碰法线、位置和 UV，用独立的双精度 GGX 计算方向光响应。光源均高于斜面，槽面之间无遮挡。对比时关闭天空和间接光，在中心 14 × 10 像素统计线性 RGB 误差。

烘焙其他纹理网格时调用

```python
f.bake_mesh_sdf(mesh, output, 313, material=True, material_noise=True,
                albedo=base_color, roughness_map=roughness, metallic_map=metallic,
                samples_per_cell=128, fit_lod=True, coarse_resolution=27, moment_fit="surface")
```

命令行对应 `--material --material-noise --roughness-map R.png --metallic-map M.png`。两张额外的贴图使用相同 UV，读取 8 位灰度或红通道的线性值。只有基础色做 sRGB 解码。每层以 RGB、粗糙度、金属度为顺序拟合五维 logit 向量与 5 × 5 残差协方差。每个占用单元的下三角因子有 15 个数。GPU 将其打包为四个 `float4`。同一处命中的方向光求值和间接反弹共享一次联合材质采样。独立射线之间不保持残差纹理的位置相关性。

| 参数 | 效果 |
| --- | --- |
| `sdfBSDF="auto"` | 带参数贴图的资产用 GGX，旧 RGB 材质用 Lambert |
| `sdfBSDF="ggx"` | 优先用烘焙参数，缺失时取常量 |
| `sdfBSDF="ggxFixed"` | 使用 `sdfRoughness` 和 `sdfMetallic` 常量，默认 0.5 和 0 |
| `sdfBSDF="lambert"` | 仅用基础色做漫反射 |
| `sdfPrimaryRM=True` | 红、绿通道显示粗糙度、金属度 |
| `sdfDirectOnly=True` | 为开启方向光的 LOD 资产单独计算直接光，背景黑色另设 `sdfSunSkyScale=0` |

不透明反射模型使用各向同性 GGX、Smith 高度相关遮蔽和 Schlick Fresnel，非金属法向反射率为 0.04。微表面宽度取 `max(roughness², 0.0064)`。漫反射项在入射和出射方向都乘以菲涅耳透过比例。间接反弹使用余弦半球与 GGX 可见法线的混合采样。几何法线直接取 GPIS 随机梯度，避免将几何方差再加进粗糙度。

独立的八种材质条纹实验使用 105³/27³ 几何节点，验证用相同随机种子分别输出 RGB 和两个标量，逐样本核对深度并组装五维向量。参考对一个双线性过滤的纹理周期均匀积分。该实验检验通道相关性，主槽板实验检验高光随视角的变化。

### 槽板实测

1024 spp 的方向光实验得到下列中心区域均值，单位为线性 HDR。联合采样和几何耦合在这块板上非常接近，因为坡向已经解释了绝大部分材质变化。

| 相机与方向光 | 通道 | 三角网格 | 细层 | 粗层平均材质 | 粗层五维联合采样 |
| --- | --- | ---: | ---: | ---: | ---: |
| 右视右光 | 蓝 | 6.83942 | 6.83003 | 0.13838 | 1.06755 |
| 左视左光 | 红 | 0.28735 | 0.28730 | 0.13805 | 0.21103 |
| 俯视右光 | 蓝 | 0.00665 | 0.00666 | 0.08650 | 0.30677 |
| 右视左光 | 蓝 | 0.00118 | 0.00118 | 0.07848 | 0.09007 |

作为对照，固定两坡为同一紫色金属后，右视右光下蓝通道均值从网格的 3.41975 变为粗层的 0.54644。粗层的首碰几何会显著削弱定向高光，在偏离镜面方向时也会引入额外亮度。八材质条纹在 512 spp 下的五维 logit 协方差相对误差为 0.50%，RGB 与两个标量间的交叉协方差相对误差为 0.59%。因此评估时需要同时看材质统计量和视角相关辐射亮度。

## 局部材质噪声

在上面的 Python 环境中运行 `python Scene/GroovedPlate/ValidateNoise.py --rebake`。打开 `build/GroovedPlate/noise/compare.html` 切换单样本和累积结果。数据在同目录的 `metrics.json`。使用 `--skip-benchmark` 可跳过独立的耗时测试。

- 原始槽板用坡向区分蓝色和红色。另一组使用相同网格，在两个坡面沿槽方向贴相同的四彩条纹，每个粗单元包含一个周期。要在 Mogwai 里看第二组，运行验证后把 `sdfFile` 切换为 `build/GroovedPlate/noise/plate-surface-stripes.vdb` 的绝对路径。
- 烘焙时对带 UV 贴图的网格指定 `--material --material-noise`，或在 `falcor.bake_mesh_sdf` 中传入 `material=True, material_noise=True`。默认关闭噪声烘焙。每层都用对应的几何均值场独立回归。启用后，即使不拟合位置项，几何项也使用 XYZ 模式的正则化，减小未充分观测的梯度与纹理偶然相关引起的外推误差。比较采样效果应在同一份烘焙上切换模式。
- 对面积权重为 $w_j$ 的样本，以 $r_j=\operatorname{logit}(A_j)-u_0-WX_j$ 表示拟合后的 RGB 残差。$X_j$ 包含几何场值和梯度残差，也可包含局部位置。由加权中心矩得到 $LL^T=\sum_j w_j r_j r_j^T/\sum_j w_j$。拟合截距使加权残差均值为零。VDB 用 `mat_noise_diag` 和 `mat_noise_lower` 存储下三角因子的六个数，粗层加 `_L1`。GPU 每个有材质的单元增加两个 `float4`，共 32 字节。
- `coupled` 计算 $\operatorname{sigmoid}(u_0+WX)$。`stochastic` 在同一命中点计算 $\operatorname{sigmoid}(u_0+WX+Lz)$，其中 $z\sim\mathcal N(0,I_3)$。有材质的旧 VDB 自动退回 `coupled`，`auto` 根据烘焙元数据选择是否加入噪声。几何求交与法线采样均保持原样。噪声只描述单次命中的通道协方差，不保留两次命中之间的纹理空间相关性。
- 验证使用 GBufferRT 的真实三角网格首碰 UV，在线性空间对同一张纹理做双线性取样。协方差误差是 logit RGB 协方差差值的 Frobenius 范数除以网格参考矩阵的范数。图像误差按中心区域的累积线性 RGB 计算。两种 GPIS 模式使用相同种子逐帧核对深度。320 × 200 的 GPU 测量只计首碰反照率 Pass，交替运行两种模式，不包含读回。

在 RTX 4060 Laptop GPU 上用 D3D12 渲染 1024 spp，四彩条纹的 logit RGB 协方差相对误差从 98.87% 降到 0.45%，线性 RGB 图像 MAE 从 0.03928 降到 0.01063。原始红蓝槽板上两种模式的配对 RGB 均方根差为 0.00143，协方差相对误差均约为 48.4%。坡向已经能解释原始纹理的主要变化，额外的材质残差无法修正首碰坡度分布的误差。网格参考在单帧内共享相机抖动，像素宽度接近一个纹理周期时会发生明显的采样混叠，应以累积结果比较平均外观。

## 比较方法

- 全板和剖面预览使用原始网格的 PathTracer。其余图片只显示首碰反照率，排除光照和阴影。先在线性 RGB 中累积，再转 sRGB 显示。
- 细场有 313³ 个几何节点，粗场有 27³ 个节点，材质分别为 312³ 和 26³ 个单元。烘焙域边长 2.08。粗单元宽 0.08，正好横跨两道槽。每个被表面穿过的单元以 128 个表面样本为目标。
- 相机距离 100，焦距 1500 mm，感光面高度 24 mm。俯视时板顶一个像素宽 0.08。原网格通过 GBufferRT 获取 UV 和命中位置，根据贴图的恒色区域取色，将抖动后的命中点按帐篷滤波权重分配到附近的像素。GPIS 使用相同宽度的帐篷滤波，采样序列独立。
- 各方法直接在 32 × 20 下渲染。每张图使用 1024 spp，统计中央 18 × 10 个像素，避开外壁。平均反照率按命中次数归一化。报告中的 RGB MAE 按像素比较与原网格的线性颜色差异。

俯视时蓝、红坡面投影面积相同，期望的线性 RGB 为 (0.5, 0, 0.5)，显示为 sRGB (188, 0, 188)。每个粗格直接存面积平均颜色也会产生紫色。检查几何耦合时还应看单次命中红蓝差值的分布和斜视结果。相机从右侧偏转约 26.6° 时，朝向右方的蓝色左坡占可见投影约 75%，从左侧看则相反。

## 表面矩拟合

| 文件 | Python 参数 | 粗层参数 |
| --- | --- | --- |
| `plate-acf.vdb` | `moment_fit="none"` | 原标量 ACF 核 |
| `plate-gradient.vdb` | `moment_fit="gradient"` | 保留 ACF 振幅，拟合梯度协方差 |
| `plate-surface.vdb` | `moment_fit="surface"` | 用表面样本拟合振幅和梯度协方差，作为本例默认值 |

命令行可在 `MeshSDFBake --fit-lod` 的基础上添加 `--moment-fit surface`。旧资产与默认烘焙选项仍可使用。三个文件各自用跨层、跨主轴的最小相关长度决定统一世界步长 Δ = 0.5 ℓ_min。

烘焙时把三角形裁剪到粗单元，按表面积均匀采样，以面积乘三线性权重将样本分给相邻节点。表面残差 g = −μ，梯度残差 d = n − ∇μ，n 为朝外单位面法线。拟合 σ² = Var(g) + σ₀² 和 C = Cov(d) + (σ₀/ℓ₀)² I。设 C 的特征值为 λᵢ，Q 沿相应主轴的特征值为 λᵢ/σ²，并限制相关长度，避免零特征值导致无限支撑。无观测的节点沿用 ACF 核。这里细场振幅 σ₀ 为零。

沿单位射线方向 r 先插值 rᵀQr，再取倒数平方根。每段仍用三次 Hermite 多项式求交。命中点使用该段的实际斜率对横向梯度做条件采样，材质读取归一化前的同一次梯度。槽板内部两侧法线的 X 分量为 ±1/√2，故 σ²Qxx 的目标约为 0.5。它只约束局部二阶矩，无法保证首碰颜色的完整分布与双坡完全一致。

## 本场景的验证结果

以粗网格中心线 x = z = 13 为例，在节点 y = 14 和 15 之间求 μ = 0 的位置，按渲染器的方式分别插值 σ 和 Q。下表中的斜视 MAE 是左右两张图的 RGB MAE 均值。视角色差定义为左视红色均值减右视红色均值，原网格为 0.4978。

| 拟合 | 世界步长 Δ | 中心 σ | 中心 ℓx | 中心 σ²Qxx | 视角色差 | 斜视 MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 标量 ACF | 0.006667 | 0.003337 | 0.04417 | 0.00571 | 0.0231 | 0.1582 |
| 保留 σ，拟合 Q | 0.001948 | 0.003337 | 0.00459 | 0.52737 | 0.3773 | 0.0402 |
| 表面拟合 σ 和 Q | 0.002951 | 0.004376 | 0.00619 | 0.49969 | 0.3643 | 0.0445 |

两种表面拟合在相邻节点上都得到约 0.4996 的 σ²Qxx。保留原振幅时两个节点的 σ 差别较大，分别插值 σ 和 Q 后再相乘会带来偏差。表面联合拟合在中央更接近目标方差，保留原振幅则在本次斜视图上得到略小的颜色误差。
