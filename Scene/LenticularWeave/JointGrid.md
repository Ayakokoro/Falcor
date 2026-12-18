# 三维稀疏几何与材质联合网格

织物上有 400 道主褶皱。朝左和朝右的坡面使用不同印花，背面为深蓝色。把多个褶皱压进同一个体素后，只看平均颜色会同时看到两幅图案。这个实验把两组几何统计量、颜色如何随几何变化的回归系数和剩余的颜色协方差，一起烘焙到三维网格中。首碰处用这一次求交得到的几何来决定颜色。

![每格四道主褶皱时，细网格、平均色、独立位置材质、Lattice 联合拟合与 Macrofacet 联合拟合的四视角对照](JointComparison.png)

图中 B 投影表示输出颜色在两幅原始印花模板之间的位置。数值越大，颜色越接近右侧观察时出现的图案。侧视时比较第三、四列，可以看到引入几何耦合后的变化。

## 在 Mogwai 中查看

在 Falcor 根目录启动。两个 GPIS 渲染图只需要相机与各自加载的同一份 `.gpis` 资产。[平面方向材质对照](FlatWeave.md) 另加载包含两幅印花的 PNG 和拟合参数。三个图都不需要源三角网格。

```powershell
.\build\windows-vs2022\bin\Release\Mogwai.exe --script .\Scene\LenticularWeave\RenderJoint.py
```

在图选择器中切换 **Lattice**、**Macrofacet** 和 **Flat sheet**。在 GPIS Pass 面板里，**Sparse 3D material** 选择平均色、联合颜色或附加残差噪声。Lattice 的 **Directional spacing bound** 默认关闭。三个图共享相机，控制台函数会清除累积。

```python
joint_lod(101)                # 201、101、51 是 X 方向的节点数
joint_view(-45)               # 0 正面，45 另一侧，180 背面
joint_material(0)             # 线性 RGB 平均值
joint_material(1)             # 几何条件颜色，默认
joint_material(2)             # 几何条件颜色 + 相关的 RGB 残差
joint_lighting(True)          # 开启直射光，False 恢复首碰反照率
joint_ray_spacing(True)       # 只影响 Lattice
joint_show("Flat")            # 平坦均值面，使用当前档位的印花
flat_lod(800)                 # 仅平面改用原始印花
joint_show("Lattice")         # 也可用 "Macrofacet"
```

默认从 201 档的 −45° 开始。建议先看 101 档的侧视和背面，分别切换 `joint_material(0)` 和 `joint_material(1)`。这个版本由用户选择单个网格，没有按距离自动切换或流式更新 clipmap。

## 从普通网格烘焙

使用一个有一致外向绕序、封闭、带 UV 的三角网格，以及一张共享的 albedo 纹理。支持从 OBJ 材质找到纹理，也可用 `--albedo` 明确指定。预处理需要 Release 版 `MeshSDFBake`、Blosc、Python、NumPy 和支持 `cg(rtol=...)` 的 SciPy。渲染不需要这些 Python 数值库。

```powershell
cmake --build build/windows-vs2022 --config Release --target MeshSDFBake LatticeGPISPass --parallel 6
$env:OPENBLAS_NUM_THREADS = "1"
python scripts/JointGPIS.py Scene/GroovedPlate/GroovedPlate.obj build/JointGrid/Plate.gpis -r 65 --fine-resolution 193 --lod 33 17 --samples-per-cell 32
```

生成 `Plate.gpis`、`Plate-33.gpis` 和 `Plate-17.gpis`。在 Mogwai 控制台中可用 `joint_lod("D:/projects/Falcor/build/JointGrid/Plate.gpis")` 加载。相机仍保留在原位置，不同尺度或位置的物体需要重新取景。

| 参数 | 含义 |
| --- | --- |
| `-r N` | 每轴 N 个节点、N−1 个体素。通用烘焙器采用立方包围盒。 |
| `--fine-resolution M` | 细 SDF 的节点数，默认 $2N-1$，要求 $M>N$。 |
| `--lod` | 额外的较粗分辨率。每一级都从同一细 SDF 和同一批表面点重新拟合。 |
| `--samples-per-cell` | 每个含表面的裁剪体素的目标采样数量，默认 32。每个裁剪片至少一个，向上取整后实际数量可能更多。 |
| `--padding-fraction` | 为网格包围盒保留的相对边距，默认 0.08。 |
| `--band` | 烘焙保留带宽，默认 $4\sigma$。渲染八叉树默认 $3\sigma$，不能超过烘焙带宽。 |
| `--ridge` | 对 8 个回归系数的岭正则，默认 0.0005。截距单独求解。 |

`MeshSDFBake --joint-samples` 复用原有网格导入、BVH 和 SDF 计算。它把三角形裁剪到体素内，在裁剪多边形的三角扇上按面积分配样本，使用平方根重心变换均匀撒点。临时 `JSM1` 同时包含细 SDF 和 10 个浮点数组成的表面记录 $(p,n,A,\mathrm dS)$。颜色先解码到线性空间。需要复用观测时，可以将以下两步拆开。

```powershell
.\build\windows-vs2022\bin\Release\MeshSDFBake.exe Scene/GroovedPlate/GroovedPlate.obj build/JointGrid/Plate.jsm --joint-samples -r 193 --material-resolution 64 --samples-per-cell 32 --padding-fraction 0.08
python scripts/JointGPIS.py build/JointGrid/Plate.jsm build/JointGrid/Plate.gpis -r 65 --lod 33 17
```

## 参数如何得到

### 几何分解

设 $h$ 是当前层的世界体素宽度，$\mu$ 是低通滤波后在目标分辨率三线性重建的均值，$f_m$ 是用 $\min(2N-1,M)$ 个节点得到的中间层。低通在原始细网格上完成。当目标与源体素宽度比为 $r$ 时，高斯标准差取 $0.35\sqrt{r^2-1}$ 个细体素。三角形表面样本 $p_j$ 处，细 SDF 值为零，梯度取外向几何法线 $n_j$。两个尺度的观测量是

$$
g_S=-f_m(p_j),\quad d_S=n_j-\nabla f_m(p_j),\qquad
g_L=f_m(p_j)-\mu(p_j),\quad d_L=\nabla f_m(p_j)-\nabla\mu(p_j).
$$

因此 $g_S+g_L=-\mu(p_j)$ 且 $d_S+d_L=n_j-\nabla\mu(p_j)$。均值和中间层梯度均对各自的三线性插值直接求导。节点 $i$ 的权重为 $w_{ij}=\mathrm dS_j N_i(p_j)$，其中 $N_i$ 是三线性基函数。以下 $\mathbb E_i$ 和 $\operatorname{Cov}_i$ 按这些权重归一化。

对 $k\in\{S,L\}$，用局部矩拟合

$$
\sigma_{ik}^2=\max(\mathbb E_i[g_k^2],\sigma_{\min}^2),\qquad
Q_{ik}\simeq\operatorname{Cov}_i(d_k)/\sigma_{ik}^2 .
$$

$Q$ 为三维对称正定精度矩阵。通用烘焙器中 $\sigma_{\min}=0.008h$，把精度矩阵的特征值限制在 $[1/\ell_{\max}^2,1/\ell_{\min}^2]$。短尺度长度范围为 $[0.08h,h]$，长尺度为 $[0.15h,2h]$。这些是稳定拟合的经验范围。两个分量的独立性和局部平稳只用于近似统计量，不能保证匹配完整首碰分布。

**织物的已知几何**　细波小于常规距离网格可解析的尺度。`BakeJoint.py` 对此资产使用已知的厚板均值 $\max(y,-0.02-y)$，按褶皱接缝分解主波和细波，由波长范围限制未观察方向。印花、位置、斜率来自裁剪后的实际 OBJ 表面点。用 $|n_y|\mathrm dS$ 做高度场的投影面积权重，保留正面和背面，排除侧壁。域侧面由包围盒截断。因此这个特例可以检验材质在多道褶皱合并后的表现，不能据此推断普通 SDF 能解析同样细的波形。

### 条件材质与插值校正

令 $\phi_j=(g_S/h,d_S^\top,g_L/h,d_L^\top)^\top$，$u_j=\operatorname{logit}(\operatorname{clamp}(A_j,10^{-5},1-10^{-5}))$，逐通道计算。先解每个节点上的多元回归

$$
(u_i^{\rm loc},B_i)=\arg\min_{u,B}
\mathbb E_i\!\left[\|u_j-u-B\phi_j\|^2\right]+\lambda\|B\|_F^2 .
$$

$B_i$ 是 $3\times8$ 矩阵。两个很近的表面可能对同一节点有贡献。直接插值局部截距会对颜色再次平滑。为此固定 $B_i$，将渲染时实际使用的插值写入目标，重新求出全部截距 $u_i$。定义 $P_{ji}=N_i(p_j)$，$W_{jj}=\mathrm dS_j$，$D_{ii}=\sum_j W_{jj}P_{ji}$，$y_j=u_j-\sum_iP_{ji}B_i\phi_j$。每个通道求解同一稀疏系统

$$
(P^\top WP+0.005D)\,u=P^\top Wy+0.005D\,u^{\rm loc}.
$$

只保留有观测的节点。每个节点至多与含自身的 27 个邻居共享样本。对 $r_j=y_j-\sum_i P_{ji}u_i$ 重新估计 $\operatorname{Cov}_i(r)$，存其带小对角正则的 Cholesky 下三角因子 $L_i$。独立材质对照令 $B_i=0$，从局部 logit 均值出发做同样的插值校正。另存的线性 RGB 平均色为 $\mathbb E_i[A]$。

## 三维布局与稀疏性

`JGP1` 是单对象的 `.gpis` 变体。坐标顺序为 XYZ，文件内 X 变化最快。每个 $4^3$ **节点**块用 20 字节记录第一个紧凑索引、64 位活动掩码和 64 位非活动内部掩码。检索时统计当前位之前的活动位数就能得到同一个节点的两个地址。几何和材质各自连续存储，八叉树分类和射线遍历只读几何。加载器分批解压上传，无需展开为稠密 GPU 三维纹理。

| 每个活动节点 | 内容 | 字节 |
| --- | --- | ---: |
| 几何，16 个 FP32 | $\mu,\sigma,\theta$、最短长度下界，以及两个 $Q$ 各 6 项 | 64 |
| 材质，36 个 FP16 | 平均色 3、截距 3、回归系数 24、$L$ 的下三角 6 | 72 |

$\sigma=\sqrt{\sigma_S^2+\sigma_L^2}$，$\theta=\operatorname{atan2}(\sigma_L,\sigma_S)$。分开插值 $\sigma,\theta$，再用 $\sigma\cos\theta,\sigma\sin\theta$ 恢复两个幅值。张量直接按三线性权重插值，保持正定。

对所有符号混合或任一角点满足 $|\mu|\le b\sigma$ 的体素保留八个角点，也保留有表面观测的节点。缺少观测的邻接节点使用最近的有观测三维节点的统计量，均值仍使用当前位置原值。其余节点仅保留内外符号，将背景均值设成 $\pm(b+1)\sigma_{\rm bg}$。同号且都在带外的角点对应的 $\mu-b\sigma$ 或 $\mu+b\sigma$ 由三线性权重保持符号。带宽本身仍属于统计截断，不保证零漏交。

| 资产 | 节点数 | 活动比例 | 参数和页目录 MiB | 同字段稠密 MiB | 压缩文件 MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 织物，每格 2 道主褶皱 | 201 × 5 × 126 | 100% | 16.49 | 16.42 | 6.21 |
| 织物，每格 4 道 | 101 × 5 × 64 | 60% | 2.53 | 4.19 | 1.20 |
| 织物，每格 8 道 | 51 × 5 × 33 | 60% | 0.66 | 1.09 | 0.32 |
| 凹槽板 | 257³ | 1.44% | 36.98 | 2201.60 | 13.40 |

统计不含八叉树、Macrofacet 上界、帧缓冲和烘焙临时数据。薄织物最细一档几乎没有远离表面的区域，页目录反而增加了约 64 KiB。凹槽板在 16,974,593 个节点中保留 244,722 个，使用 `-r 257 --fine-resolution 385 --samples-per-cell 12` 复现。离线的细 SDF 和低通中间结果仍需要稠密存储。

## 渲染

沿单位射线方向 $\omega$，第 $k$ 个分量的局部长度为 $\ell_k(x,\omega)=(\omega^\top Q_k(x)\omega)^{-1/2}$。两个分量使用独立的随机格点和各自的固定格距，默认 $\Delta_k=0.5\,\ell_{k,\min}$。两个分量在同一段的端点处求值和求导，相加后仍只求一条三次 Hermite 多项式的根。沿用 Renewal+、跨体素端点复用和 $1^3$ 叶节点的稀疏八叉树。为单核设计的自适应预测和固定双层近似在这里关闭。

命中后从相同端点求出长尺度分量 $G_L$ 和沿射线导数。按各自的 $Q$ 补采样横向梯度，保留法线归一化之前的原始值。用

$$
G_S=-\mu-G_L,\qquad \nabla G_S=\nabla F-\nabla\mu-\nabla G_L
$$

恢复另一组特征。代入训练时相同的 $\phi$，在命中位置 $p$ 插值系数并求颜色

$$
A(p)=\operatorname{sigmoid}\!\left[
\sum_i N_i(p)\left(u_i+B_i\phi+L_i z\right)\right].
$$

模式 1 取 $z=0$，模式 2 为同一个命中点的八个角点共用一次 $z\sim\mathcal N(0,I_3)$。模式 0 直接插值线性平均色。所有模式使用同一首碰。RGB 残差只建模同点的通道相关性，未建立跨射线共享的三维随机实现。此版本不联合拟合粗糙度和金属度。

**可选格距**　设 $U_k$ 的每个元素是所有节点对应精度元素的绝对值最大值。三线性权重非负，所以 $\omega^\top Q_k(x)\omega\le |\omega|^\top U_k|\omega|$。开启 `joint_ray_spacing(True)` 后，用全局最短长度和 $0.999/\sqrt{|\omega|^\top U_k|\omega|}$ 两者中较大的值乘 0.5。每条射线内部的格距不变。这个界约束方向相关长度，无法保证改变格距后每次噪声实现或首碰完全相同。

**Macrofacet**　同一份参数用于固定上界 Delta Tracking 和 Lambert 着色。局部梯度统计使用 $Q_{\rm eff}=\cos^2\theta\,Q_S+\sin^2\theta\,Q_L+\nabla\theta\nabla\theta^\top$。每个 $4^3$ 体素块为不同的 $\mu/\sigma$ 下界预计算四个固定上界。渲染时用区间的保守下界选取合适的速率，在碰撞点用局部条件统计恢复分量和颜色。这里没有混用解析光学厚度积分。

## 复现实验

在 Falcor 根目录，先按上文编译。以下命令使用随场景提供的 OBJ。第一步可只执行一次，得到 5,514,894 个观测，包含裁剪得到的边壁样本。织物有已知的均值，`-r 5` 仅用于此夹具的临时数据头与小型占位距离场，不能代替通用网格的细 SDF。

```powershell
$release = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$release;$env:PATH"
$env:PYTHONPATH = "$release/python"
$env:PYTHONUTF8 = "1"
$env:FALCOR_DEVMODE = "0"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$d = "build/JointGrid"
New-Item -ItemType Directory -Force $d | Out-Null
& "$release/MeshSDFBake.exe" Scene/LenticularWeave/LenticularWeave.obj "$d/pleats.jsm" --joint-samples -r 5 --material-resolution 200 --samples-per-cell 24 --padding-fraction 0
python Scene/LenticularWeave/BakeJoint.py --observations "$d/pleats.jsm" --output "$d/refit" --local-output "$d/refit-local"
python Scene/LenticularWeave/BakeJoint.py --observations "$d/pleats.jsm" --independent --output "$d/independent"
python Scene/LenticularWeave/TestJointGrid.py --gpu --independent "$d/independent"
python Scene/LenticularWeave/TestWeave.py --gpu
```

只想重新生成场景时，执行 `python Scene/LenticularWeave/BakeJoint.py` 即可。用 `--resolutions 201 101 51` 指定横向节点数，用 `--output` 保留现有资产。三个随附网格与 `refit` 复烘结果的 SHA-256 逐一相同。

```powershell
python Scene/LenticularWeave/ValidateJoint.py --fields "$d/refit" --local "$d/refit-local" --output "$d/final" --spp 64
python Scene/LenticularWeave/ValidateJoint.py --fields "$d/independent" --engines lattice --modes 1 --output "$d/independent-images" --spp 64
python Scene/LenticularWeave/ValidateJoint.py --fields "$d/refit" --engines lattice --modes 1 --directional --output "$d/directional" --spp 64
python Scene/LenticularWeave/ValidateFlat.py --spp 64 --lighting
python Scene/LenticularWeave/ReportJoint.py --input "$d/final" --independent "$d/independent-images" --directional "$d/directional" --flat "$d/flat"
```

打开 `build/JointGrid/comparison.html`，可切换节点数、材质拟合、几何耦合、平面方向材质、格距及顶光，并点击放大。每个验证目录有原始线性 `.npz`、显示用 PNG 和 `metrics.json`。只想查看随附网格时，单独执行 `ValidateJoint.py` 和 `ReportJoint.py` 即可，无需重新烘焙或生成其他对照。

`TestJointGrid.py` 同时检查三线性梯度、8 个回归输入、上下表面分离、稀疏页寻址、所有候选体素的角点及精度矩阵正定性。GPU 测试在删除临时源网格和纹理后，检查旋转彩色盒子六个面的颜色和距离、三个模式首碰不变、损坏文件拒绝、旧格式切换、直接光与后续反弹。

## 实测结果

分辨率 224 × 140，64 spp，随机种子 37183。用原始三角形轮廓可见区间积分作为正面和左右侧参考，背面使用网格的已知底色。排除轮廓及四个像素的边界，在内部按覆盖率归一化后，计算线性 RGB 的平均绝对误差。左右两侧各有 15,104 个像素，正面和背面各有 22,040 个。两轮验证的 72 张线性 RGBA 图逐像素一致。

### 侧视误差

下表取 $-45^\circ$ 与 $+45^\circ$ 的等权平均。前四列结果使用 Lattice，最后一列使用同一份联合网格的 Macrofacet。关闭额外的 RGB 残差噪声。

| 横向节点 | 线性平均色 | 仅位置，插值校正 | 联合，局部回归 | 联合，插值校正 | Macrofacet 联合校正 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 201 | 0.15168 | 0.15294 | 0.04771 | **0.04532** | 0.05868 |
| 101 | 0.19061 | 0.15614 | 0.11455 | **0.06986** | 0.08001 |
| 51 | 0.22220 | 0.16872 | 0.16547 | **0.10383** | 0.11083 |

### 左右方向性

把输出颜色 $C$ 投影到平面上两幅原始印花模板 $A_0,A_1$ 之间，定义

$$
p(C)=\frac{\sum_{\rm ROI}(C-A_0)\cdot(A_1-A_0)}{\sum_{\rm ROI}\|A_1-A_0\|^2},\qquad
D=p(C_{+45^\circ})-p(C_{-45^\circ}).
$$

$p$ 衡量颜色更像哪一幅模板，不直接表示几何可见概率。细网格 $D=0.84656$。以 $D/D_{\rm mesh}$ 衡量本场景的切换保留率。

| 横向节点 | 仅位置，插值校正 | Lattice 联合校正 | Macrofacet 联合校正 |
| ---: | ---: | ---: | ---: |
| 201 | 1.1% | 73.9% | 62.5% |
| 101 | 1.1% | 60.9% | 52.3% |
| 51 | 1.2% | 49.7% | 43.4% |

101 档下，保持相同几何，只用位置时，左右 $p$ 分别为 0.450 和 0.460。加入几何耦合后为 0.223 和 0.738。参考值为 0.078 和 0.924。方向切换主要来自几何耦合，插值校正改善相邻层串色。101 档的背面误差从局部回归的 0.02959 降至 0.00082。仅用位置加校正的背面误差为 0.00023，平坦背面无需额外的方向信息。

**反例与成本**　201 档正视时，线性平均色误差 0.01509，联合校正为 0.04094。正视时两组图案本来就接近等量混合。此处报告有限 spp 下的误差，包含蒙特卡洛方差。不能据此断言所有视角都获益。当前结果也未测量完整多反弹光照的保真度。

固定格距与可选按方向格距的 12 组对照中，误差指标变化最大为 0.0002643，区域平均覆盖率一致。在本机 RTX 4060 Laptop 上，101 档正视从约 170 ms/帧降到约 0.67 ms/帧，−45° 视角从约 19.7 ms/帧降到约 6.0 ms/帧。织物沿正视方向非常平缓，方向相关长度远大于全局最短长度。时间包含 Testbed 每帧开销和读回摊销，实际耗时随显卡负载而变，不能外推到各向同性资产。这些数值是实测结果，不能用作理论误差上界。
