# Renewal+ 下的 Lattice GPIS 与 Macrofacet 对照

本组实验采用 [Seyb 等的 Renewal+ 记忆模型](https://cs.dartmouth.edu/~wjarosz/publications/seyb24from.pdf#page=7)。同一射线段内保留沿途随机场的相关性。发生碰撞后，仅保留当前命中点的场值和梯度条件，下一段使用独立噪声。

* 固定同一份均值、振幅与相关长度，沿一条射线保留相关性是否改变首碰分布？
* 单条射线起点的值和梯度约束能否再现 Renewal+ 的条件统计与直射光照？
* 在原单层噪声源间距 Δ = 0.5ℓ_min 下，减少卷积次数能节约多少 GPU 时间？

执行下方命令后，打开 [离线交互报告](../../build/CorrelatedLayers/report.html)。图像、曲线和测量摘要内嵌在 HTML 中。表格另存为 `layers.csv`、`angles.csv`、`renewal-checks.csv`、`timings.csv`、`scale.csv` 与 `assets.csv`。核心 GPU 比较使用同一版 Falcor 的 `LatticeGPISPass` 与 `MacrofacetGPISPass`。格点缓存默认关闭。Macrofacet 在正均值、变振幅区域增加了体素范围检查。

在 Mogwai 中打开 [RenderGPIS.py](RenderGPIS.py) 可切换 Iris 的 Lattice、Macrofacet、FCC Cached 和 FCC Direct。FCC 还提供相关长度从 4 倍到 16 倍层距的非平稳场景，使用全局一致的三维随机场，详见 [FCC 配置与验证](../../tools/GlobalLattice/README.md#falcor-中的-fcc)。脚本会在缺少场文件时生成该场。使用现有场景的命令行入口时，可用 `python -B Scene/ChessSet/RenderGPIS.py --width 512 --samples 16 --knot-subdivisions 1` 开启格点缓存。该入口需要在 Python 路径中加入 Falcor 绑定，具体命令见文末。

## 非平稳 FCC 稀疏缓存对照

在 Mogwai 的 [RenderGPIS.py](RenderGPIS.py) 中切换 `Iris - FCC Cached - Varying 4d to 16d` 和 `Iris - FCC Sparse - Varying 4d to 16d`。两者使用同一份相关长度从 4d 到 16d 的场，d 表示层间距。稀疏模式的块边长为 4 个最细 FCC 笛卡尔格距，半带宽为 3σ。其他场景的选项见 [FCC 稀疏缓存](../TungstenGPIS/ReCache.md#fcc-稀疏缓存)。

在 Falcor 根目录运行以下同种子对照。先用很宽的带宽减少统计裁剪的影响，检验跨块、跨尺度的系数读取，再测量默认带宽下的误差与耗时。

```powershell
python -B Scene/CorrelatedLayers/ValidateSparseFCC.py --scene Iris --tile-size 4 --band 100000 --lit --require-close
python -B Scene/CorrelatedLayers/ValidateSparseFCC.py --scene Iris --tile-size 4 --band 3 --lit
```

结果按场景和参数写入 `build/FCC/Sparse`。每组 `report.json` 记录命中掩码差异、共同命中射线的首碰距离和法线夹角误差，以及建场、追踪和完整通道的 GPU 时间。`--lit` 增加光照对照。`means.npz` 保存透射率、命中条件下的平均距离和带符号法线等数组。稠密缓存超出容量时可加 `--sparse-only` 单独测量稀疏路径，此时没有配对误差。

### 稀疏 FCC 逐场裁剪与自适应跳过

`ValidateSparseFCC.py` 固定关闭逐场裁剪和自适应跳过，单独检查缓存布局。正常渲染中，启用稀疏 FCC 后这两项加速默认都开启。使用 [ValidateFCCSkipping.py](ValidateFCCSkipping.py) 按同一稀疏布局、相同种子比较四种组合。

```powershell
python -B Scene/CorrelatedLayers/ValidateFCCSkipping.py --scene DragonGPIS --width 1024 --tile-size 8 --warmup 5 --frames 11 --spp 4 --require-close
python -B Scene/CorrelatedLayers/ValidateFCCSkipping.py --scene Iris --width 128 --tile-size 4 --band 100000 --spp 8 --require-close
```

结果放在 `build/FCC/Skipping`。每组比较首碰距离、法线、透射率和两次散射光照，GPU 计时分为 FCCGenerate、可选的 FCCFlags 与 ReCacheTrace。`--timing-only` 只测光照时间。`--require-close` 复用 ValidateFCC 的逐样本阈值。见[推导和开关](../../tools/GlobalLattice/README.md#逐场裁剪与跨均值体素跳过)。

### FCC 追踪缓存与两级遍历

[ValidateFCCTraceCache.py](ValidateFCCTraceCache.py) 固定开启逐场裁剪和自适应跳过。各组重放同一批随机种子，比较首碰距离、法线、命中掩码和完整光照。对比 `pieces` 与 `bounded`、`both` 与 `all` 可分别测量单级和两级遍历下 Bernstein 范围裁剪的影响。

| `--modes` | 四面体多项式缓存 | 两级 DDA | Bernstein 范围裁剪 |
|---|---|---|---|
| `baseline` | 关 | 关 | 关 |
| `pieces` | 开 | 关 | 关 |
| `hierarchy` | 关 | 开 | 关 |
| `both` | 开 | 开 | 关 |
| `bounded` | 开 | 关 | 开 |
| `all` | 开 | 开 | 开 |
| `wave`（另开 GPU 射线重排） | 开 | 开 | 开 |

默认运行前六组。传入 `--modes all wave` 时以 `all` 为基准，检查完整光照逐样本线性 RGB，比较同一随机场下两种调度的开销。首碰预览不经过队列。多项式缓存生效时，两种调度都在散射次数耗尽后仅检查可见性。关闭多项式缓存或超出预算后，普通调度保持原有的首碰求交。`--max-scatters` 默认为 2。

比较前先核对运行日志。多项式缓存连同目录最多占 256 MiB，目录限 2²⁴ 项，超限时自动回退到卷积系数路径。只有实际启用多项式缓存和逐场裁剪时，默认开启的 `fccPieceBounds` 才生效。每次生成随机场时，GPU 将每个四面体 20 个 Bernstein 控制值的范围按立方体合并，用于细格裁剪。在 Dragon 等场景的渲染入口中，添加 `--no-fcc-piece-bounds` 可单独关闭该项。两级 DDA 还要求逐场裁剪开启且每块沿每轴至少有 4 个细格，才能按 4³ 个细格聚合。

```powershell
python -B Scene/CorrelatedLayers/ValidateFCCTraceCache.py --scene DragonGPIS --width 1024 --tile-size 8 --spp 4 --require-close
python -B Scene/CorrelatedLayers/ValidateFCCTraceCache.py --scene DragonGPIS --width 1024 --tile-size 8 --warmup 6 --frames 31 --rounds 2 --timing-only
python -B Scene/CorrelatedLayers/ValidateFCCTraceCache.py --scene Iris --width 128 --tile-size 4 --spp 8 --require-close
python -B Scene/CorrelatedLayers/ValidateFCCTraceCache.py --scene DragonGPIS --width 1024 --modes all wave --max-scatters 2 --warmup 6 --frames 31 --rounds 2 --spp 4 --require-close
```

结果位于 `build/FCC/TraceCache`。报告中的 `trace_speedup` 只比较追踪时间，`speedup` 计入每个随机场的缓存构建与分类开销。`--rounds 2` 在第二轮逆序测试各组，以减少测量顺序的影响。见 [Tungsten 场景的渲染选项](../TungstenGPIS/ReCache.md#fcc-稀疏缓存)。

队列模式下 `ReCacheTrace` 包含 `FCCCamera`、`FCCQueue`、`FCCShadow` 和 `FCCContinuation`。其中 `FCCQueue` 只统计前缀和、队列整理与下一轮计数清零。入队时的分类、原子计数和路径状态写入计入产生射线的阶段。各事件独立取中位数，比较整体性能时直接读取 `GPIS`。

## 主要结果

* **看沿线相关性。** 用 8 个等距谷底构造同一个三线性场，所有列的均值、振幅与层间距完全相同。用龙形掩模把相关长度从外部的 1 改为内部的 16。Lattice 在内外的透射率为 57.11% 与 6.58%，独立 GP 参考为 57.10% 与 6.58%，Macrofacet 为 5.23% 与 5.22%。[左右对照图](../../build/CorrelatedLayers/length-pair.png)使用 Dragon 的投影轮廓作为控制变量，原始模型另行测量。
* **看实际场景。** 在原始 Dragon、ChessSet、Statue、CoffeeMug 上，两种算法的整图透射率 RMS 差依次为 0.89、1.15、0.88、0.09 个百分点。用独立样本复测预先选出的 8 × 8 区域，Dragon 和 ChessSet 分别相差 8.28 和 6.82 个百分点。Statue 的局部差异主要来自入口处的符号约定。这些结果依赖场内仍可分辨的几何信息，不能用来证明降采样后能恢复消失的孔壁。
* **看 Renewal+ 的正确性。** 在同轴双层场上，前后层间距为 $0.125\ell$ 时，归一化直射亮度的 Renewal+ 参考值为 0.99843，原单层实测 0.99842，Macrofacet 实测 0.74979。间距增至 $4\ell$ 时两者都接近 0.75。35 组间距和角度下，原单层与 Renewal+ 参考的最大绝对差为 0.00070。
* **看求交时间。** 在 RTX 4060 Laptop 上，开启 `latticeKnotSubdivisions=1` 后，Iris、Dragon、ChessSet、Statue 的主射线 Pass 加速 1.50 到 2.20 倍。同一随机种子下，命中与否发生变化的比例最高为 0.00763%。这项近似保留噪声源格距和分段三次求根。若可接受局部消光模型，Macrofacet 的 Delta Tracking 在三个原始资产上都更快。只提前结束阴影求根在 18 个配置中有 17 个变慢。

## 受控实验如何排除其他因素

### 一条射线上的多个潜在遮挡

设随机场 $F(t)=\mu(t)+\sigma G(t)$，$G$ 是方差为 1 的平稳平方指数过程，$k(s,t)=\exp[-(s-t)^2/(2\ell^2)]$。以 $F>0$ 表示空隙。`Sweep.py` 只创建一个物体，沿轴向的 $\mu/\sigma$ 线性经过 $8,a,8,a,\ldots,8$，相邻谷底间距 $d$，记 $q=d/\ell$。层与层之间保持同一组随机系数。每条射线记录一次首次进入距离，由此得到穿过前 $1,\ldots,16$ 层的生存曲线。32 组参数产生 512 个读数，同组读数共享样本。

谷底的联合生存概率为

$$
T_N^{\rm nodes}=\Pr[X_1>-a,\ldots,X_N>-a],\quad
X\sim \mathcal N(0,K),\quad K_{ij}=\exp[-(i-j)^2q^2/2].
$$

`Reference.py` 在 CPU 上分解整个协方差矩阵采样，完全独立于两套着色器。$a=0,N=2$ 时另有解析核对 $T_2^{\rm nodes}=1/4+\arcsin(\exp(-q^2/2))/(2\pi)$。用 $\phi,\Phi$ 表示标准正态密度及其分布函数。设无量纲斜率 $\beta=2(8-a)/q$，$r(\beta)=\phi(\beta)/\beta-\Phi(-\beta)$。沿斜坡，场值与随机导数独立。把沿均值反方向穿越的 Rice 强度积分可得每个半坡的预期反向穿越数 $r(\beta)[\Phi(8)-\Phi(a)]$。如果所有谷底均为空隙但连续射线在中间进入了实心区，必有至少一次这样的反向穿越。因此

$$
0\le T_N^{\rm nodes}-T_N^{\rm continuous}\le
2N r(\beta)[\Phi(8)-\Phi(a)].
$$

该界仅针对连续 GP 与谷底判定之间的离散化误差。有限样本误差、格点卷积截断误差和 Hermite 插值误差另计。入口定在 $+8\sigma$，起点位于内部的尾概率小于 $10^{-15}$。

局部模型用当前点处的下穿强度除以空隙概率得到风险率。下降半坡和上升半坡分别积出 $(1+r)\log[\Phi(8)/\Phi(a)]$ 与 $r\log[\Phi(8)/\Phi(a)]$，故

$$
T_N^{\rm local}=\left[\frac{\Phi(a)}{\Phi(8)}\right]^{N(1+2r)}.
$$

陡坡且 $q\ll1$ 时，联合概率趋于 $\Phi(a)$，局部模型则接近 $\Phi(a)^N$。若同一段射线上只有一次明确的穿越、每层几乎确定，或相邻谷底基本独立，差异可能很小。把每层拆成独立物体会消除本实验要测的记忆。

`Stencil.py` 取现有 Dragon 的均值负集投影，生成独立的合成物体。每个物体包含八个谷底，归一化高度都是 $a=0.5$。射线近乎平行于 z 轴，主射线显示 $T=1-\mathrm{coverage}$，用相同的 sRGB 编码。统计时轮廓两侧各向内剔除 3 格，整图保留全部像素。

* `--length-mask` 的每列均值逐字节相同，层间距固定为 2，振幅为 1。龙形只存于 XY 相关长度纹理内，沿 z 方向保持不变。内部相关长度为 16，外部为 1，对应 $q=0.125$ 和 $q=2$。即使在过渡带内斜率 $\beta$ 也至少为 7.5，单层的局部透过率几乎相同。全局格距为 0.5，内部相当于 $\ell/32$。这组同时展示了用最短长度确定全局格距的计算代价。
* 默认模式固定相关长度为 16，内部 $q=0.125$，外部 $q=4$，仅改变等宽谷底的中心位置。轮廓处插值会改变局部均值剖面，在 Macrofacet 图中也会出现亮边。该版本另做关闭八叉树的对照。

`Render.py` 生成另一份有轮廓、孔洞、扭转和不同表面高度的 16 层三维叶片，使用斜视相机与 Lambert 光照。上述场景都保留了原始谷底，实验不能证明降采样能重建已经丢失的孔壁。

`IrisReference.cpp` 直接读取实际网格的量化均值，用独立的一维连续 SE 展开 $G(u)=\exp(-u^2/2)\sum_j Z_j u^j/\sqrt{j!}$（$u$ 是从物体中面量起的有符号距离除以 ℓ）验证主射线。级数截至 30 阶，只用于 CPU 参考。固定其余变量后将 $Z_0$ 积掉，同时比较二值样本。参考不覆盖完整路径追踪。

### 让相关性变号的单独对照

`SignedControl.py` 在独立输出目录里重跑已有的 `Scene/Checkerboards/CheckSignedLayers.py`，使用 64 × 64、512 spp。该测试基于原有的带符号 VDB 扩展。对局部平稳噪声 $G$ 和沿当前射线共享的独立标准正态 $Z$，在两个谷底分别取

$$
X_i=\sqrt{1-w_i^2}\,G(t_i)+w_i Z.
$$

两处相距约 $25\ell$，局部噪声间的相关可以忽略，故 $\rho\approx w_1w_2$。两个谷底的均值都是 0，联合透过率的双点极限为 $1/4+\arcsin(\rho)/(2\pi)$。令 $w_1=0.9$ 而 $w_2$ 从 $0.9$ 变到 $-0.9$，两处局部统计不变，联合概率改变。这里用到了额外的共享高斯分量，普通单个平方指数核的场值协方差始终非负。

### Renewal+ 的起点条件

**定义**

令 $p$ 为最近一次 GPIS 命中点，$\mathbf g=\nabla F(p)$ 为归一化前的场梯度，$\omega$ 为单位出射方向。保留的局部几何状态为 $F(p)=0$ 与 $\mathbf g$。在当前一维实现中，新射线 $\mathbf x(t)=p+t\omega$ 满足

$$
F(\mathbf x(0))=0,\qquad
\left.\frac{dF(\mathbf x(t))}{dt}\right|_{t=0}=\omega^\top\mathbf g.
$$

将 $F(\mathbf x(t))=\mu(\mathbf x(t))+W(t)$ 代入，得到噪声项的两项约束

$$
\mathbf y =
\begin{bmatrix}
-\mu(p)\\
\omega^\top(\mathbf g-\nabla\mu(p))
\end{bmatrix}.
$$

$W$ 包含振幅。对分段三线性的均值场，起点导数取沿出射方向的单侧导数。这里保留梯度的长度。将用于 BSDF 的单位法线直接代入，会改变第二项的数值。

**推导**

记 $W(t)=\mathbf w(t)^\top\boldsymbol\xi$，$\mathbf w(t)$ 是固定格点卷积权重，$\boldsymbol\xi$ 是每段重新抽取的标准高斯系数。记 $B$ 的两行为 $\mathbf w(0)^\top$ 和 $\mathbf w'(0)^\top$。满行秩时，条件化可写为

$$
\boldsymbol\xi'=\boldsymbol\xi+B^\top(BB^\top)^{-1}(\mathbf y-B\boldsymbol\xi).
$$

左乘 $B$ 即得 $B\boldsymbol\xi'=\mathbf y$。令 $P=I-B^\top(BB^\top)^{-1}B$，则 $P=P^\top=P^2$，条件协方差为 $\mathbf w(s)^\top P\mathbf w(t)$。同段的所有求值都使用同一份 $\boldsymbol\xi'$，跨体素不重置。

以平稳各向同性平方指数核为例，令 $u=t/\ell$，$G(u)=W(t)/\sigma$，$r=G(0)$，$b=G'(0)$。连续核下，给定起点观测后

$$
m(u)=e^{-u^2/2}(r+bu),\qquad
C(u,v)=e^{-(u-v)^2/2}-e^{-(u^2+v^2)/2}(1+uv).
$$

此时未条件化的起点值与归一化斜率互不相关，方差均为 1。垂直于 $\omega$ 的梯度与射线上的场值协方差为零，所以沿线标量条件分布只需上述两行约束。一般非平稳或各向异性核中，当前投影约束只定义一维近似，未声称等价于完整三维条件分布。

**实现与验证**

* `LatticeGPIS.cs.slang` 中后续反弹和光源连接使用各自的种子，保留几何梯度。`UnifiedGPIS.slang` 在段起点组装两项约束。`LatticeNoise.slang` 的 `varyBirth` 由离散权重构造 Gram 矩阵，`varyingCoefficientPair` 在访问系数时加入对应修正。格点缓存、分段三次求根和横向梯度补采样沿用原有条件。
* `Check.py` 对 2 种格距与 3 种相位计算条件均值与协方差，并独立检查起点投影。在 $0$ 到 $9\ell$ 间取 91 个点，条件值和斜率分别为 $(0,0),(-0.7,0.9),(0.3,-0.35)$。比较单层有限支撑卷积与连续核，报告样本内的最大绝对差。
* `Shadow.py` 在半开前层后放置近乎不透明的背板。场的归一化谷底分别为 0、−6，峰值为 8，$\ell$ 为 16 格。白色 Lambert 反射，光源与反向相机射线的夹角为 $\theta$，辐照度 $\pi/\cos\theta$。场内下降坡极陡，反向穿越和平台漏光概率可忽略。GPU 逐配置启动独立的 Falcor 进程，固定相机、场和种子，比较 7 种间距、5 种角度与 6 种求交配置。

独立 CPU 参考以命中点为原点，用 $\ell$ 归一化距离，令 $r$ 为命中点噪声值，$\mathbf h$ 为归一化坐标中的噪声梯度。对于相对位置 $x$，给定该命中状态后，前层谷底为空隙的概率为

$$
P_+(x)=\Phi\left(
\frac{e^{-\|x\|^2/2}(r+\mathbf h^\top x)}
{\sqrt{1-e^{-\|x\|^2}(1+\|x\|^2)}}\right).
$$

设坡度为 $B_s$（前层 8，后层 14），表面梯度 $\mathbf n=(h_x/\ell,h_y/\ell,B_s+h_z/\ell)$。从射线距离换元为 $r$，使用 Rice 过零权重与投影光照之积

$$
w_{B_s}=\mathbf 1_{-8<r<B_s-8}\frac{[n_z]_+}{B_s}
\frac{[n_z+n_x\tan\theta]_+}{\|\mathbf n\|}.
$$

当命中背板时，令 $s=q+[(8+r)/14-1]/\ell$，前层谷底沿两段射线的相对位置为 $x_1=(0,0,s)$ 和 $x_2=(s\tan\theta,0,s)$。给定命中状态，两段射线独立抽样。先乘条件概率，再对命中状态求期望。

$$
L_{\mathrm{R+}}\simeq \mathbb E[w_8]+\mathbb E[w_{14}\,P_+(x_1)P_+(x_2)],\qquad
L_{\mathrm{local}}\simeq \mathbb E[w_8]+\tfrac14\mathbb E[w_{14}].
$$

第二式由局部消光在陡坡极限下两次经过半开前层得到。两式各自作为对应渲染器的直接照明参考。积分按 8 批独立打乱的 Sobol 点进行。这一化简只适用于本测试场，不能替代任意几何的首碰分布。

## 不改变格距的近似加速

`latticeKnotSubdivisions` 是 `LatticeGPISPass` 的可选设置。

| 值 | 显示选项 | 计算噪声的位置 |
|---|---|---|
| 0 | Every voxel face | 原算法，体素面及格点 |
| 1 | Knot cache | 每 Δ 计算一次单位振幅卷积 |
| 2 | Half-step cache | 每 Δ/2 计算一次，随机源格距仍是 Δ |

设单位噪声为 $W(t,\ell)$，在插值区间的左右端缓存 $W,W_t,W_\ell,\ell$。令 $u=(t-t_L)/h$，$h=t_R-t_L$，$D(u)$ 线性插值两个 $W_\ell$，构造

$$
\widehat W(t,\ell)=P(u)+(\ell-\ell_R)D(u).
$$

设 $e=\ell_R-\ell_L$。三次 Hermite 多项式 P 的左端值和 u 导数是 $(W_L+eD(0),hW_{t,L}+eD')$，右端是 $(W_R,hW_{t,R})$。所以两个端点同时匹配 W 及其固定长度的平移偏导。在每个体素面重新代入真实的 $\mu,\sigma,\ell$ 和单侧导数，计算

$$
F=\mu+\sigma\widehat W,\qquad
F'=\mu'+\sigma'\widehat W+\sigma\big[(P'+(\ell-\ell_R)D')/h+\ell'D\big].
$$

最后仅用这两项拼出每个体素与插值区间交集上的三次式。命中处仍计算原卷积的幅度、长度响应和梯度方差，轴向导数沿用所求三次式。两通道各自仅在一轴上变化时，每体素读取 8 个均值和每通道 2 个端点。缓存适合一个步幅跨多个体素的情况。相关长度是多轴纹理、双层格点、非 .gpis 输入、$h/\ell_{\min}>0.5$ 或 $\max|\nabla\ell|h/\ell_{\min}>0.25$ 时自动回退。最后两项是经验性保护，不能当成误差保证。当前实现还会跳过与缓存区间不兼容的旧确定性噪声界，原八叉树仍可用。

### 计算量与单点插值误差

在遍历的体素尺寸恒定、忽略跳跃和断点重合的长射线上，设体素宽度为 $h_v$，单位方向为 d，缓存细分数为 s。原单层每单位长度约需 $1/\Delta+\|d\|_1/h_v$ 次卷积。缓存约需 $s/\Delta$ 次。一个格距跨过的体素面越多，收益越大。半步缓存会多插入一组断点，在体素足够大时甚至增加工作量。实际计时还包含八叉树、读取、分支、起点条件、命中以及照明成本。

`CacheError.py` 在一个完整格距内扫描 4097 个位置，对比相同有限支撑核的两种求值方式。令 $w(t)$ 为原卷积对独立标准正态源 $\xi$ 的系数向量，$\widehat w(t)$ 为缓存插值后的系数。无起点条件时，逐点有

$$
\sqrt{\mathbb E[(W-\widehat W)^2]}=\|w-\widehat w\|_2,\qquad
\Pr\big[\mathrm{sign}(W)\ne\mathrm{sign}(\widehat W)\big]=
\frac{1}{\pi}\arccos\frac{w^\top\widehat w}{\|w\|_2\|\widehat w\|_2}.
$$

第一个等式来自 $\mathbb E[\xi\xi^\top]=I$。第二个等式利用二维高斯投影的旋转对称性，适用于均值为零时。沿线导数误差使用导数权重行的距离。扫描设置 $\Delta=0.5,\ell_{\min}=1$，比较常量长度、线性增长和中途转折的三条长度曲线。最大值只覆盖这些离散样点。一次首碰取决于整条路径，这里的单点概率不能用作整条路径的漏交界。

### 阴影射线只需判断遮挡

`sdfShadowAnyHit` 可以在 .gpis 场的方向光查询上启用。对分段三次式 $P(u)$，用 $(0,1)$ 内的导数根将区间划成至多三个单调子区间。左端为正、右端为负的子区间必然有下穿，端点为零时沿用前一段的符号规则。命中后即可返回遮挡，省去该根的 16 次二分、命中梯度及余下物体的查询。对两端同号但中间穿过零的情况仍检查极值点。相机和反弹射线保持最近根查询。单独比较这一开关时，输入曲线及抽样方案相同。

`AnyHit.py` 按 ABBA 顺序记录两种方式的 GPU 时间，另在相同随机种子下逐帧比较浮点 RGBA 输出。结果写入 `occlusion.csv`。该测试只衡量整个 Pass 的变化，单个子程序节约的算术量可能被寄存器压力、分支或其他耗时抵消。

## 原始场上的局部验证

`Patches.py` 读取未降采样的 DragonGPIS、ChessSet、Statue 和 CoffeeMug 的 512 spp 透射率图。分别以边长 8、16、32 像素划分互不重叠的方块。令 $D_b$ 为第 b 批像素透射率之差，取 Lattice 减去 Macrofacet 积分。只在前四批选取方块

$$
B^\star=\mathop{\rm arg\,max}_B \left|\frac{1}{4|B|}\sum_{b=1}^4\sum_{p\in B}D_b(p)\right|.
$$

对每种边长，在后四批独立估计同一个 $B^\star$ 上的平均差值和标准误。位置选择本身有偏，留出的样本只用于检验该区域的差异能否复现。它不估计整幅图的最大误差。原始无框图保存在 `assets` 下。

`Probe.py` 直接从压缩的 GPS1 数据读取这四个 8 × 8 区域的射线束。使用原相机与帐篷滤波器，独立打乱的 Sobol 点确定像素内偏移。在每段体素区间的边界和内部构造嵌套的稠密探测点，细网格每段至少四个间隔，最大步长不超过 $\ell_{\min}/4$。直接使用解码后的三线性场。归一化均值为 $z_i=\mu_i/\sigma_i$，局部长度为 $\ell_i$。在探测点上对下文的 $K_1$ 做带主元的 Cholesky 分解，剩余对角元上限为 $10^{-9}$。首个主元选 $z_i$ 最小处，整列 $w$ 非负。写作 $G_i=w_i Z+B_i$，$Z$ 为独立标准正态随机数。给定剩余各列产生的 B 后，

$$
\Pr(F_i>0\ \forall i\mid B)=\Phi\left(\min_i\frac{z_i+B_i}{w_i}\right).
$$

每条射线抽 256 组 B。极小的正权重下限取 $10^{-100}$。正均值在 7σ 以上的点略过。用同一组随机实现比较粗、细探测集，估计细分带来的变化。这个对照有探测点间漏检、核矩阵截断与采样误差，不能直接当作连续 GP 的解析真值。原始 Lattice 还含有有限格距、紧支撑、三次拟合与八叉树误差。

入口处也需要区分两种约定。当前 Lattice 查找从起点符号出发的首次改变，无碰撞概率是全正与全负的概率之和。用 $-z$ 可同样估计全负项。若任何探测点 $z \ge 7$，全负项至多为 $\Phi(-7)$。当前 Macrofacet 从初始透射率 1 开始积分局部消光率。若假设包围盒外是真空，进入时的负值会立即遮挡，此时比较全正概率与 $\Phi(z_{\rm entry})T_{\rm local}$。多物体按各自射线段独立处理，先相乘再做像素平均。报告将这两种边界处理并列，减少将入口差异误读为沿线协方差的风险。

CPU 局部积分在每个小区间用真实端点求 $z$ 的割线，积分与渲染器相同的局部风险率。另给出将局部导数标准差修正为 $\nu_1$ 的结果。DragonGPIS 与 ChessSet 的单条射线剖面取选中方块左上角像素的中心，使用 16384 个条件样本。沿线分布展示全正概率，含入口空隙率。它与整块区域的测量不同。

## Macrofacet 的真空边界

`Coffee.py` 解码 CoffeeMug 的原始体素，沿异常像素的中心射线逐段积分。记 $z=\mu/\sigma$，全正均值的三线性体素满足 $z\ge z_{\min}=\min_i\mu_i/\max(10^{-12},\max_i\sigma_i)$，其中分母与着色器一样有下限。$z_{\min}>6$ 时整格位于既有截断之外。其余变振幅格中，如果中点切线越过该下界，将两端归一化均值之差的绝对值限制到 $2\max(0,z_{\rm mid}-z_{\min})$。该限幅只改变积分中的斜率及相应逆采样，保留原来的投影面积与法线分布。积分、δ 追踪以及统计引导共用这套计算。下界成立，但限幅后的线性积分仍是近似。修正前的对照图仅在留有旧版结果时展示。

## 其他两个数值实验

* `Conditional.py` 选择对多个谷底共同作用的单位方向 b，写作 $F(t)=B(t)+A(t)Z$，其中 $Z=b^\top\xi$。固定正交分量，若所有 Bernstein 控制值 $A_i>0$，射线的条件透光率为 $\Phi(\min_t B(t)/A(t))$。控制点比值给出下界，端点给出上界，按需二分。用独立的三次导数根测试逐样本验证区间。结果是透射率估计器，不能直接返回最近根，方差比也不等于运行时间加速比。
* `WidthStudy.py` 研究长度快速变化的场。归一化 D 维高斯卷积沿线的协方差为 $K_D=(2\ell_i\ell_j/(\ell_i^2+\ell_j^2))^{D/2}\exp[-(t_i-t_j)^2/(\ell_i^2+\ell_j^2)]$。从 D = 1 到 D = 3 缺少的因子为 $\mathrm{sech}(\log\ell_i-\log\ell_j)$。用 Nyström 特征混合多条独立的一维噪声，在端点合并值和导数。此项仅验证数值可行性，通道数增加意味着更多卷积。局部强度也可以通过 $\nu_D^2=[1+D(\ell')^2/2]/\ell^2$ 修正。此处修正曲线是理论计算，未更改 Macrofacet 着色器。

## 复现实验

需要 Windows Release 构建、Falcor Python 绑定、NumPy、SciPy、D3D12，以及已有的 `Scene/DragonGPIS` 等 .gpis 文件。以下命令从仓库根目录执行。参考程序的 cl 命令在 VS x64 Native Tools 环境执行。建议串行运行 GPU 测试，避免相互影响。

~~~powershell
& ./tools/.packman/cmake/bin/cmake.exe --build build/windows-vs2022 --config Release --target LatticeGPISPass --parallel 4
$bin = (Resolve-Path -LiteralPath build/windows-vs2022/bin/Release).Path
$env:PATH = "$bin;$env:PATH"
$env:PYTHONPATH = "$bin/python"
$env:OPENBLAS_NUM_THREADS = '1'
python -B Scene/TungstenGPIS/TestMacrofacet.py
python -B Scene/TungstenGPIS/ValidateTwoLevelBlend.py --gpu
python -B Scene/TungstenGPIS/TestDenoise.py
python -B Scene/CorrelatedLayers/Check.py --gpu
python -B Scene/CorrelatedLayers/CacheError.py
python -B Scene/CorrelatedLayers/Reference.py
python -B Scene/CorrelatedLayers/Sweep.py
python -B Scene/CorrelatedLayers/Sweep.py --tag cached --methods fast precise
python -B Scene/CorrelatedLayers/Sweep.py --tag delta --methods macro-delta --frames 8
python -B Scene/CorrelatedLayers/Conditional.py
python -B Scene/CorrelatedLayers/WidthStudy.py
python -B Scene/CorrelatedLayers/Stencil.py
python -B Scene/CorrelatedLayers/Stencil.py --length-mask --spp 512 --timing 16 --methods macro macro-delta two lattice
python -B Scene/CorrelatedLayers/Stencil.py --reuse --no-tree --spp 64 --methods lattice macro fast
python -B Scene/CorrelatedLayers/SignedControl.py
python -B Scene/CorrelatedLayers/Render.py --size 768 --spp 1024
cl /std:c++17 /nologo /O2 /EHsc /openmp /fp:precise /Fobuild/CorrelatedLayers/IrisReference.obj /Febuild/CorrelatedLayers/IrisReference.exe Scene/CorrelatedLayers/IrisReference.cpp
python -B Scene/CorrelatedLayers/IrisReference.py
python -B Scene/CorrelatedLayers/Shadow.py --power 17 --timing 24
python -B Scene/CorrelatedLayers/Coffee.py
foreach ($scene in 'Iris','DragonGPIS','ChessSet','Statue','CoffeeMug') {
    python -B Scene/CorrelatedLayers/Benchmark.py --scene $scene --width 512 --frames 16 --samples 16 --rounds 2 --tag release
}
foreach ($scene in 'Iris','DragonGPIS','ChessSet','Statue') {
    python -B Scene/CorrelatedLayers/AnyHit.py --scene $scene
}
python -B Scene/CorrelatedLayers/AnyHit.py --scene CoffeeMug --methods lattice
foreach ($scene in 'DragonGPIS','ChessSet','Statue') {
    python -B Scene/CorrelatedLayers/Assets.py --scene $scene --width 512 --spp 512 --methods fast two macro-delta macro
}
python -B Scene/CorrelatedLayers/Assets.py --scene CoffeeMug --width 384 --spp 512 --methods two macro-delta macro
python -B Scene/CorrelatedLayers/Patches.py
foreach ($scene in 'DragonGPIS','ChessSet','Statue','CoffeeMug') {
    python -B Scene/CorrelatedLayers/Probe.py --scene $scene
}
python -B Scene/CorrelatedLayers/Report.py --bench release
python -B Scene/CorrelatedLayers/Check.py --results
~~~

`Benchmark.py` 在两轮正反顺序中采集 GPIS Pass GPU 时间，另用同种子的 16 帧计算命中掩码与深度差。双层格点和 Macrofacet 改变随机序列的映射，逐样本分歧不能据此解释为期望图像误差。`Assets.py` 在真实场景上采用独立批次乘积估计期望图像差的平方。若 $D_i$ 是某像素在第 i 批次的两方法均值之差，计算 $\sum_{i\ne j}D_iD_j/[B(B-1)]$ 并在像素上平均。报告给出逐批留一法的标准误。该估计可能为负，低信噪比时只报告“未分辨”。

## 相关工作

* [Seyb 等，From microfacets to participating media](https://cs.dartmouth.edu/~wjarosz/publications/seyb24from.pdf#page=7) 定义 Renewal 与 Renewal+ 的路径记忆范围。
* [Xu 等，第 5 节](https://research.nvidia.com/labs/rtr/publication/xu25practical/xu25practical.pdf#page=8) 给出基于起点场值和梯度的三维条件化方法。本文使用其沿线约束形式。

* [Huang 等，Macrofacet Theory for Gaussian Process Statistical Surfaces](https://arxiv.org/abs/2603.00280) 介绍宏观统计表面与局部输运建模。
* [Xu 等，Practical Gaussian Process Implicit Surfaces with Sparse Convolutions](https://research.nvidia.com/labs/rtr/publication/xu25practical/xu25practical.pdf) 讨论沿射线用卷积生成几何实现。
* [Adaptive Ray Marching](https://111116.github.io/fast-gpis-site/) 用允许的漏根概率控制自适应采样位置。它需要不同的采样和误差控制逻辑，适合对比每条射线的求值次数和漏交率。
* [Bounding Stratified Bernoulli Impulses](https://cchen-77.github.io/projects/bounded-gpis/) 构造特定随机实现的界，减少完整噪声求值。直接更换高斯系数分布会改变当前求交器的抽样模型。
* [Gaussian Process Implicit Surfaces as Participating Media](https://arxiv.org/abs/2609.14695) 从局部条件近似和穿越统计推导消光与散射。这里的 GPU 测量仅比较当前 Falcor 实现，没有跨论文实现的同机速度排名。
