# Lenticular Weave

在一个像素内放入两道主褶皱，看从左右两侧观察时能保留多少原始印花。这个程序化实验受 [Antoine Peters 的 Lenticular Weave 介绍](https://www.irenebrination.com/2021/10/13/lenticular-weave-antoine-peters/) 启发。网格、印花与参数均为本项目生成。

## 三维稀疏联合网格

[三维几何与材质联合网格](JointGrid.md) 使用同一套稀疏节点存储双尺度几何和条件反照率。运行时可切换三档分辨率，观察左右侧的印花切换和背面的串色。下文的原版双核织物仍可单独运行。

[通用网格烘焙实验](GenericBake.md) 只提供闭合 OBJ 和反照率贴图，比较无耦合、通用联合拟合和织物专用拟合。真实三角形首碰对照用于检查材质回归学到了多少方向性。

同一入口还提供[平坦均值面与拟合方向材质](FlatWeave.md)。在控制台执行 `joint_show("Flat")` 即可查看完全没有几何起伏的对照，`joint_show("Lattice")` 和 `joint_show("Macrofacet")` 可切回两种 GPIS。

```powershell
.\build\windows-vs2022\bin\Release\Mogwai.exe --script .\Scene\LenticularWeave\RenderJoint.py
```

## 直接查看原版织物

在 Falcor 根目录使用已编译的 Release 版本。

```powershell
.\build\windows-vs2022\bin\Release\Mogwai.exe --script .\Scene\LenticularWeave\RenderGPIS.py
```

Mogwai 会载入两张渲染图，可在图选择器里切换 Lattice 和 Macrofacet。默认画面为首碰反照率。**Separate fold and yarn kernels** 控制单核或双核。**Weave material** 控制解码方式。脚本同时提供几个控制台函数。

```python
weave_view(-45)
weave_view(0)
weave_view(45)
weave_view(45, along=True)
weave_yarn(2)
weave_yarn(0.85)
```

- 两个随场景提供的文件 `LenticularWeave.gpis` 与 `LenticularWeaveStrong.gpis` 包含全部几何统计量与印花。查看时无需 NumPy。
- `weave_yarn` 会切换两张图使用的场并为弱、强起伏分别选用总坡度与主坡度软切换。可在下拉菜单手动固定任意材质做消融。预置的两组选择来自本实验观察，着色器里没有基于视角或起伏大小的自动分类器。
- 单独打开 `LenticularWeave.pyscene` 可以用普通网格路径追踪器查看默认的细几何。切换 GP 场保留相同的相机，真实强起伏网格见复现步骤生成的 `build/LenticularWeave/yarn-2/LenticularWeave.pyscene`。
- 复现后打开 `build/LenticularWeave/report.html`。它包含所有图片和曲线，支持离线查看。`comparison.html` 提供横向汇总图。`metrics.json` 与 `yarn-2/metrics.json` 保存各视角的量化结果。

## 表示和拟合

### 网格

织物位于 XZ 平面，+Y 向上，褶皱沿 Z 延伸。X 方向宽 2，共 400 个主周期。每个主周期叠加 6 个小三角波，得到有厚度的封闭网格，共 38,404 个三角形。印花分配只取决于主褶皱的朝向。朝 −X 的一面使用睁眼、左箭头、圆点和直线，朝 +X 的一面使用闭眼、右箭头、条纹和波浪。纹理用投影到 XZ 的坐标索引。

令主坡度绝对值为 $s_L=1$，细坡度绝对值为 $s_S$。取 $s_S=0.85$ 时，总坡度和主坡度始终同号。取 $s_S=2$ 时，半数投影宽度上的坡度符号会反转。这个差别让我们能区分法线该用什么信息、印花又该用什么信息。

### 高度场的两组矩

细表面是 $y=h(x)$。建模使用高度残差 $G=-h$，以世界长度计量。平均体的隐式函数为 $\mu(x,y,z)=\max(y,-0.02-y)$，由 $201\times5\times126$ 个 FP16 节点三线性插值。统计使用正面，背板为深色。体素宽 0.01，只解析均值平面。GP 体域在侧面截断，评价窗口排除侧面。

利用已知的接缝位置插值主波，并对结果去均值。原始居中高度减去主波给出细波。在这些接缝处细波高度相等，因此该分解对本资产成立。对任意一个分量 $h_i$，第 $j$ 段投影宽度记为 $d_j$，两个端点的高度记为 $a_j,b_j$。总宽为 $W$。以投影宽度为权重，线性段上的精确积分给出

$$
\sigma_i^2 = \frac{1}{W}\sum_j d_j\frac{a_j^2+a_j b_j+b_j^2}{3},
\qquad
s_i^2 = \frac{1}{W}\sum_j \frac{(b_j-a_j)^2}{d_j}.
$$

给两个独立分量使用相同的各向异性方向，$D=\operatorname{diag}(1,0.02,0.02)$。理想核和相关长度为

$$
k_i(p,q)=\sigma_i^2 \exp\left(-\frac{\|D(p-q)\|^2}{2\ell_i^2}\right),
\qquad \ell_i=\sigma_i/s_i .
$$

这样 $\operatorname{Var}(\partial_x G_i)=\sigma_i^2/\ell_i^2=s_i^2$。Y、Z 方向上的比例 0.02 为显式实验设置。生成器检查主、细分量的高度与梯度交叉矩均为零。双核的 $F=\mu+G_L+G_S$ 与单核对照使用相同的总高度和横向梯度方差。

$$
\sigma^2=\sigma_L^2+\sigma_S^2,\qquad
\ell_{\rm eff}=\frac{\sigma}{\sqrt{s_L^2+s_S^2}},\qquad
r=\frac{s_L^2}{s_L^2+s_S^2}.
$$

该几何核在整块织物上取常数，图案随位置变化。已知周期只用于构造网格和分离样本。渲染时没有存储实际褶皱的相位。理想核的二阶矩匹配不能保证复现确定性的周期、自遮挡和全部高阶统计。

### 材质耦合

令 $A,B$ 为同一 UV 下两套线性反照率，$d_L=\partial_xG_L/s_L$，$d=(\partial_xG_L+\partial_xG_S)/s_L$，均取自命中处归一化前的梯度。对单核使用总残差的同一分量。三组材质均无需输入相机角度。

| weaveMode | 模型 | 数据与约束 |
|---|---|---|
| 0 | $(A+B)/2$ | 两面的投影宽度相同 |
| 1 | Logit 回归，总坡度 | $z=r d$ |
| 2 | Logit 回归，主坡度 | $z=d_L$ |
| 3 | 两套印花软切换，总坡度 | $z=d$ |
| 4 | 两套印花软切换，主坡度 | $z=d_L$ |

关闭 `weaveDual` 时，模式 2 和 4 分别回退到 1 和 3。每个像素的解码只在首碰后进行。该规则在着色器中也可作用于后续反弹的命中点。

对 Logit 模型，将 $u_A=\operatorname{logit}(A)$、$u_B=\operatorname{logit}(B)$ 按 RGB 通道分别计算，输入钳制到 $[10^{-4},1-10^{-4}]$。真实印花标签 $J$ 在两侧分别等于 $-1,+1$。在本样本的投影测度下，$E[J]=0$，$E[dJ]=1$，$E[d^2]=1/r$。从最小二乘正规方程得到总坡度的回归增益 $r$，主坡度的增益为 1。

$$
U=\frac{u_A+u_B}{2}+z\frac{u_B-u_A}{2},
\qquad C=\operatorname{sigmoid}(U).
$$

这保留了已有几何残差梯度和材质潜变量的线性耦合形式。对已知的两套印花，另测一个共享标量的有界解码器

$$
C=A+(B-A)\operatorname{sigmoid}(9z).
$$

9 是固定的开关陡峭度。该解码器保持线性 RGB 中的印花混合线段，输出颜色为非高斯派生量。两套 800 × 500 印花均保留原始纹理分辨率。这里没有进行通用无标注网格的印花分离，也没有用任何视角参考图训练参数。

## 求交与对照

- **Lattice**。对单位射线方向 $v$，令 $m=\|Dv\|$，每个核有自己的射线相关长度 $\ell_i/m$ 和采样间距 $\Delta_i=0.5\ell_i/m$。下一个切分点取两组格点与体素出口中最近的一个。分量各自为三次 Hermite 插值，常权重求和及体素内均值仍为三次。命中处沿射线的两组导数来自求交时的同一次采样。沿 $Dv/m$ 的正交平面分别补采两组横向梯度，再以 $D^T$ 映回世界空间。着色法线用两组之和，材质可单独读取主分量。沿用逐射线随机实现，光线间没有共享的完整三维样本。
- **Macrofacet**。固定上界纯 Delta 跟踪，局部消光使用 $\ell_{\rm eff}/m$。由于 $m\le1$，各向同性斜率的正部期望为该方向提供保守上界。先按投影面积加权抽取可见总梯度 $g$，再抽取主坡度。两个独立核的梯度协方差都正比于 $D^TD$，因此
  $$
  \partial_xG_L\mid g_x\sim\mathcal N\!\left(rg_x,\ r(1-r)(\sigma/\ell_{\rm eff})^2\right).
  $$
  可见性权重在给定总梯度后是常数。材质和着色法线共享同一次抽取的总梯度。Macrofacet 这一对照具有相同的局部统计量，不记录从入射点到碰撞点的整段实现。
- **公共设置**。两条路径都开 3σ 裁剪，八叉树叶节点为单个体素。更换材质时使用相同随机种子，程序逐像素检查五种模式下首碰距离完全一致。新数据由 `GPS1` 文件末尾可选的 `LWV1` 标识，含两个印花的 Blosc 压缩 RGBA8 sRGB 图集和常量参数。旧文件的普通末尾及 `CLIP` 末尾保持支持。

## 验证

相机横跨褶皱，从 −60° 到 +60° 间隔 15°，另沿褶皱方向观察 +45°。使用 224 × 140 画幅，正视每像素约覆盖两个主周期。参与统计的是线性 RGB 首碰反照率，所有方法都用单位帐篷滤波。每个角度使用平均平面覆盖率大于 0.999 并再内缩四像素的相同区域。

- 参考一由 GBufferRT 发射三角形射线，读取实际首碰 UV 与世界位置，以 256 spp 重建。
- 参考二对截面投影后的可见区间做数值积分，精确确定可见子区间并用透视校正恢复 UV。横向高斯积分和纵向中点法各加倍后，两组在 +45° 下的内部 RGB 平均变化分别约为 $4.6\times10^{-5}$ 和 $6.2\times10^{-5}$。定量表格以第二种为参考。
- 另外用顶光直射比较网格 PT 与两种 GP。在这里 PT 使用 OBJ 标准材质，GP 使用 Lambert。仅对受光图做定性比较。`--stage detail` 生成 864 × 324 的网格特写，使用 64 spp 和最多两次表面反弹，不计入误差。

将各自滤波的两幅图案记为 $A_0,B_0$，在统计窗口内对所有像素与通道做内积。定义等效 B 占比

$$
p(C)=\frac{\langle C-A_0,B_0-A_0\rangle}{\|B_0-A_0\|^2}.
$$

方向对比度为 $p(+45^\circ)-p(-45^\circ)$，两侧平均串色为其补数的一半。过强的切换同样有误差。报告同时给出窗口内 RGB 平均绝对误差和 $p$ 的误差，各横向视角等权。沿褶皱的视角独立列出。

## 从源文件复现

在 Falcor 根目录的 PowerShell 中，使用项目已有的 Release 构建和装有 NumPy 的 Python。`Generate.py` 复用 `Scene/TungstenGPIS` 的二进制格式和 Blosc 编码工具。

```powershell
cmake --build build/windows-vs2022 --config Release --target LatticeGPISPass --parallel 6
$release = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$release;$env:PATH"
$env:PYTHONPATH = "$release/python"
$env:PYTHONUTF8 = "1"
$env:FALCOR_DEVMODE = "0"
$env:OPENBLAS_NUM_THREADS = "1"

python Scene/LenticularWeave/Generate.py --package
python Scene/LenticularWeave/Validate.py
python Scene/LenticularWeave/Validate.py --yarn-slope 2
python Scene/LenticularWeave/TestWeave.py --gpu --quadrature
python Scene/LenticularWeave/Report.py
```

`Validate.py --stage gp` 只运行材质和几何对照。`--stage mesh`、`--stage integrate`、`--stage pt`、`--stage lit` 分别运行两种网格反照率参考、网格直射光和 GP 直射光。默认种子为 37183。报告中的复测可用以下命令重建。

```powershell
python Scene/LenticularWeave/Validate.py --stage gp --spp 1536 --seed 521307 --no-along --cases switch1 switchTotal switch2 macroSwitchTotal macroSwitch --output build/LenticularWeave/check
python Scene/LenticularWeave/Validate.py --stage gp --spp 1536 --seed 521307 --no-along --cases switch1 switchTotal switch2 macroSwitchTotal macroSwitch --yarn-slope 2 --output build/LenticularWeave/checkStrong
python Scene/LenticularWeave/Report.py --repeat
```

`Generate.py --yarn-slope 1.5` 可生成其他细起伏强度，再从 Mogwai 调用 `weave_yarn(1.5)`。`TestWeave.py` 的基本测试只用 NumPy。`--gpu` 还检查加载普通、带域裁剪及带织物材质的场、拒绝残缺文件并恢复旧图。`--quadrature` 需要先生成上述两组参考。
