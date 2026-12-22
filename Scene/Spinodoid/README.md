# 双尺度 Spinodoid 的方向透射实验

[离线交互报告](../../build/Spinodoid/report.html) · [立方体渲染](../../build/Spinodoid/specimen.png) · [共享统计量](../../build/Spinodoid/comparison.png) · [单块样品](../../build/Spinodoid/spatial.png) · [方向光](../../build/Spinodoid/reflection.png) · [毫米 STL](../../build/Spinodoid/Spinodoid-25.4mm.stl)

这个场景把两个问题分开。已知一种随机多孔材料的局部几何统计量，能否预测光穿过不同厚度的概率？给定这块材料的一个具体样品，能否预测画面中哪里会透光？

在这次实验中，**保持相同的孔隙率和局部梯度协方差时，双核 Lattice 对平均直通率的预测更准**。让每种方法分别对透射率重拟合后，Macrofacet 追回了大部分差距。对于一个固定样品，网格分辨率的影响更大。

## 在 Falcor 查看

从项目根目录运行。已有的 Release 与 Models 下的场可以直接使用。

~~~powershell
.\build\windows-vs2022\bin\Release\Mogwai.exe --script .\Scene\Spinodoid\RenderGPIS.py
.\build\windows-vs2022\bin\Release\Mogwai.exe --script .\Scene\Spinodoid\RenderPT.py
~~~

第一个脚本默认显示 8³ 双核样品的背光。可在 Mogwai 控制台切换。

~~~python
spin_show('dual', 'design', 2, 0)    # 共享局部统计量，厚 6.35 mm
spin_show('macro', 'design', 2, 0)   # 读取同一个双核文件
spin_show('single', 'design', 2, 0)  # 相同局部矩的单个平方指数核
spin_show('macro', 0, 2, 0)          # 均匀材料，使用透射率重拟合的参数
spin_show('dual', 0, 2, 0)
spin_show('dual', 8, 4, 10)          # 具体样品，厚 12.7 mm
spin_show('macro', 16, 4, 10)
spin_show('dual', 16, 8, 20, True)   # 全厚度，方向光、均匀环境、漫反射
~~~

| 参数 | 取值 | 含义 |
| --- | --- | --- |
| method | macro / single / dual | 固定上界 Delta 的 Macrofacet、单核或双核 Lattice |
| level | design / 0 / 8 / 16 | 设计统计、均匀重拟合、具体样品 8³ 或 16³ 体素 |
| eighth | 1 / 2 / 4 / 8 | 完整厚度的八分之几，分别为 3.175、6.35、12.7、25.4 mm |
| angle | 角度制，实验用 0、10、20、35 | 从 +Z 面沿 X 方向倾斜入射 |
| reflect | False / True | 黑色吸收孔壁与单位白背景 / 暖色漫反射与方向光 |

第二个脚本直接读取三角网格。SpinodoidMesh.pyscene 使用无地面场景。SpinodoidStudio.pyscene 额外放置接收阴影的地面，只用于展示。Spinodoid.pyscene 提供 GPIS 相机与环境。三个场景与已有渲染 pass 配合使用，没有改动其他场景的着色或求交逻辑。

## 材料和制造依据

[Kumar 等的随机波模型](https://www.nature.com/articles/s41524-020-0341-6)用成对方向锥、随机余弦波和一次阈值化生成 Spinodoid。论文给出的代表体取波数 $\beta L=10\pi$。[Wojciechowski 等的 FFF 声学试样](https://doi.org/10.1016/j.addma.2023.103608)及[作者稿表 1 和制造说明](https://www.researchgate.net/publication/369587110_Additively_Manufactured_Spinodoid_Sound_Absorbers)包含柱状与各向同性拓扑、510 个波、40% 目标相对密度、25.4 mm 样品深度和 0.4 mm 喷嘴。

文献打印了圆柱形声学试样。本实验选择边长 $L=25.4$ mm 的立方体，设计了两组独立的波和 90∶10 方差比。这里给出的是仿真和几何检查，未制造或实测该双尺度样品，也未拟合打印材料的真实光学系数。

令 $\mathbf x$ 为相对于立方体中心的物理坐标，$j\in\{c,f\}$ 表示粗、细波组。每组有 $M=510$ 个波，$\phi_{ji}$ 为独立均匀相位，$\mathbf n_{ji}$ 在相应方向锥的并集内按立体角均匀采样。

$$
G_j(\mathbf x)=\sqrt{2/M}\sum_{i=1}^M
\cos(\beta_j\mathbf n_{ji}^{\mathsf T}\mathbf x+\phi_{ji}),
\qquad
F(\mathbf x)=u+\sqrt{w}\,G_c(\mathbf x)+\sqrt{1-w}\,G_f(\mathbf x).
$$

$\Phi$ 是标准正态分布函数。$u=\Phi^{-1}(0.6)$，$w=0.90$，取 $F\leq 0$ 为实体。先叠加两个连续场，再统一阈值化。有限个随机余弦之和只近似高斯，固定相位后得到一块确定几何。

| 波组 | 方向锥半角 X / Y / Z | $\beta_j L$ | 波长 | 沿 Z 的局部等效相关长度 |
| --- | --- | --- | --- | --- |
| 柱状粗结构 | 20° / 15° / 0° | $10\pi$ | 5.080 mm | 5.117 mm |
| 细起伏 | 90° / 0° / 0° | $30\pi$ | 1.693 mm | 0.467 mm |

波长、孔径、相关长度是三个不同的量。粗场的波向量大多靠近 X、Y 轴，故其沿 Z 的变化较慢。细场有更大的波数，虽然只占 10% 方差，依然能显著改变局部斜率。

### 几何检查

1. Design.py 用种子 12361 生成 500³ 个中心样本，格距 0.0508 mm。实体占 41.3588%。筛查时将外边界视作代表体的切口。
2. Screen.py 使用半径 4 个采样间距的离散欧氏球。对实体做腐蚀，保留最大六邻域连通核心，再膨胀。对空气重复相同过程。最后只保留连通的实体和空气。共改变 0.2923% 的体素。筛查后实体占 41.2996%，实体和空气各有一个分量，均贯通三个轴。用同一半径再次检查，仍有约 0.0285% 的实体未被主核心球并集覆盖。
3. Mesh.py 对每个 $2^3$ 块取体积分数，在 250³ 格上用标准差 0.68 格的高斯滤波平滑，再用 marching cubes 提取 50% 等值面。以镜像符号封闭切面。输出 2,805,764 个三角形，实体体积分数 41.2459%。检查边配对、朝向、流形状态和体积，回读二进制 STL。PLY 使用以原点为中心的单位立方体。两种格式的面索引与坐标经过缩放后对应。独立 Embree 三角形求交相对 500³ 体素 DDA 的最大直通率差约 0.97 个百分点。
4. Layers.py 按自选 0.1 mm 层高抽取截面。允许下层支撑横向错开 0.1016 mm，近似检查 45° 悬垂。沿 +Z 堆叠时，悬空面积占 0.283%，仍有 74 个独立截面没有下层近邻支撑。沿 ±X 的悬空占比约 1.42% 至 1.44%。这里按截面面积统计，不会模拟喷嘴轨迹、桥接、热变形或内部支撑移除。STL 需要实际切片检查。

## 为什么局部量相同仍会透过不同的光

### 从随机波得到模型

对单位射线方向 $\mathbf d$，随机相位平均后，一组波沿线的协方差和局部梯度协方差为

$$
k_j(s)=\mathbb E_{\mathbf n}[\cos(\beta_j s\,\mathbf n^\mathsf T\mathbf d)],
\qquad Q_j=\beta_j^2\mathbb E[\mathbf n\mathbf n^\mathsf T],
\qquad -k_j''(0)=\mathbf d^\mathsf T Q_j\mathbf d .
$$

$k_j$ 的期望对波向量取平均。各向同性时 $k_j(s)=\sin(\beta_j s)/(\beta_j s)$。柱状时，令 $a$ 为所选锥轴，$c$ 为极角余弦。条件在 $c$ 上，方位角积分等于
$\cos(\beta_j s\,d_a c)\,J_0(\beta_j s\sqrt{(1-d_a^2)(1-c^2)})$，其中 $J_0$ 为零阶第一类贝塞尔函数。Waves.py 在 $[\cos\theta_a,1]$ 上积分，并按各对锥所占的立体角混合。对这里互不重叠的锥，轴向二阶矩是 $(1+\cos\theta_a+\cos^2\theta_a)/3$，另外两轴平分剩余量。

设 $q_j=\mathbf d^\mathsf T Q_j\mathbf d$，$q=wq_c+(1-w)q_f$。双核与单核的理想化目标分别为

$$
k_2(s)=w e^{-q_c s^2/2}+(1-w)e^{-q_f s^2/2},
\qquad k_1(s)=e^{-q s^2/2}.
$$

两者与原始随机波在原点的方差和二阶导数一致。随机波的相关函数可振荡，两个正权平方指数核只能近似这些相关性。真实的 Lattice 还包含白噪声格距、有限核支撑和每段三次求交的离散误差。Falcor 使用原有沿线一维采样，每个核分别取 $\Delta_j=0.5\,\ell_{j,\min}$，相关长度按射线方向投影，核支撑半径为 $3\ell_j$。保持原来的 Renewal+ 与横向梯度补采样。没有引入相机和阴影射线共用的三维随机场。

均匀材料的有效局部进入率由零点向下穿越率得到。令 $p=\Phi(u)$，在方差归一化的可微平稳高斯场中

$$
\nu=\underbrace{\tfrac{e^{-u^2/2}}{\sqrt{2\pi}}}_{F=0\ \mathrm{density}}
\underbrace{\tfrac{\sqrt q}{\sqrt{2\pi}}}_{\mathbb E[(-F')_+]},
\qquad \lambda=\nu/p,
\qquad T_\mathrm{local}(s)=p\,e^{-\lambda s}.
$$

$\nu$ 的单位为每毫米进入次数。$\lambda$ 是给定起点在空气中时的局部消光率。前因子 $p$ 处理切面起点的实体遮挡。上述公式是均匀情况和训练代理的校验，所有 Falcor 的 Macrofacet 图都走固定上界 Delta tracking。两个 pass 均使用切面裁剪、3σ 八叉树和 1³ 叶节点。

### 相邻区间的联合可见性

长度均为 $s$ 的左右两段分别记为 $A,B$，事件表示该段全程位于空气中。它们共享中点，$M$ 表示中点为空气。因为 $A\subset M$ 且 $B\subset M$，平稳性给出

$$
P(A\mid M)=P(B\mid M)=T(s)/p,
\qquad P(A\cap B\mid M)=T(2s)/p.
$$

因此均匀单指数模型要求 $T(2s)=T(s)^2/p$。统计检验量为 $D=T(2s)-T(s)^2/p$。Diagnostics.py 用另一个种子、约 105 万条路径和 $L/1024$ 的步长，测得轴向 $s=3.175$ mm 时 $D=2.97$ 个百分点，配对自助区间约为 [2.92, 3.02] 个百分点。用固定 510 个方向、每条路径重新抽取两组相位复核得到 2.98 个百分点。

固定 $p$，设 $a=T(s)$、$b=T(2s)$。任一非负均匀消光率对应 $x=p\,e^{-\lambda s}\in[0,p]$，另一厚度的预测必为 $x^2/p$。两种误差的最大值在符号相反且大小相等时最小。解 $x-a=b-x^2/p$ 得

$$
x_*=\frac{\sqrt{p^2+4p(a+b)}-p}{2},
\qquad \min_\lambda\max\{|x-a|,|x^2/p-b|\}=|x_*-a|.
$$

代入本次加密估计约为 1.26 个百分点。这是针对上述两个估计目标和已知孔隙率的结果。空间变化的消光率网格允许不同位置有不同的积分值，横向平均后无需满足这条恒等式。

## 拟合与结果

### 两种训练任务

- **均匀材料**。Waves.py 由随机波的精确角平均协方差建立沿线 Toeplitz 矩阵，特征分解后抽取高斯路径。按 24 组训练方向和 94 个非测试厚度采样，固定 $u$，独立调整单核或双核的对角精度，双核还可以调整长尺度权重。每个方向 65,536 条训练路径，测试用 2,097,152 条路径，并增加 524,288 条有限随机波路径作对照。测试角度和厚度不参与均匀重拟合。路径沿 Z 取 512 个间隔，使用同一组路径减半分辨率后，16 个测试条件的最大直通率变化小于 0.041 个百分点。
- **具体样品**。Measure.py 对种子 12361 的筛查后网格用体素 DDA 生成 2,097,152 条内部和入射面射线，另加 256 组各 2,048 条射线监督分组均值。初始 $u$ 来自体积加权的空气概率。每个节点拟合 $u$、沿 XYZ 的正对角精度和双核混合角。$w(\mathbf x)=\sin^2\theta(\mathbf x)$。三种方法复用同一批训练数据，测试使用新方向组合和独立位置。测试同一几何的留出射线，不声称跨物体泛化。
- 对射线段用 $Y=1$ 表示无阻挡，均匀材料则直接使用分数目标 $Y=T_\mathrm{ref}$。训练目标为 $(P_\mathrm{clear}-Y)^2$。Lattice 通过两份独立的条件蒙特卡洛估计 $P_1,P_2$ 计算 $(P_1-Y)(P_2-Y)$。其期望等于目标，避免平方一个噪声估计量引入额外方差惩罚。样品任务还加入分组均值损失与初值正则。训练不使用参考 RGB、法线或测试视图。
- 体素场按 ZYX 存储。每个体素角点包含归一化均值、混合角、短核和长核的三个对角精度。求交时读取三线性参数。体素边长 $L/n$，完整体积的节点数为 $(n+1)^3$。所有薄片直接保留 +Z 侧节点并重新居中，网格间距不变。均匀参数复制到 8³ 网格供相同裁切操作使用。JGP1 的均值和标准差使用共同尺度 $1/500$，同时缩放不改变零集概率。

### Falcor 背光

256 × 256、256 spp，4 个厚度 × 4 个角度，合计 192 幅。单位白色环境，黑色不透明壁，禁用反射。只统计从前切面走到后切面的完整射线。近正交相机距立方体中心 32 个边长，视场宽度为 1.48 个边长。均匀材料使用平行光的高斯路径均值作参考，另有独立平行射线预测作交叉验证。单块样品采用相同针孔相机与帐篷像素滤波的 500³ DDA 参考，64 spp。16 个角度和厚度组合等权计算平均绝对误差。

| 整幅直通率 MAE，单位为百分点 | Macrofacet | 单核 Lattice | 双核 Lattice |
| --- | ---: | ---: | ---: |
| 均匀材料，局部统计相同 | 4.00 | 6.04 | **0.62** |
| 均匀材料，分别重拟合 | 0.55 | 0.87 | **0.35** |
| 8³ 样品，分别重拟合 | 3.26 | 3.31 | **3.10** |
| 16³ 样品，分别重拟合 | **0.56** | 0.62 | 0.76 |

正视 6.35 mm 时，未重拟合的随机波均值是 30.23%，Macrofacet 是 19.07%，单核是 14.69%，双核是 30.66%。重拟合的 Macrofacet 把轴向等效长度从 1.424 mm 调到 2.313 mm，对应的局部进入率从 0.1083 降到 0.0666 次/mm，降低约 38%。双核重拟合的进入率约为 0.1159 次/mm，较设计值高约 7%。其他方向仍然有偏差，详见 [geometry.csv](../../build/Spinodoid/geometry.csv)。

16³ 的分区直通率误差分别为 2.42、2.33、2.10 个百分点。分区采用 16 × 16 图像区域，取各区平均透射率之差的绝对值，再按有效像素数加权。平行射线的逐射线 Brier 分数分别约为 0.03084、0.03053、0.02828。双核对透光位置有小幅改善，整幅直通率则是 Macrofacet 更准。不同方法的参数量也有差异，这里固定空间分辨率，未固定每节点字节数。

### 独立几何样品

另生成 32 块 500³ 样品，种子为 39001–39032。每个条件在前后面共同覆盖区内取 160² 条分层平行射线，直接对原始和筛查后的体素追踪。这 32 块样品均未参与设计参数和均匀模型的拟合。这里检验模型转移到新样品后的集合均值，不对这批样品再拟合。

| 筛查后均值的 MAE，百分点 | Macrofacet | 单核 | 双核 | Macrofacet 减双核的配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 局部统计相同 | 4.32 | 6.19 | **0.99** | [2.46, 3.89] |
| 分别重拟合 | **0.58** | 0.65 | 0.66 | [−0.24, −0.01] |

该表采用独立的平行射线评估器。均匀 Macrofacet 直接用局部消光公式校验，Lattice 使用与训练独立的细离散条件采样，每个方向和厚度使用 128² 条射线、384 组重复，每组含两对反对称样本。表内区间只对整块几何样品配对重采样 10,000 次，不包括模型重训、数值积分或渲染误差。0.08 个百分点的差异很小。以正视 6.35 mm 为例，筛查后 32 块样品均值为 32.28%，样品间标准差为 4.03 个百分点。它们的单块透射率无法从一个均匀模型中恢复。

### 反射光

320 × 320、512 spp、全厚度、0° 和 20°，暖色漫反射、方向光和均匀白环境。用 GBuffer 世界坐标回投检查两个参考机位的像素偏差。16³ 模型相对网格 PathTracer 的有效区线性 RGB 平均绝对误差在正视时为 Macrofacet 0.0528、双核 0.0505，在 20° 时为 0.0602 和 0.0586。两者的反射外观非常接近，且都没有恢复孔壁的精细边缘。反射图只作外观对照，图中还包含法线、截面、阴影、间接光和像素滤波差异。

[原始测量表](../../build/Spinodoid/native.csv) · [汇总](../../build/Spinodoid/scores.csv) · [三角网格核验](../../build/Spinodoid/reference.csv) · [独立样品](../../build/Spinodoid/cohort.csv) · [配对区间](../../build/Spinodoid/cohort-scores.csv) · [支撑风险](../../build/Spinodoid/layers.csv)

## 复现

本次在 Windows、RTX 4060 Laptop、Python 3.10、NumPy 2.2.6、SciPy 1.15.3、PyTorch 2.12.0+cu130、D3D12 Release 下运行。离线训练复用了 ../Poplar/Reference.cpp 的体素 DDA 和 ../Poplar/LongRange/Line.cu 的条件采样及梯度。首次编译辅助库需要 MSVC 和 NVCC。网格坐标内部使用 500 个计算单位对应 25.4 mm，数值 500 在这里不表示微米。生成场使用 ../../scripts/JointGPIS.py 和 Falcor 的 blosc.dll。

以下命令假设已按项目 README 编译 Windows Release，并有与 Falcor 匹配的 Python 环境。下列附加包只用于重建和核验几何。已经烘焙好的模型可以直接用 Mogwai 查看。完整重跑会在 Models 下重写本实验的模型，并在 build/Spinodoid 下生成中间文件。

~~~powershell
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '3'
$env:OMP_NUM_THREADS = '10'
$release = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$release;$env:PATH"
$env:PYTHONPATH = "$release/python"
$env:FALCOR_DEVMODE = '0'

python -m pip install --only-binary=:all: --no-deps --target build/Spinodoid/tools -r Scene/Spinodoid/requirements-geometry.txt

python Scene/Spinodoid/Design.py
python Scene/Spinodoid/Screen.py
python Scene/Spinodoid/Mesh.py
python Scene/Spinodoid/Layers.py
python Scene/Spinodoid/Measure.py
python Scene/Spinodoid/Volume.py
python Scene/Spinodoid/Waves.py
python Scene/Spinodoid/Learn.py
python Scene/Spinodoid/Diagnostics.py

python Scene/Spinodoid/Camera.py
python Scene/Spinodoid/Native.py --width 256 --spp 256
python Scene/Spinodoid/Benchmark.py
python Scene/Spinodoid/Cohort.py

python Scene/Spinodoid/RenderPT.py --size 1200 --spp 768 --studio
python Scene/Spinodoid/RenderPT.py --size 320 --spp 512 --angle 0 --name mesh-0
python Scene/Spinodoid/RenderPT.py --size 320 --spp 512 --angle 20 --name mesh-20
python Scene/Spinodoid/Native.py --width 320 --spp 512 --angles 0 20 --depths 8 --levels design 0 8 16 --methods macro dual --out reflect --reflect

python Scene/Spinodoid/MakeReport.py
python Scene/Spinodoid/Verify.py
.\build\windows-vs2022\bin\Release\Mogwai.exe --headless --script .\Scene\Spinodoid\TestViewer.py
.\Scene\Spinodoid\Previews.ps1
~~~

Verify.py 解压并验证全部 44 个 JGP1 文件、裁切一致性、两种核的局部矩、体素参考、PLY 几何和报告测量值。TestViewer.py 在无窗口 Mogwai 中验证 12 组切换，结果在 build/Spinodoid/viewer.txt。可选的 Previews.ps1 使用本地 Edge 导出静态图并检查桌面和窄屏各 132 个交互状态。

训练和渲染使用固定随机种子，GPU 原子累加、浮点运算和帧种子可能使不同环境的末位略有差异。Cohort.py 和 Native.py 的 --resume 选项可续跑同一配置。改变设计、筛查半径、拟合参数或采样方法时，请按默认方式重建结果。
