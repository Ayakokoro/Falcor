# 杨木微 CT 的跨分辨率渲染

后续的[跨体素长程透射率实验](LongRange/README.md)保留这里的局部烘焙作为基线，增加了整段监督、带符号双核、四尺度与混合 GP 的对照。[交互报告](../../build/Poplar/LongRange/report.html)可切换模型、角度和分辨率。

[交互对照](../../build/Poplar/report.html) · [逐像素指标](../../build/Poplar/metrics.csv) · [按体素投影分块的指标](../../build/Poplar/pixel-scale.csv) · [烘焙参数](Bake.json)

## 在 Mogwai 中查看

在 Falcor 根目录启动。随场景附有九份 JGP1 文件，查看不需要重新拟合。Poplar.pyscene 只提供相机，几何由 RenderGPIS.py 加载。

~~~powershell
.\build\windows-vs2022\bin\Release\Mogwai.exe --script .\Scene\Poplar\RenderGPIS.py
~~~

默认使用 32³ 双核和完整光照。控制台支持以下操作。

~~~python
poplar_show("macro")   # 固定上界 Delta Tracking
poplar_show("single")  # 单核 Lattice
poplar_show("dual")    # 双核 Lattice
poplar_lod(16)         # 同步切换到 32、16 或 8 个体素
poplar_view(30)        # 绕 Y 轴旋转，正视为 0
poplar_lighting(False) # 白色为命中，黑色为穿过。累积图的补值为透射率
poplar_lighting(True)
~~~

## 数据与参考

[Tim Koddenberg, 2025 的原始数据](https://zenodo.org/records/16525101) 与[配套论文](https://doi.org/10.1007/s00107-025-02329-6)。使用 Populus-binary data.zip，MD5 为 8018451a30977ee7bd70c4d0ee5233fd。将文件名排序后的 500 张 TIFF 中的白色组织转成 True，黑色孔隙转成 False，未平滑或重采样。Poplar-500.npz 的 solid 为 ZYX 顺序，原始体素边长 1 μm，整体归一到世界空间 [−0.5, 0.5]³。

Reference.cpp 对二值体素逐格遍历。参考几何含切面，采用体素面的轴对齐法线。相机距原点 4，焦距 72 mm，传感器高度 24 mm，正视与绕 Y 轴 30°，共用帐篷像素滤波。所有方法使用同一假设的 Lambert 反照率 (0.65, 0.46, 0.26)，光源方向为归一化的 (−0.45, 0.6, 1)，RGB 辐照度均为 4。黑色环境，无地面，显式阴影、俄罗斯轮盘赌与最多 20 次反弹。这里评估不透明木质壁形成的孔道，未测量实际木材的吸收、散射或 BSDF。

## 烘焙与渲染

每档有 $N^3$ 个体素与 $(N+1)^3$ 个节点。每档都从原始 500³ 数据统计，自身的视图渲染结果不参与训练。

1. 从孔隙体素中心出发，对正负三个坐标轴统计长度 $d=1,2,4,8,16,32,64$ 个原始体素的无碰撞线段。起点到终点包含 $d+1$ 个样本。超出扫描范围的线段不参与分母。先在原扫描上求连续空段，再以 $5^3$ 的块汇总起点计数，按块中心的三线性权重分配给节点。局部目标 $T_i(d)$ 为加权成功数除以加权有效数。
2. 以局部孔隙率 $p_i$ 确定 $u_i=\Phi^{-1}(\mathrm{clamp}(p_i,0.07,0.995))$。取 $\sigma=1/500$，$\mu_i=\sigma u_i$。这是以符号编码占据率的场，均值没有到最近木壁的距离含义。
3. 对各模型、各坐标轴分别用全部 7 个长度求全局最小均方误差的长度锚点 $\ell_0$。局部只取不超过约一个粗格的距离，32、16、8 档分别用到 16、32、64。每节点每轴在 $[0.5\ell_0,2\ell_0]$ 上搜索 49 个对数间隔候选，最小化按有效样本量加权的平均平方误差加 $0.0004\log^2(\ell/\ell_0)$。范围限制用于稳定样本稀少的区域。在 32 档约 27% 至 35% 的分轴估计触及边界。
4. Macrofacet 用局部平稳公式 $T(d)=\exp[-d\phi(u)/(\sqrt{2\pi}\Phi(u)\ell)]$ 拟合。这里 $\phi,\Phi$ 为标准正态密度与分布函数。Lattice 用项目的一维首碰生存率查找表。单核长分量方差为零。双核采用预筛选所得固定长短长度比 16 与方差各半。Survival.npz 从 TwoScaleSurvival.py 的训练表提取两组曲线。拟合表以短核格距采样两分量，渲染时各核有独立格距，实际结果还受空间变化与非平稳梯度影响。
5. 存储 XYZ 对角精度张量并三线性插值。Lattice 沿射线使用各分量的方向相关长度保守下界的 0.5 倍作为固定格距，三次 Hermite 求首根，延续 Renewal+。Macrofacet 用固定上界 Delta Tracking，实际渲染包含空间变化的局部消光率。两条路径均使用 3σ 八叉树设置，当前扫描内所有节点都在带内，实际没有大块空区可裁剪。
6. 两条路径的 jointClipToBounds 默认关闭。本样本开启它，在切面处，Lattice 用同一次场采样的负号判断木壁，Macrofacet 以 $\Phi(-u)$ 的概率命中木壁，其余射线进入内部。切面法线取边界外法线。

## 复现

需要 VS 2022、Release 构建、NumPy、SciPy 与 Falcor 的 Python 绑定。保留打包的 Survival.npz 即可重烘焙。若要重新生成查找表，运行 python -B Scene/MountainCloud/TwoScaleSurvival.py --split train，再给 Bake.py 添加 --extract-lut build/sunrise/two-scale/lut_train.npz。

~~~powershell
cmake --build build/windows-vs2022 --config Release --target LatticeGPISPass Mogwai --parallel 6
$release = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$release;$env:PATH"
$env:PYTHONPATH = "$release/python"
$env:FALCOR_DEVMODE = "0"
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python -B Scene/Poplar/Bake.py --levels 32 16 8
python -B Scene/Poplar/Test.py --gpu
python -B Scene/Poplar/Reference.py --width 160 --spp 2048
python -B Scene/Poplar/RenderGPIS.py --width 160 --spp 256
python -B Scene/Poplar/Report.py
python -B Scene/Poplar/RenderGPIS.py --width 160 --spp 256 --seed 104729 --output build/Poplar/repeat
Copy-Item -LiteralPath build/Poplar/ref-front.npz,build/Poplar/ref-oblique.npz -Destination build/Poplar/repeat
python -B Scene/Poplar/Report.py --folder build/Poplar/repeat
~~~

## 如何解释结果

主报告使用 160²，完整落在立方体投影内的像素参与统计。可切换体素约一像素的视图，它将原始线性观测值按 4×4、8×8、16×16 分块平均后重新计算指标。边缘块剔除使不同档位的评价范围发生变化。每档都与对应范围的参考比较。

正视 8³ 的平均透射率，参考为 15.13%，双核为 15.63%，单核为 9.47%。对应的逐像素透射率 MAE，双核为 19.39 个百分点，单核为 15.78 个百分点。平均直通光量接近时，孔道的位置和形状仍可能偏差很大。原先的局部筛选从孔隙内部起步，只测试到 64 μm。这里的相机从扫描外出发，正视中心光线可贯穿 500 μm。两项实验回答的问题不同。
