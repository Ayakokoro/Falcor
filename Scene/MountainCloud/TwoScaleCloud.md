# Disney 云的双尺度 GPIS 降采样

后续的[连续空间双尺度实验](SpatialCloud.md)将粗块的均值和方差占比接入 Falcor，并用跨体素射线重新拟合与验证。

这个离线实验检查一个粗体素能否保留细密度网格的平均首碰分布和前后段透射率相关性。每个粗体素有一组参数，各方向共用。实验没有修改 Falcor 的渲染默认值，没有跨块传递随机系数，也没有估计多次散射。

## 复现

先按 [Sunrise.md](Sunrise.md) 准备项目的 Windows Release 构建与 Disney 云布局。脚本使用 NumPy、SciPy 和已有的 MSVC 工具链，自动编译两个小型 CPU 工具。未预过滤云布局缺失时，用已有的 CloudLayoutBake 和 Disney 原始资产重建。资产来源见 [SunriseCredits.md](SunriseCredits.md)。

~~~powershell
python -B Scene/MountainCloud/PrepareTwoScaleCloud.py
python -B Scene/MountainCloud/TwoScaleSurvival.py --split train
python -B Scene/MountainCloud/TwoScaleSurvival.py --split test
python -B Scene/MountainCloud/FitTwoScaleCloud.py
python -B Scene/MountainCloud/ReportTwoScaleCloud.py
python -B Scene/MountainCloud/TwoScaleSurvival.py --split repeat
python -B Scene/MountainCloud/FitTwoScaleCloud.py --repeat
~~~

打开 [交互报告](../../build/sunrise/two-scale/report.html) 查看结果。可切换轴向和高度、点击体素查看 17 个距离上的曲线。输出位于 `build/sunrise/two-scale`。

| 文件 | 内容 |
| --- | --- |
| raw_16.npz、filtered_16.npz | 每块平均密度与六个方向的训练曲线 |
| raw_ref.npz、filtered_ref.npz | 改用更密横向采样的参考曲线 |
| lut_train.npz、lut_test.npz、lut_repeat.npz | 用三条独立随机流生成的局部生存曲线表 |
| raw_fit.npz、filtered_fit.npz | 各方法的测试预测、拟合参数、参考曲线和筛选掩码 |
| metrics.csv、metrics_repeat.csv | 所有方法的联合拟合和留轴指标，重复测试使用相同参数 |

## 训练目标

原云的每条确定射线遵守 Beer–Lambert 定律。把 $16^3$ 个间距为 0.021 的细格合为一个边长 $H=0.336$ 的粗体素。只取完整块，得到 $35\times6\times32$ 个粗体素。对每个轴的正向与反向，各从入射面均匀采样 $16^2$ 条平行细射线，逐段积分三线性插值的密度。对第 $j$ 条子射线，消光系数为 $13\rho_j$。方向 $a$、符号 $\pm$ 下的透射率为

$$
T_{a,\pm}(s)=\frac{1}{256}\sum_{j=1}^{256}
\exp\left[-13\int_0^s \rho_{a,\pm,j}(t)\,dt\right].
$$

从两端使用同一组横向位置。按正向传播距离 $s$ 切分，取

$$
D_a(s)=T_{a,+}(H)-T_{a,+}(s)T_{a,-}(H-s).
$$

$D_a$ 等于同一子射线上两段透射率的协方差。它衡量丢失横向位置后，独立相乘会带来多大误差。即使两段的平均消光不同，这个定义依然成立。验证时每细格面换用 $2\times2$ 个 Gauss 积分点，每方向 1,024 条不同位置的参考子射线。两套参考来自同一云布局。

## 固定格点模型

将总振幅归一化为 1，归一化均值为 $u$。令 $Z_S,Z_L$ 是由两条独立高斯系数序列卷积生成的近似单位方差 SE 过程。

$$
F(t)=u+\sqrt{1-w_L}\, Z_S(t;\ell_S)+\sqrt{w_L}\, Z_L(t;\ell_L).
$$

两路共用 $\Delta=0.5\ell_S$ 的格点。沿用 LatticeNoise.slang 中 varyingWeight 的高斯权重、3 倍相关长度的支撑半径和末端平滑衰减。先合并两路的场值与解析斜率，每个区间只构造一条 Hermite 三次曲线。CPU 实验使用双精度与周期高斯噪声卷积，按粗块选本地格距。未运行 GPU 路径追踪器，也未模拟全场最短长度决定的统一格距、八叉树裁剪或反弹条件。

以场为正的格点为起点，预测

$$
S_\theta(s)=
\frac{P(\min_{0\le t\le s}F(t)>0)}{P(F(0)>0)},\qquad
D_\theta(s)=S_\theta(H)-S_\theta(s)S_\theta(H-s).
$$

[CloudFirstPassage.cpp](Tools/CloudFirstPassage.cpp) 在三次曲线上检查端点和内部极小值，对不同均值阈值统计首次失败位置。四分之一格距的统计切点只用于读取生存率。每次启动都用小型解析样例核查包含双根穿越和周期边界的区间。每批轨迹有 $2^{17}$ 个格点，训练、测试、复测分别为 128、256、96 批。重叠起点有相关性，格点数不等于独立样本量。

[FitTwoScaleCloud.py](FitTwoScaleCloud.py) 在 $s_k=kH/16$ 上优化

$$
\mathcal L=\frac{1}{32|\mathcal A|}
\sum_{a\in\mathcal A}\sum_{b\in\{+,-\}}\sum_{k=1}^{16}\big[S_\theta(s_k)-T_{a,b}(s_k)\big]^2
+\frac{\gamma}{|\mathcal A|}\sum_{a\in\mathcal A}
\big[D_\theta(H/2)-D_a(H/2)\big]^2.
$$

常规方法取 $\gamma=0$，后缀 D 取 $\gamma=1$。指数基线分别使用真实体平均密度和独立优化的一个消光率。任意标量常数消光率都给出 $D=0$。单核固定 $w_L=0$，等方差双核固定为 0.5。自由双核允许退回单核。候选均值 $u$ 从 −1.5 到 4，每隔 0.025 建表。先选近邻曲线，再在相邻均值间插值细化，属于有限搜索。长短比为 4、16、64 或 128，最长相关长度不超过 $H$，方差占比候选为 0.01、0.025、0.0625、0.125、0.25、0.5、0.75 和 0.9。受限组长短比不超过 16，每块最多 104 个格距。固定尺度组取 $\ell_S=0.021,\ \ell_L=0.336$，每块 32 个格距。

参数数组 param_方法名 按 [z,y,x,4] 保存，末维为 $(u,\ell_S,\ell_L,w_L)$。预测按 [z,y,x,17] 保存，truth 的后三维是 [轴 x/y/z, 正向/反向, 距离]。纯真空使用全 1 的生存曲线。拟合表不包含空间连续性约束，直接跨格拼接可能引入不连续。

## 结果与限制

按训练射线的整段透射率介于 5% 与 95% 之间选出半透明块与轴向组合，预过滤云有 5,491 组，未预过滤云有 5,155 组。分别对每个轴评分。下表统一使用百分点，T 误差为所有正反向非零距离上的 RMSE，D 误差为半程 RMSE。留轴时依次拿掉一轴的两面，仅用另外两轴拟合。

| 预过滤云 | T 误差 | D 均值 | D 误差 | 留轴 T 误差 | 留轴 D 误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 参考 | — | 1.829 | — | — | — |
| 体平均密度 | 7.051 | 0 | 2.911 | 7.051 | 2.911 |
| 优化指数 | 6.103 | 0 | 2.911 | 6.244 | 2.911 |
| 单核联合 | 6.103 | −0.010 | 2.915 | 6.247 | 2.923 |
| 自由双核，仅拟合 T | 6.030 | 1.378 | 2.044 | 6.291 | 2.811 |
| 自由双核联合 | 6.049 | 1.728 | 1.612 | 6.271 | 2.390 |
| 受限双核联合 | 6.049 | 1.708 | 1.623 | 6.271 | 2.364 |
| 固定尺度联合 | 6.069 | 1.726 | 1.652 | 6.261 | 2.371 |

自由双核联合拟合也将未预过滤云的 D 误差从单核联合的 3.561 降到 2.023。预过滤云中除半程外的其他 14 个内部切分点上，D 误差从 2.172 降至 1.262。这些位置参与曲线损失，但其 D 没有直接参与拟合。用独立噪声复测，两套资产、各方法和两种验证方式下 T 和 D 的 RMSE 变化均小于 0.01 个百分点。

三个方向共用一条曲线使预过滤云的逐方向 T 误差下界达到 6.015。双核能恢复局部正相关，对新轴的 T 预测没有显示出优势。当前结果不能推断整幅云图、完整光照、帧率或跨块传输的提升。
