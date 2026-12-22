# 数据、实现和复现实验

从 Falcor 仓库根目录运行。查看烘焙好的模型只需要[入口说明](README.md)。以下步骤用于重做数值实验。输出保存在 `build/Poplar/LongRange`，原场景与旧图像不会被新结果替换。重新运行同名实验会覆盖它自己目录内的结果。

## 环境

本次使用 Windows、VS 2022、D3D12、RTX 4060 Laptop、Python 3.10、NumPy、SciPy、CUDA 工具包和支持 CUDA 的 PyTorch。`Line.py` 通过 nvcc 为当前显卡编译 `Line.cu`，按源码哈希缓存动态库。它从 PyTorch 接收 GPU 指针，沿用当前 CUDA 流，无需编译 PyTorch C++ 扩展。拟合与 Falcor 渲染在不同 Python 进程中运行。随机种子固定，GPU 上浮点原子累加次序仍可能有细微差异。

```powershell
cmake --build build/windows-vs2022 --config Release --target LatticeGPISPass Mogwai --parallel 6
$release = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$release;$env:PATH"
$env:PYTHONPATH = "$release/python"
$env:FALCOR_DEVMODE = "0"
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "12"
$lr = "Scene/Poplar/LongRange"
$out = "build/Poplar/LongRange"
```

原始输入为 [Tim Koddenberg 的杨木二值扫描](https://zenodo.org/records/16525101)。`../Poplar-500.npz` 使用 ZYX 坐标。`../Bake.json` 和九个原始 JGP1 用于初始化。旧烘焙在 CT 上统计局部条件生存率并估计全局尺度锚点。详细步骤见[原场景](../README.md)。

## 最短复现路径

只重做 16³ 带符号双核。示例结果写入单独的 `example` 目录。

```powershell
python -B "$lr/Rays.py"
python -B "$lr/Groups.py"
python -B "$lr/TestLine.py"
python -B "$lr/Fit.py" --methods free --levels 16 --run example --steps 4800 --axis-groups --moment 2
python -B "$lr/Evaluate.py" --runs example --levels 16 --methods free --out example-scores
python -B Scene/Poplar/RenderGPIS.py --methods free --levels 16 --folder "$out/example" --output "$out/example-render" --width 160 --spp 256
```

`Rays.py` 的每行包含世界坐标换算成 μm 后的三维起点、单位方向、区间长度和 DDA 首碰距离。所有产生的起点和请求终点都在立方体内，包括合法的边界点。起点实心则首碰距离记为 0，未碰到记为正无穷。用 `H>D` 判定通行。随机射线恰好在终点碰到体素面的概率为零，轴向精确统计使用体素中心。

`Fit.py` 的普通训练在近轴锥内增加样本，均匀采样方位与正反向。极角落在 0.05°–2°、2°–10°、10°–50°、50°–90° 的概率依次为 35%、35%、22%、8%。约 48% 的起点在主方向的入射面。长度分布含 9% 的零长度，29% 对数均匀的 1–64 μm，32% 的 64–300 μm，其余分配给 300–500 μm 和部分 500 μm 的长段。每步由训练表有放回抽样，未使用相机像素位置、光照图像和法线标签。

`Groups.py` 增加 32 组轴向与距离组合，每组 32,768 条加扰 Sobol 射线。使用 `--axis-groups` 后，每步随机选 4 组，各 512 条，替代普通射线批次的四分之一。`--moment 2` 再对分组残差均值加权。零长度和短距离的监督仍在。轴向校准模型的 0° 方向属于已监督方向，绝大部分测试距离以及所有独立斜向与实际相机均未直接用于校准。

## 反例和存在性验证

```powershell
python -B "$lr/Bounds.py"
python -B "$lr/Intervals.py"
python -B "$lr/Cases.py"
python -B "$lr/Bridge.py"
```

- `Bounds.py` 穷举规定起点、半长、三轴及三级网格的覆盖范围。额外的端点事件用二元高斯 CDF 反解潜变量夹角，检查三角不等式和角度和。最终证书使用独立积分实现核对。
- `Intervals.py` 在 Z 方向选择能严格检验包含关系的窗口。它评估的是反例的存在性，不用选中的极端误差代表整块扫描。
- `Cases.py` 从原始 CT 重新取数，验证有符号的秩二构造和双 GP 混合，每个例子使用 $2^{21}$ 次采样。
- `Bridge.py` 在独立的 16 格一维桥接构造上按实际有限格点内积求长度。此处按整段长度缩放坐标，短核与长核均保留独立格距。它是局部构造的数值验证，实际三维拟合的结果在 `Windows.py` 中另测。

## 模型与计分

| 名称 | 数学约束 | 原生 A/B 测试 |
|---|---|---|
| macro | 单尺度局部率，方向导数参与消光 | 固定上界 Delta |
| single | 一个随位置变化的对角精度 | Lattice |
| fixed | 双核等方差，长度比固定 16 | Lattice |
| dual | 两组自由精度，非负权重 | Lattice |
| positive | 与 dual 同一表示，条件估计器只消去短核的常量方向 | 可导出 JGP1 |
| free | 全正初始化，长核允许变号 | Lattice |
| signed | 交替符号初始化，长核允许变号 | Lattice |
| absfree / rectify | 对 free / signed 在插值后取长核系数绝对值，冻结模型 | 离线消融 |
| absfit / folded | 与上一行相同，分别从全正和交替符号重新训练 | 离线消融 |
| four | 四组独立正核，三个球面角控制幅度 | 离线表示对照 |
| mix / mixdual | 两个单核或双核 GP，整段共享一个分量 | 两次独立首碰渲染后按概率求和 |

以 `full` 表示普通整段拟合。`rep2` 和 `rep3` 是不同射线集与种子。`cell` 使用同一组起点，最长到达首个粗体素面前。`hold` 冻结原先局部均值。`augmented` 额外使用轴向样本。`moment` 给同一批轴向样本再加均值项。`calibrated4800` 将校准训练延长到 4,800 步，随场景打包。

默认使用 1,600 步 Adam，初始学习率 0.032，余弦降至初值的 7%，批量 8,192。各节点对数长度限制在该尺度全局锚点的 0.5 到 4 倍之间。多尺度的锚点为双核局部烘焙的短尺度乘 1、16 或 1、4、16、64。长度各自独立调整，四尺度的顺序不作硬性约束。训练和评估的白噪声格距固定为各尺度保守投影相关长度下界的 0.5 倍。

训练时在每段的两端及均匀内部检查点检查通行。点间隔上限为 $\min(\Delta_{\rm short},0.4h)$ 乘 `--step`，$h$ 是粗体素边长。训练取 0.8，标准评估取 0.5，精细验证取 0.25。Macrofacet 使用 $0.2h$ 乘同一因子。格距与检查步幅相互独立。`TestLine.py` 通过固定包络的有限差分检查所有路径的梯度，并验证零长度极限、常量消光率和正反向一致性。

分块 MAE 的 16 × 16 个分区与三维体素数量相互独立。每个测试方向和长度在主坐标以外的两个方向上均匀划分所有合法起点。每个分区取预测与参考的均值差绝对值。各窗口等权，避免让近乎全黑的横向窗口掩盖主方向的偏差。表中 Brier 使用两组独立预测的残差乘积去掉 Monte Carlo 方差，MAE 与联合 TV 直接按估计均值计算，仍有有限样本影响。

## 全部实验的命令

如需重建参考图、原局部体素和两组原场景渲染，先按[原场景](../README.md)运行。下面各节沿用开头的环境变量。在同一个目录再次运行会刷新同名输出。交互报告需要所有组，单独拟合不需要运行全部命令。

### 建立数据与主对照

```powershell
python -B "$lr/Rays.py"
python -B "$lr/Groups.py"
python -B "$lr/Interior.py"
python -B "$lr/TestLine.py"
python -B "$lr/Curves.py" --ct
python -B "$lr/Fit.py" --run full --methods macro single dual fixed signed free folded positive absfit four mix mixdual
python -B "$lr/Evaluate.py" --runs local full --methods macro single dual fixed signed free folded positive absfit four mix mixdual rectify absfree --summary main.csv
python -B "$lr/Memory.py" --methods macro single fixed dual signed free absfree mix mixdual four
python -B "$lr/Restart.py"
python -B "$lr/Restart.py" --step 0.25 --pairs 128 --seed 831733 --output restart-fine.csv
python -B "$lr/Correlations.py"
python -B "$lr/Curves.py"
python -B "$lr/Windows.py"
python -B "$lr/Calibrate.py"
```

在 `Windows.py` 和 `Calibrate.py` 前需完成上文反例部分。`calibration/results.csv` 是在真实三维体素场上对单个罕见孔道的额外样本内校准。它与 `moment` 的全局均值校准用途不同。`Calibrate.py` 从普通的整段模型出发，单独拟合中心与覆盖范围，保持其余节点不变。对照结果中的 `shifted_pp` 把三个测量截面从 0、128、256 改为 8、120、244。

### 消融与独立训练

```powershell
python -B "$lr/Fit.py" --run cell --horizon cell --methods macro single dual signed mixdual
python -B "$lr/Evaluate.py" --runs cell --methods macro single dual signed mixdual --summary cell.csv
python -B "$lr/Fit.py" --run hold --hold-u --methods macro single dual signed
python -B "$lr/Evaluate.py" --runs hold --methods macro single dual signed --summary hold.csv
python -B "$lr/Rays.py" --seed 212121 --training-file train2.npy --test-file -
python -B "$lr/Rays.py" --seed 9877 --training-file train3.npy --test-file -
python -B "$lr/Fit.py" --run rep2 --seed 724345 --training-file train2.npy --methods macro single dual positive signed free absfit mix mixdual four
python -B "$lr/Fit.py" --run rep3 --seed 251747 --training-file train3.npy --methods macro single dual positive signed free absfit mix mixdual four
python -B "$lr/Evaluate.py" --runs rep2 rep3 --methods macro single dual positive signed free absfree absfit mix mixdual four --summary repetitions.csv
python -B "$lr/Evaluate.py" --runs full --levels 16 --out fine --methods macro single dual free four mix mixdual absfree --step 0.25 --pairs 128 --seed 806017
python -B "$lr/Fit.py" --levels 16 --run longopt --methods macro single dual free four mixdual --steps 4800
python -B "$lr/Evaluate.py" --levels 16 --runs longopt --methods macro single dual free four mixdual --summary longopt.csv
```

### 校准、额外内部窗口与烘焙文件

```powershell
python -B "$lr/Fit.py" --methods macro dual free --run augmented --axis-groups
python -B "$lr/Fit.py" --methods macro dual free --run moment --axis-groups --moment 2
python -B "$lr/Fit.py" --methods macro dual free --run calibrated4800 --axis-groups --moment 2 --steps 4800
python -B "$lr/Evaluate.py" --runs augmented moment calibrated4800 --methods macro dual free --summary moments.csv
python -B "$lr/Curves.py" --runs augmented moment --methods macro dual free --output curves-axis.csv
python -B "$lr/Curves.py" --runs calibrated4800 --methods macro dual free --output curves-4800.csv
python -B "$lr/Evaluate.py" --indices interior.npz --out interior --runs local full --methods macro single dual four free signed absfree mix mixdual --pairs 16 --summary base.csv
foreach ($run in @("augmented","moment","calibrated4800")) {
    python -B "$lr/Evaluate.py" --indices interior.npz --out interior --runs $run --methods macro dual free --pairs 16 --summary "$run.csv"
}
```

每个可渲染模型会在对应的输出目录写出 JGP1，另存用于数值分析的 NPZ 和参数 JSON。`python -B "$lr/Pack.py"` 会把 4,800 步校准结果写入场景的 `Models` 目录并更新校验清单。要保留原包时可直接用 `--folder` 读取构建目录的结果。

### 原生渲染与报告

```powershell
python -B Scene/Poplar/Test.py --gpu
python -B Scene/LenticularWeave/TestJointGrid.py --gpu --output "$out/regression"
.\build\windows-vs2022\bin\Release\Mogwai.exe --headless --script .\Scene\Poplar\LongRange\TestViewer.py
python -B "$lr/Capture.py" --skip-existing
python -B "$lr/CameraCheck.py"
python -B "$lr/CameraCheck.py" --run moment --renders calibrated --methods macro dual free
python -B "$lr/CameraCheck.py" --run calibrated4800 --renders refined --methods macro dual free
python -B "$lr/MakeReport.py"
python -B "$lr/TestReport.py"
.\Scene\Poplar\LongRange\Previews.ps1
python -B "$lr/Verify.py"
```

`Capture.py` 以 37183 和 104729 为主随机种子。第二次只重测首碰。混合模型两个独立分量各采 128 spp，第二分量种子另加 400003。复用之前的结果时按文件时间、分辨率、种子和样本数检查，若修改了着色器或测量逻辑请省略 `--skip-existing`。`TestViewer.py` 的结果写入 `viewer.txt`。`TestReport.py` 生成一个单独的 `test-ui.html`，用浏览器打开检查所有控件和图片解码。

`Previews.ps1` 用本机无窗口 Edge 从报告导出五张静态 PNG，必要时用 `-Browser` 指定 Chromium 浏览器路径。只读交互报告可跳过这一步。`Verify.py` 检查内嵌图片、三次训练统计、文件链接、原生结果与打包模型。若未导出静态图可加 `--skip-previews`。若重新训练时 GPU 原子求和产生了不同的末位数，请先用 `Pack.py` 保存自己训练的模型，或用 `--original-pack` 只检查场景原包与其校验清单的一致性。

## 结果索引

| 文件 | 内容 |
|---|---|
| [report.html](../../../build/Poplar/LongRange/report.html) | 图片与数值均内嵌，可离线切换 |
| [replication.csv](../../../build/Poplar/LongRange/replication.csv) | 三个独立训练集的均值、标准差、最小值和最大值 |
| [scores.csv](../../../build/Poplar/LongRange/scores.csv) 和 [windows.csv](../../../build/Poplar/LongRange/windows.csv) | 各批次、模型、分辨率、长度、角度和前后段 |
| [内部窗口](../../../build/Poplar/LongRange/interior/scores.csv) | 9 组额外斜向窗口，首尾都位于扫描内部 |
| [中点重启](../../../build/Poplar/LongRange/test/memory.csv) | 分离模型共享随机性的贡献与空间平均带来的相关性 |
| [每 4、2、1 格重启](../../../build/Poplar/LongRange/test/restart-fine.csv) 和 [标准精度](../../../build/Poplar/LongRange/test/restart.csv) | 对每个含两端的子段独立求 T，再除去各内切点的空隙率，按细射线求积后分块统计。每列独立估计量使用一组反向样本均值，不钳制有限样本的乘积 |
| [实际有限格点相关系数](../../../build/Poplar/LongRange/test/correlations.csv) | 每方向、长度、分辨率测量 46,080 个长距离点对。对变号和取绝对值两组配对计算 T、Brier 的变化 |
| [全轴向参考](../../../build/Poplar/LongRange/exact-curves.npz) 与 [曲线](../../../build/Poplar/LongRange/test/curves.csv) | 所有合法 CT 中心起点，逐长度结果 |
| [平均曲线校准](../../../build/Poplar/LongRange/test/curves-axis.csv) 与 [精调](../../../build/Poplar/LongRange/test/curves-4800.csv) | 同一组距离上的校准效果 |
| [高采样评估](../../../build/Poplar/LongRange/fine/scores.csv) 与 [三倍训练](../../../build/Poplar/LongRange/test/longopt.csv) | 16³ 数值敏感性与收敛对照 |
| [原生相机](../../../build/Poplar/LongRange/native.csv) | 实际 Falcor 画面与未降采样 CT 的比较 |
| [检查步幅](../../../build/Poplar/LongRange/render/quadrature.csv) 与 [精调相机](../../../build/Poplar/LongRange/refined/quadrature.csv) | 积分代理与原生渲染的平均 T、偏差和空间分块误差 |
