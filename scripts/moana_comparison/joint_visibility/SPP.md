# M1 灌木的等误差采样对照

[交互曲线和预览](../../../captures/moana-spp/report/compare.html) · [分档均值](../../../captures/moana-spp/report/metrics.csv) · [单次结果](../../../captures/moana-spp/report/seeds.csv) · [4096 spp 验证](../../../captures/moana-spp/report/endpoint.csv)

沿用 [Bitmask 点数对照](DENSITY.md) 的两组六株灌木、原始光照、M1 相机和 Lambert 直接光照。三档均切换所有体素的 BVH 掩码，每体素 32、128 或 512 个表面点，16 个存储方向。每档烘焙数据固定。取 1280 × 540 投影中的两块 128 × 96 区域。主体区域由已有 PBRT 黑地面图上的线性亮度 Y > 0.005 定义，共 194 和 223 个像素。

每组独立渲染一张 PBRT 4096 spp 参考图。横轴取 1 到 512 的 2 的幂次。PBRT 用 ZSobol，每档按自己的样本数配置，种子为 0、38579 和 62851，参考图种子为 312031。Falcor 对同一条序列逐档保存前缀，三条序列从帧索引 8、2056 和 8200 开始，各种掩码共享索引。额外的 Falcor 4096 spp 从 16392 开始，分八段累积，每段 512 帧，用双精度平均八张等权图。每次分段只重置累积器。

亮度 MAE、RMSE 与平均有符号差值均在线性 Y 上计算。FLIP 用 0 EV、ACES、8 位 sRGB 和 67 PPD，在整个裁剪区运行本地 flip.exe，核对浮点图均值后再按主体选区统计。各指标先分别计算三次，再取算术平均和样本标准差。噪声是每像素跨序列亮度样本方差在选区平均后的平方根。

达标取从该档到 512 spp 各档平均值均不超过阈值的首个实测档。独立的 4096 spp 单次验证单列。参考图有有限采样误差。两个渲染器的采样器、颜色处理和单样本计算不同，达标档位只反映当前实现的样本需求。

## 复现

在本机已有两组 PBRT 输入、Moana 批处理程序和 [体素点数实验](DENSITY.md) 生成的默认掩码及独立 Mogwai 运行目录后，从仓库根目录运行以下命令。PBRT 的 --resume 选项复用已有匹配的输出。

~~~powershell
$study = "scripts/moana_comparison/joint_visibility"
$python = "$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe"
python -B "$study/spp_falcor.py" original moana
& $python -B -X utf8 "$study/spp_pbrt.py" --resume
& $python -B -X utf8 "$study/spp_report.py"
~~~
