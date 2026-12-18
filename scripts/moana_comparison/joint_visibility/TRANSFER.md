# 联合可见性的跨场景检查

[交互对照](../../../captures/moana-transfer/report/compare.html) · [逐图指标](../../../captures/moana-transfer/report/metrics.csv) · [逐体素误差汇总](../../../captures/moana-transfer/voxel_errors.json)

在原六株灌木上训练后，固定四个共享函数、32³ 查找表及每个通道的量化范围。双指数固定 β 为 4 和 64。每个新法线组都对该组几何重新求解系数。每组 128 个面积分层点，64 个球面方向和 2°、5°、10°、20° 补角。训练只访问几何，参考图用于评估。新旧查找表已逐字节核对。

新测试在每个着色点使用实际观察方向。未压缩 BVH 对照对八面体上的相机投影联合面积和相机投影可见面积分别插值再相除。Greasewood 和 Japanese Cypress 的三个入射方向直接由独立 BVH 射线计算。Moana 的环境和面光源按 64 个入射方向插值。实际查询仍有离散方向和有限采样误差。

| 场景 | 对照方式 | 体素载荷数 | 活跃法线组数 |
|---|---|---:|---:|
| Greasewood | 64³ 档，64 × 64，1024 spp，三组方向光，Mesh PT | 22,745 | 146,276 |
| Japanese Cypress | 64³ 档，64 × 64，1024 spp，三组方向光，Mesh PT | 3,486 | 21,405 |
| Moana 新六株 | 原 1024 档体素尺度，M1 1280 × 540 裁切 128 × 96，512 spp，PBRT 原光照 | 1,124 | 8,457 |

Moana 采用不同的六个 isBayCedarA1-DunesB 实例，裁切区域与原六株无交集。叶片库有共享。黑地面对照用于区分背景混入。Greasewood 旧掩码路径已失效，由白底网格图恢复的 1,346 像素掩码复现了旧参考像素数和三组参考亮度。旧 GPU 与本次 CPU 烘焙在 Greasewood 有一个法线组的数量差异。每个新场景的六种渲染方式共用新几何与材质，关闭内部可见性的图像对旧控制组最大 RGB RMSE 为 4.57e−6。

报告中的亮度和 MAE 来自线性图，LDR-FLIP 采用 0 EV、ACES 曲线、8 位 sRGB、67 PPD，同一场景内可直接比较。原六株报告采用直接裁切至 [0, 1] 的显示方式，两个报告的 FLIP 数值不宜直接比较。新测试各项耗时来自单次同步测量，包含帧循环与回读，有部分任务并行，不能用于判断微小性能差异。

## 逐体素误差

每个体素对 64 个观察方向和 3 个独立测试光方向统计各法线组的条件可见性绝对误差。按拟合时的法线组面积幅度、观察余弦及入射余弦加权，再按体素汇总分位数。跳过没有可见样本的方向对和没有有效权重的体素。统计使用与拟合相同的表面点和视向，测试入射方向不参与拟合。Moana 的三组方向只用于几何诊断。

| 场景 | 可统计体素 | 双指数 MAE 的 P95 | 共享基 MAE 的 P95 | 双指数相对关闭恶化超过 0.05 的体素 | 共享基相对关闭恶化超过 0.05 的体素 |
|---|---:|---:|---:|---:|---:|
| Greasewood | 22,382 | 0.1300 | 0.1152 | 231 | 115 |
| Japanese Cypress | 3,376 | 0.1268 | 0.1065 | 18 | 10 |
| Moana 新六株 | 1,098 | 0.1303 | 0.1255 | 9 | 7 |

0.05 是此次报告的诊断阈值，表示可见性绝对误差增加 5 个百分点。各体素同等计数，不能解读为画面有相同比例的像素出错。原始表位于各场景 fit/voxel_errors.csv，payload 是该次烘焙的紧凑载荷编号。

## 复现

在本机已有[六株实验](README.md)的模型、烘焙器、原始脚本、方向光对照数据以及 Release 构建基础上，从仓库根目录使用 VS 2022 x64 开发者 PowerShell。重复运行会更新本次测试输出。入口只供独立测试使用。

~~~powershell
$j = "scripts/moana_comparison/joint_visibility"
$analysisPython = "$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe"
python -B LargeSceneVoxelization/scripts/transfer_bvh.py cypress greasewood
python "$j/transfer_moana.py" prepare bake pack
& $analysisPython -X utf8 "$j/transfer_moana.py" reference
foreach ($case in "moana","cypress","greasewood") { python "$j/fit.py" $case }
python "$j/build.py" --transfer
python "$j/transfer_render.py" cypress greasewood moana moana-black
python "$j/transfer_audit.py"
& $analysisPython -X utf8 "$j/transfer_report.py"
~~~
