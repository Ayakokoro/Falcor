# 32 点 Bitmask 采样对照

[交互图像与 FLIP 热图](../../../captures/moana-mask-projection/report/compare.html) · [逐图指标](../../../captures/moana-mask-projection/report/metrics.csv) · [汇总](../../../captures/moana-mask-projection/report/summary.csv) · [共同可见方向对](../../../captures/moana-mask-projection/diagnostics/conditional.csv)

## 结果

对这两组 Moana 灌木，建议保留 A。三种方案共用几何、材质、相机、照明、Lambert 着色、帧种子和体素内 Embree BVH。每个有材质的体素分配 32 个点位，16 个方向共享，VBM1 每条 68 B。A 的几何、材质载荷及掩码与[上次 BVH 实验](MASK_BVH.md)逐字节相同，12 张 A 图的线性 RGB 也逐像素相同。

下表为原场景照明下的主体区域。Moana 每组 6 株，沿用 M1 的两个 128 × 96 裁剪和既有 512 spp PBRT 参考，主体分别为 194、223 个像素。亮度偏差按平均线性 Y 计算。MAE 为逐像素线性亮度绝对误差均值。FLIP 用本地 flip.exe 对 ACES 0 EV 的 8 位 sRGB 整图计算，67 PPD，校验整图均值后在浮点误差图上取主体均值。

| 主体 | 方法 | 平均 Y | 亮度偏差 | MAE | FLIP |
|---|---|---:|---:|---:|---:|
| 原六株，参考 0.13670 | A 面积 | 0.14495 | +6.03% | 0.02405 | 0.17435 |
| | B 主投影 | 0.16476 | +20.52% | 0.03600 | 0.27800 |
| | C 混合 | 0.16235 | +18.76% | 0.03452 | 0.26503 |
| 新六株，参考 0.25510 | A 面积 | 0.25575 | +0.26% | 0.03584 | 0.12832 |
| | B 主投影 | 0.28467 | +11.59% | 0.05201 | 0.23552 |
| | C 混合 | 0.28013 | +9.82% | 0.04947 | 0.22032 |

原六株的顺光与逆光下三组 FLIP 相差均小于 0.0005。侧光下 A、B、C 的亮度偏差分别为 +1.87%、+16.74%、+15.87%。在新六株核心区，三组分别为 +16.83%、+47.78%、+41.95%。主体均值会掩盖核心区误差。

Greasewood 与 Japanese Cypress 使用各自 64³ 档、64 × 64 图像和 1024 spp Mesh PT 参考。三种光照等权，Greasewood 的主体 FLIP 分别为 0.03865、0.03840、0.03820，Japanese Cypress 为 0.03447、0.03871、0.03788。小差值仅代表当前固定采样种子的结果。

## 采样与诊断

| 方案 | 插件目录名 | 点位来源 |
|---|---|---|
| A | mask | 对当前法线组的全部裁剪多边形按真实面积抽样 |
| B | paired | 对 64 × 64 主视图中朝向属于该组的最前层像素，按 Morton 顺序分层抽样，用像素中心和深度恢复表面点 |
| C | bvh | 随机选定每四个位中的一个沿用 A，其余沿用 B，完整体素共 8 个面积点和 24 个投影点 |

A 与 B 均要求至少一个组前向的存储方向通过 BVH 可见性测试。B 优先用不同像素，耗尽后循环使用已接受的像素中心。完全没有合格点时将该组标为无效。C 的组有效位取两者交集。三组均按原查询等权计数。相同预算下，B 重复点位比例在原六株、新六株、Greasewood 和 Japanese Cypress 分别为 5.12%、6.12%、9.87%、13.33%。每组的原始计数在各场景 bake/verified.json。

原六株的 512 个球面探测方向中，有效出射点数不超过 1 的投影权重占比由 A 的 25.13% 降到 B 的 7.13% 和 C 的 9.70%。可用样本变多，但主视图倾向选择外层叶片，不能保证其他视角的可见表面也被同样代表。

进一步遍历 16 个方向中心的观察和光照组合。仅保留 A、B、C 都有可见出射点的法线组，比较各自同时看得到光源的点所占比例。按组权重与两个正余弦的乘积加权，原六株 60°–120° 方向对保留 78.46% 的权重，A、B、C 的比例为 49.87%、62.80%、60.14%。该诊断排除了无有效样本时返回 1 的影响，反映不同点集上的条件可见性估计差异。它不能单独衡量绝对误差。

三种方法共用渲染代码。六组 Moana 测量的热身后帧循环与回读耗时中位数为 0.941、0.956、0.951 秒。小场景为 2.090、2.120、2.081 秒。采集期间存在其他 GPU 负载，耗时仅供参考。三组在同一次 CPU 烘焙中生成，无法从总时长拆出各组烘焙用时。

## 复现

使用原 BVH 实验的输入、参考图、独立 Mogwai 插件以及本地 Embree 3。若缺少实验插件，先按 [MASK_BVH.md](MASK_BVH.md) 构建。以下命令从仓库根目录在 VS 2022 x64 开发者 PowerShell 中执行。烘焙脚本会复核并复用已完成的结果。若需重新烘焙，应先将旧实验目录另行保存。

~~~powershell
$j = "scripts/moana_comparison/joint_visibility"
python -B LargeSceneVoxelization/scripts/projection_bvh.py build cypress original greasewood moana
python -B "$j/mask_render.py" --projection cypress original greasewood moana
python -B "$j/projection_stats.py"
& "$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe" -B -X utf8 "$j/projection_report.py"
$grids = Get-ChildItem -Path "captures/moana-mask-projection/*/variants/*/cluster.bin" -File
& .\build\moana-mask-bvh\mask_verify.exe $grids.FullName
~~~

在 captures/moana-mask-projection 下选择 original、moana、greasewood 或 cypress，再进入 variants 下表中指定的目录。Moana 加载 cluster-normal.json，两个小场景加载 cluster.bin。使用 Bitmask 并打开 Check Visibility。每份 .vmat 包含对应 .vbm 的指纹，需一起保留。实验使用独立宏 LSV_MASK_PROJECTION 和 LSV_MASK_BVH，未开启时沿用原有烘焙路径。
