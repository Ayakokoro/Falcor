# Moana 植被的 Bitmask 点数对照

[交互结果](../../../captures/moana-density/report/compare.html) · [面片数量分组](../../../captures/moana-density/diagnostics/density_stats.csv) · [渲染指标](../../../captures/moana-density/report/metrics.csv)

## 只切换最密集的体素

以体素内裁剪多边形数作为复杂度指标，10 万是本次诊断的分组边界。原六株与新六株分别有 287 和 226 个体素达到该边界，均为 8 个活跃法线组。固定其余体素为 32 点，M1 原光照、Lambert 直接光照、512 spp 相对既有 PBRT 图的主体 LDR-FLIP 如下。

| 体素内可见性 | 原六株 | 新六株 |
|---|---:|---:|
| 关闭 | 0.34619 | 0.31270 |
| 32 点 | 0.17435 | 0.12832 |
| 128 点 | 0.17272 | 0.14546 |
| 512 点 | 0.17250 | 0.14889 |

CSV 的 dense 行只改变上述体素，其余行切换所有体素。原六株和新六株分别使用 PBRT 黑地面图确定的 194、223 个像素。FLIP 使用 0 EV、ACES、8 位 sRGB 和 67 PPD，经本地 flip.exe 校验后对原生尺寸的浮点误差图取选区平均。画面对照只用第一批表面样本，包含方向插值、法线及材质聚合、跨体素阴影等因素。三档同时驻留实验插件，计时与内存占用不代表实际单档成本。

## 独立的体素内测量

每体素保留 8192 点的烘焙序列，按组拆分。各组采用 7 个互不重叠的 512 档样本区间，每档保留相同前缀，再从尾部留出独立的 4096 档参考。初始 32 点掩码与上次 BVH 面积实验逐位相同。所有活跃组均填满配额。比较 16 个存储方向中心的非同向前向组合，按组权重及观察和光照的正余弦加权。在两种参考都有观察样本的方向上评估，测试组无样本时按完全可见处理。

513 个密集体素对投影加权参考的条件可见性 MAE 从关闭时的 0.5753 降至 32 点的 0.4048、128 点的 0.1939、512 点的 0.0962。改用等权参考时四项分别为 0.5821、0.4069、0.1919、0.0921。32 点的有效观察样本平均 1.325 个，59.63% 的方向对权重对应至多一个样本。这个比例没有经过插值，不能直接视为画面中的像素占比。

## 复现

复用 [Moana 的 BVH 实验](MASK_BVH.md)、面积采样控制组和独立的 transfer 插件。在仓库根目录使用 VS 2022 x64 PowerShell 运行。已验证的烘焙会被复用。

~~~powershell
$j = "scripts/moana_comparison/joint_visibility"
python -B LargeSceneVoxelization/scripts/density_bvh.py build original moana
python -B "$j/density_stats.py" --self-test
python -B "$j/density_stats.py"
python -B "$j/density_render.py" --deploy original moana
python -B "$j/density_render.py" --dense-only original moana
& "$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe" -B -X utf8 "$j/density_report.py"
~~~
