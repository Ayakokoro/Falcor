# Arcade 上双指数拟合的方位误差

[交互图像和逐度曲线](../../../captures/arcade-joint/report/compare.html) · [逐图指标](../../../captures/arcade-joint/report/metrics.csv) · [方位扫描](../../../captures/arcade-joint/256/sweep/curves.csv)

## 结论与范围

Arcade 的固定相机和原项目方向光下，双指数与未压缩体素内 BVH 的主体亮度 MAE 在 256³ 和 512³ 档分别为 0.00003768、0.00003579。主体 44,677 和 177,891 个像素中，绝对亮度差超过 0.01 的各有 10 和 156 个。两档各有 87.97% 和 90.71% 的体素记录仅含单个裁剪面片，在排除源面片后内部可见性恒为 1。该比例是网格统计，不能直接当作画面覆盖率。

两项指数的系数都按法线组拟合，但在给定组内只使用观察方向和光照方向的点积。固定观察方向，绕它转动光源时，双指数对同一夹角的预测恒定。为检查方向性，另用相机中心方向和三组未参与拟合的光向做体素内 BVH 测试。光向由项目光源绕观察方向转动 0°、90°、180° 得到，均与观察方向成 22.43°。

初筛保留烘焙样本里出现过遮挡、观察投影权重的有效样本量至少 64、组权重至少 0.01、四个方向与法线余弦均不小于 0.2 的组。256³ 的 16,942 个入选组里有 284 组的条件可见性极差超过 0.5，512³ 的 46,666 个入选组里有 687 组。再限制组权重至少 0.25、最小余弦大于 0.3、平均可见投影权重大于 0.2，从 256³ 档按极差挑选前三组，各用独立的 4096 个面积分层样本进行 360 个方位复测。记录 33793 的组 1 在 0° 时可见性为 1，在 200° 时降到 0.03487，双指数在两个方位都预测 0.96622。复测特意选择了困难样本，不能据此推算整图误差。

## 测量方法

使用 Arcade.fbx、原项目相机、Lambert 直接光照及 1024 spp Mesh PT 存档。每档按相同 CPU 网格与材质重渲染关闭内部遮挡、原光栅 Bitmask、双指数和未压缩 BVH。跨体素阴影始终开启。体素内每组 128 个点、64 个方向和 4 组补角，计算投影加权联合可见性，拟合固定衰减率 4 和 64 的两个非负系数并量化为 UNORM8。未压缩对照使用实际方向光求交，观察方向在 64 个方向上插值联合投影量和可见投影量后相除，仍有采样与插值误差。

256 档旧覆盖文件失效，使用同机位白底 Mesh PT 恢复主体掩码，覆盖数与参考平均亮度对齐。512 档用原始覆盖文件。LDR-FLIP 用本地 flip.exe，ACES 0 EV、8 位 sRGB、67 PPD，先算全图再按选区取均值。报告同时列出双指数与未压缩对照的差异、各方法相对 Mesh PT 的误差。

## 复现

使用与 [迁移实验](TRANSFER.md) 相同的 VS 2022 x64 PowerShell、Embree 3、已生成的独立 transfer 插件、LUT 和参考图。在仓库根目录执行以下命令。已有 verified.json 的烘焙目录会被复用。

~~~powershell
$j = "scripts/moana_comparison/joint_visibility"
python -B LargeSceneVoxelization/scripts/arcade_joint.py build 256 512
python -B "$j/arcade_fit.py" 256 512
python -B "$j/arcade_render.py" 256 512
python -B LargeSceneVoxelization/scripts/arcade_sweep.py build
& "$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe" -B -X utf8 "$j/arcade_report.py" 256 512
~~~

实验保存在 captures/arcade-joint，原始采样与 GPU 联合可见性表是测试中间文件，双指数运行时只需每组两个字节的系数。未替换正式烘焙器或渲染插件。
