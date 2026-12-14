# 方向光下的体素内可见性对照

本实验沿用 `captures/Falcor-directional-diffuse` 的 21 组相机、光源与 1024 spp 纯漫反射 Mesh PT 参考。Greasewood、Japanese Cypress 和 RainbowCoralReef 分别测试 64³ 与 256³ 的单层网格，Arcade 测试 256³、512³ 的直接光照，并在 512³ 上测试三次反弹。输出图像的边长与该档网格一致。

## 复现

在仓库根目录运行。外部 Python 需要 NumPy、Pillow、OpenEXR。Mogwai 使用的 NumPy 路径见 `capture.py`。需要先编译支持模式 3 的 Voxelization 插件与 LargeSceneVoxelization，并保留原始场景和对照数据。珊瑚使用对照实验生成的 `build/reef-di-gi/assets/RainbowCoralReef.glb`。

```powershell
python scripts/projected_area_visibility/study.py bake
python scripts/projected_area_visibility/study.py prepare build/voxel-area-comparison/plugin/Voxelization.dll
python scripts/projected_area_visibility/study.py render
python scripts/projected_area_visibility/report.py
```

烘焙启用 `--projected-area-visibility` 和默认掩码，使用 CPU 裁剪与 Slang 投影。总投影表由 CPU 对同一批裁剪面片计算。网格保存在 `resource/comparison_bakes/ProjectedAreaVisibility`。每张网格的 `bake.json` 记录输入、参数、校验值及本轮同时生成两种可见性数据的总时间。时间包含加载和写盘，不能据此推算单独计算面积比的开销。

`prepare` 将渲染环境复制到 `build/voxel-area-comparison/runtime`，仅在副本中去掉 GGX。每个渲染图同时执行三条体素管线，全部使用同一份网格和相同帧区间。只切换 `internalVisibilityMode`，1 为掩码，2 为关闭，3 为投影面积比。每组单独预热，直接光照与间接反弹共用相同的可见性公式。

结果位于 `captures/Falcor-area-visibility/index.html`。每组的 `ref.exr` 为存档参考，`off.exr`、`mask.exr`、`ratio.exr` 为新渲染的线性 RGB。主指标为全图相对参考的线性 RGB RMSE。亮度偏差按全图平均线性 Y 的比值计算。正负百分比只针对同一行比较。固定 0 EV 的 PNG 采用 ACES 拟合曲线与 sRGB，+2 和 +4 EV 仅供查看暗部。
