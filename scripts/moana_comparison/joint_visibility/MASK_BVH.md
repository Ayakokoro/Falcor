# 在 68 字节内用 BVH 生成 Bitmask

[查看交互对照](../../../captures/moana-mask-bvh/report/compare.html) · [逐图指标](../../../captures/moana-mask-bvh/report/metrics.csv) · [逐位变化](../../../captures/moana-mask-bvh/diagnostics/flips.csv) · [球面采样统计](../../../captures/moana-mask-bvh/diagnostics/stats.csv)

## 试验设计

每个有材质记录的体素固定 4 × 4 个球面方向，合计 32 个表面样本槽位。每方向存一个 uint32，另有一个 uint32 存法线组及有效性。VBM1 文件共 48 + 68N 字节，N 为载荷数。法线组均分槽位。若某组无法在有限尝试内采满，则清空该组的有效位，延续原流程。原有插值、可见性查询、回退、Lambert 着色、跨体素阴影和 Coverage 没有修改。

- mask 为原 CPU 光栅算法。用每方向 64 × 64 深度图判断候选面片与点可见性。
- paired 直接复用上一项的已接受点、源面片、样本位、方向和有效组。对每个点通过体素内 Embree BVH 重算 16 位方向签名。即便重算后完全不可见，也保留该点的身份。这个对照能隔离遮挡判断的影响。
- bvh 同时改变采点。使用所属法线组的全部裁剪面片，按面积采样。至少一个组前向的方向可见才接受，保留原来的组预算和重试上限。
- off 关闭体素内部遮挡。报告的双指数为上次存下的浮点结果，用本次显示流程重新评估，单列作参考。

BVH 中只有当前体素裁剪后的面片，沿每个方向发射射线，在相交过滤器中排除发射点所在的原多边形。栅格法的深度容差为 1e−5，BVH 起始距离为 1e−7，单位为体素边长。两项容差的差别也会影响相距很近的面片。额外 BVH 仅用于 CPU 烘焙。运行时实验插件在每组热身前替换同一个 68N 字节缓冲中的内容，不查询三角形 BVH。

## 选择场景

每组可直接使用 captures/moana-mask-bvh 下的场景目录，再进入 variants/mask、variants/paired 或 variants/bvh。每个目录有独立的几何、材质和掩码，已通过原生产读取器校验。请保留对应的 cluster.bin.vmat 与 cluster.bin.vbm，材质文件头校验掩码指纹。

| 目录 | 读入文件 | 记录数 | 整个 .vbm 大小 |
|---|---|---:|---:|
| greasewood | cluster.bin | 22,745 | 1,546,708 B |
| cypress | cluster.bin | 3,486 | 237,096 B |
| original | cluster-normal.json | 1,173 | 79,812 B |
| moana | cluster-normal.json 或 cluster-black.json | 1,124 | 76,480 B |

渲染时选择 Internal visibility 里的 Bitmask 并启用 Check Visibility。两个小场景沿用 64³ 档、1024 spp 的三角形 Mesh PT 参考。原六株和新六株采用 M1 相机、原场景或对照照明及 512 spp PBRT 参考。详见 [原六株](README.md) 及 [其他场景](TRANSFER.md)。原六株本次使用与其他场景一致的 ACES 0 EV 和 67 PPD LDR-FLIP，先前直接裁切到 0–1 的 FLIP 分数不能和本次直接比较。

## 复现

以本机已生成的前两次实验输入和 VS 2022 x64 开发者 PowerShell 为基础，从仓库根目录执行。脚本使用本地 Embree 3 和已有的 Windows Ninja Release。独立宏 LSV_MASK_BVH 只为本次实验版本打开。脚本按场景复用已完成且可验证的烘焙。若更改采点实现，先另外保留旧结果，并给新实验使用独立输出目录。

~~~powershell
$j = "scripts/moana_comparison/joint_visibility"
$analysisPython = "$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe"
python -B LargeSceneVoxelization/scripts/mask_bvh.py build cypress greasewood moana original
python -B "$j/mask_build.py"
python -B "$j/mask_render.py" cypress greasewood moana original
python -B "$j/mask_stats.py"
& $analysisPython -B -X utf8 "$j/mask_report.py"
cl.exe /nologo /std:c++20 /EHsc /O2 /Fobuild\moana-mask-bvh\mask_verify.obj /Febuild\moana-mask-bvh\mask_verify.exe scripts\moana_comparison\joint_visibility\mask_verify.cpp
$paths = Get-ChildItem -Path "captures/moana-mask-bvh/*/variants/*/cluster.bin" -File
& .\build\moana-mask-bvh\mask_verify.exe $paths.FullName
~~~

四组场景共 12 个参考视图和 48 张当次 Falcor 结果。单次烘焙同时生成三种掩码，因此墙钟时间包含三种方法的共同成本。渲染计时是一次预热后采集，包含帧循环和回读。此次验证不测量单独启用 BVH 的额外烘焙开销。
