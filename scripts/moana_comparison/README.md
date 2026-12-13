# Moana 整岛相机对照

默认读入 E 盘岛屿场景的第 90 帧和 C 盘已烘焙的 20 份网格。输出在 `C:\Users\user\MoanaVoxelBakes\comparison\frame90-1024spp`。用浏览器打开 compare.html 拖动分界线，或直接查看 comparison.png。

## 在 Mogwai 中俯视整岛

在 16∶9 窗口通过 File → Load Script 打开同目录的 `open_aerial.py`。从空窗口启动时会加载整岛清单并按 1920 × 1080 渲染。在已经读入整岛的 Moana 或 SimplyRendering 渲染图中执行时，会沿用当前网格和渲染设置。如果只需给现有渲染图更换相机和环境光，可以通过 File → Load Scene 打开 `aerial.pyscene`。

在 Scene → Selected Camera 中切换机位。`Island aerial` 是默认的整岛斜俯视，`Island overhead` 接近垂直向下，`Coast aerial` 和 `Beach aerial` 分别对应海岸与沙滩。`Frame 90` 保留原始构图的水平视野，画面上下包含前述对比图裁去的部分。海面网格的外边界在高空可见。

## 在 Mogwai 中混合渲染海面

先编译 Release 版 `Voxelization` 插件并同步着色器。以下命令从 Falcor 根目录执行。第一行从现有体素清单生成独立入口，已有入口时可以跳过。

```powershell
python -B scripts\moana_comparison\prepare_hybrid.py
& .\build\windows-ninja-msvc\bin\Release\Mogwai.exe --script 'C:\Users\user\MoanaVoxelBakes\hybrid\open_hybrid.py'
```

也可以在新开的 Mogwai 中通过 File → Load Script 选择 `hybrid\open_hybrid.py`。请先关闭已加载整岛的其他窗口，避免显存同时驻留两份整岛数据。启动时脚本自动加载相机、环境贴图、体素和海面，无需再次点击 Read。默认以 1920 × 1080 显示 `Frame 90`，静止时最多累积 1024 spp。通过 Scene → Selected Camera 切换上面的五个机位。

- 使用手动载入时，通过 File → Load Scene 打开 `hybrid\aerial.pyscene`，在 RayMarchingPass 中打开 `hybrid\scene-hybrid.json` 并选择 Default。勾选 `Ocean mesh` 显示三角形海面，取消勾选可以直接查看水下体素。覆盖率、LOD 可视化和体素拾取只用于体素。
- 使用其他目录时，生成命令接受 `--root` 指定含有 `scene.json` 和 `camera` 的烘焙目录，`--ocean` 指定含有两份原始 PLY 的 `osOcean` 目录。脚本只写入烘焙目录下的 `hybrid` 子目录。清单包含绝对路径，移动资源后请重新生成。
- 混合清单移除 `osOcean.bin` 和对应实例，保留其余实例的变换。新增的 `ocean` 对象有 `directory` 和 `eta` 两个字段。加载器按 Moana 原始二进制 PLY 布局读取 `osOcean_geometry_00001.ply` 和 `osOcean_geometry_00002.ply`，使用场景世界坐标。原清单没有 `ocean` 字段，仍走纯体素路径。
- 海面使用硬件三角形求交，按距离与体素交点排序。按菲涅耳概率采样反射或折射，每条路径最多经过八次水体界面。体素的 `maxBounce` 独立计数，设为 0 时也能看到倒影和水下岩石。默认 `Ocean IOR` 为原始 PBRT 水材质的 1.1。水体不额外着色，俯视时能清楚看到海底。
- 默认的直接照明预览在最后一处体素表面使用直线阴影近似，未模拟折射焦散和水体体积散射。下面的 PBRT 对比使用原有漫反射实验设置，不适合作为混合版海面的物理参考。

## 1280 × 540 下接近每像素一个体素的俯视机位

运行上面的 `prepare_hybrid.py` 后，在新开的 Mogwai 窗口通过 File → Load Script 打开 `C:\Users\user\MoanaVoxelBakes\hybrid\open_wide.py`。脚本将帧缓冲、RayMarchingPass 和累积输出设为 1280 × 540，使用同一份混合清单。原来的 `open_hybrid.py` 仍以 1920 × 1080 打开第 90 帧。

在 Scene → Selected Camera 中选择以下机位。俯角从水平线向下计算。

| 机位 | 构图 | 焦距 | 画幅高度 |
|---|---|---:|---:|
| Ridge overhead 74 deg | 默认机位，重点看山脊、谷地和林地，画面下方裁去部分沙滩 | 1100 mm | 24 mm |
| Whole island 27 deg | 完整岛形，保留山顶和近岸轮廓 | 1200 mm | 24 mm |

两台相机都用长焦减小近远处的像素覆盖差异，对准主山 `isMountainB` 的最细网格，体素边长约 73.98 个世界单位。主光线的像素直径约为 `命中距离 × 画幅高度 / (焦距 × 输出高度)`。相机略低于一个像素覆盖一个体素的切换阈值，保留动态 LOD。其他子场景的体素尺寸不同，三角形海面没有体素尺寸。

需要复测时，在 Default 模式下设置 `g.get_pass("Ray").set_properties({"outputVoxelFootprint": True})`，标记并读取未经累积和色调映射的 `Ray.color`。R、G 分别是主光线像素直径除以最细体素边长和当前 LOD 体素边长，B 是从 1 开始的原型编号。A 为 1 表示首次命中体素，背景和三角形海面输出全零。统计基于覆盖率随机采样前的第一次求交，采用主光线锥的近似值，不包含斜面投影拉伸。完成后将 `outputVoxelFootprint` 设回 `False`。

## 1280 × 540 的 M1 海岸和森林机位

在新开的 Mogwai 窗口通过 File → Load Script 打开 `C:\Users\user\MoanaVoxelBakes\hybrid\open_forest.py`。已有旧版混合目录时，可运行 `python -B scripts\moana_comparison\prepare_hybrid.py` 更新脚本和相机，无需重新烘焙。

默认打开 `M1 - Forest coast 1 to 1`，沿用 M1 的 44° 俯角、朝向和目标点。相机沿视线后退，配合长焦减小林地近端与远端的像素覆盖差异。目标平面的取景宽度约为 11789 个世界单位，比原 M1 宽约 8%。通过 Scene → Selected Camera 可以切换到原始 66 mm 的 `M1 - Forest coast`。两个机位都保留森林与海岸全景。

新机位按 `isMountainA` 的最细体素边长约 9.22 个世界单位校准，目标是每个体素边长约占一个像素。动态 LOD 仍开启。读取上节诊断输出时，选取 A 为 1 的像素，对 G 通道取倒数得到当前 LOD 的每体素像素数。用 B 为 1 的像素单独统计当前清单的 `isMountainA`。部分树和地面属于更粗的 `isMountainB` 网格，同一机位下约占 8 像素。海面三角形不参与体素统计。

森林海岸预览使用 +2.75 EV，保留海滩高光和树冠阴影。要恢复 M1 试拍时的亮度，在 Preview 的 ToneMapper 中将曝光补偿改为 +1.5 EV。比较线性亮度时请使用未应用曝光补偿的 EXR。

### M1 远景与 PBRT 的同机位对照

打开 `C:\Users\user\MoanaVoxelBakes\comparison\M1-wide-1024spp\compare.html` 即可拖动分界线。点击区域按钮查看左侧细网格林区、中部粗网格林区、岸边和浅水区。百分比为选框内 Falcor 平均线性亮度除以 PBRT 平均线性亮度再减一。选择原始大小可按 1280 × 540 查看细节。静态上下对照保存在 `comparison.png`，未曝光的线性图保存在 `pbrt-reference.exr` 和 `voxel.exr`。

两边使用 2100 mm 的 M1 远景、24 mm 高的画幅、针孔镜头、1024 spp 和同一张 cloudy-sunset_4K。PBRT 的水平视场角约 1.552045°。展示图统一使用 +2.75 EV。两侧使用相同的陆地基色和曲线细分，但反射模型不同。PBRT 在三角网格上使用 Lambert 漫反射，Falcor 在 19 份体素网格上使用 Frostbite 漫反射和 GGX 镜面反射。亮度差同时受反射模型和体素化影响。

两侧的海面均使用原始 osOcean 网格和折射率 1.1。为匹配直接光预览，独立构建的 PBRT v4 CPU 程序最多允许八次水面反射或折射、一次漫反射，并对环境光阴影采用直线穿过水面的近似。此实验没有还原影片的 Ptex、位移和多次漫反射。

在当前工作站复用 `hybrid/results/forest/M1-wide` 中的 `coast.exr` 和 `metrics.json`，从 Falcor 根目录执行以下命令。几何通过 `pbrt-entries.txt` 注入，单独运行 `m1.pbrt` 只会看到环境光。第 90 帧的构建和结果保留在独立目录中。

```powershell
python -B scripts\moana_comparison\build_reference.py --coast
python -B scripts\moana_comparison\reference.py --coast --test
python -B scripts\moana_comparison\reference.py --coast
& 'C:\Users\user\miniconda3\envs\gaussian_splatting\python.exe' -B scripts\moana_comparison\compare.py --coast
```

`comparison.json` 的 `metrics` 对应全图及矩形选区。若有同一次 Falcor 输出的 `coast-diag.npy`，还会生成 `first-hit-id.png` 和 `first_hit.metrics`。这些分组使用 Falcor 单帧的第一次候选命中，包含向内收缩 2 像素后的统计。编号 0 合并海面和背景。分组反映对应屏幕位置，不能精确分离 1024 次采样中各物体的贡献。

## 第 90 帧比较条件

- 两侧读取 island.pbrt 中启用的 LookAt、FOV、screenwindow、光圈半径和对焦距离，输出 1920 × 804，每像素 1024 个样本。Falcor 在 1920 × 1080 内扩展垂直视野，再取第 138 到 941 行，不缩放。Falcor 每帧采样一次镜头圆盘并朝向焦点，近似 PBRT 的逐样本薄透镜。
- 两侧只使用 cloudy-sunset_4K 环境光的直接照明。PBRT 使用等面积环境贴图和 path 积分器，maxdepth 为 1。Falcor 使用对应的经纬度贴图和 RayMarchingPass，maxBounce 为 0。两张图都没有按亮度单独归一化。
- PBRT 参考图使用项目烘焙时的曲线细分、三角形、实例变换和常量漫反射材质。贴图回退、无位移和环境光设置与烘焙实验一致。原始影片的 Ptex、面光源及多次反弹不在本次对照中。
- 参考程序复用本机的 PBRT v4 相机、zsobol 采样器、三角形表面交互、材质、光源、积分器与胶片。为容纳整岛，在独立构建目录中接入 Embree 3 和烘焙器的 PBRT 读入函数。frame90.pbrt 只定义相机及照明，几何由 pbrt-entries.txt 指向的场景文件提供。应使用 reference.py 启动。
- 绝对误差在原始线性 RGB 下逐像素计算。明度采用 Rec.709 权重。区域坐标从左上角开始，右下角不含在内。展示图统一增加 1.5 EV 后截断到 0 到 1 并进行 sRGB 编码。difference.png 显示线性 RGB 绝对差放大 4 倍后的结果。

## 在当前工作站重现第 90 帧

从 Falcor 根目录执行。需要现有的 Mogwai、VoxelizationCore 和 PBRT v4 Release 构建、VS 2022、dyagn 的 Embree 3 及先前转换的 HDR 环境贴图。输入根目录可分别用 MOANA_GRIDS 和 MOANA_PBRT 修改。重新执行会更新同名对照文件。

```powershell
python -B scripts\moana_comparison\build_reference.py
python -B scripts\moana_comparison\reference.py --test
$script = (Resolve-Path scripts\moana_comparison\voxel.py).Path
$dst = 'C:\Users\user\MoanaVoxelBakes\comparison\frame90-1024spp'
New-Item -ItemType Directory -Path $dst -Force | Out-Null
& .\build\windows-ninja-msvc\bin\Release\Mogwai.exe --headless --script $script --logfile "$dst\falcor.log" *> "$dst\falcor-stdout.log"
python -B scripts\moana_comparison\reference.py
& 'C:\Users\user\miniconda3\envs\gaussian_splatting\python.exe' -B scripts\moana_comparison\compare.py
```
