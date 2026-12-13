# Moana 整岛相机对照

默认读入 E 盘岛屿场景的第 90 帧和 C 盘已烘焙的 20 份网格。输出在 `C:\Users\user\MoanaVoxelBakes\comparison\frame90-1024spp`。用浏览器打开 compare.html 拖动分界线，或直接查看 comparison.png。

## 在 Mogwai 中俯视整岛

在 16∶9 窗口通过 File → Load Script 打开同目录的 `open_aerial.py`。从空窗口启动时会加载整岛清单并按 1920 × 1080 渲染。在已经读入整岛的 Moana 或 SimplyRendering 渲染图中执行时，会沿用当前网格和渲染设置。如果只需给现有渲染图更换相机和环境光，可以通过 File → Load Scene 打开 `aerial.pyscene`。

在 Scene → Selected Camera 中切换机位。`Island aerial` 是默认的整岛斜俯视，`Island overhead` 接近垂直向下，`Coast aerial` 和 `Beach aerial` 分别对应海岸与沙滩。`Frame 90` 保留原始构图的水平视野，画面上下包含前述对比图裁去的部分。海面网格的外边界在高空可见。

## 比较条件

- 两侧读取 island.pbrt 中启用的 LookAt、FOV、screenwindow、光圈半径和对焦距离，输出 1920 × 804，每像素 1024 个样本。Falcor 在 1920 × 1080 内扩展垂直视野，再取第 138 到 941 行，不缩放。Falcor 每帧采样一次镜头圆盘并朝向焦点，近似 PBRT 的逐样本薄透镜。
- 两侧只使用 cloudy-sunset_4K 环境光的直接照明。PBRT 使用等面积环境贴图和 path 积分器，maxdepth 为 1。Falcor 使用对应的经纬度贴图和 RayMarchingPass，maxBounce 为 0。两张图都没有按亮度单独归一化。
- PBRT 参考图使用项目烘焙时的曲线细分、三角形、实例变换和常量漫反射材质。贴图回退、无位移和环境光设置与烘焙实验一致。原始影片的 Ptex、面光源及多次反弹不在本次对照中。
- 参考程序复用本机的 PBRT v4 相机、zsobol 采样器、三角形表面交互、材质、光源、积分器与胶片。为容纳整岛，在独立构建目录中接入 Embree 3 和烘焙器的 PBRT 读入函数。frame90.pbrt 只定义相机及照明，几何由 pbrt-entries.txt 指向的场景文件提供。应使用 reference.py 启动。
- 绝对误差在原始线性 RGB 下逐像素计算。明度采用 Rec.709 权重。区域坐标从左上角开始，右下角不含在内。展示图统一增加 1.5 EV 后截断到 0 到 1 并进行 sRGB 编码。difference.png 显示线性 RGB 绝对差放大 4 倍后的结果。

## 在当前工作站重现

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
