# Falcor Shaderball 对照实验

使用 Falcor 的 Release Python 环境，从仓库根目录运行以下命令。

```powershell
./tools/.packman/cmake/bin/cmake.exe --build build/windows-vs2022 --config Release --target LatticeGPISPass
$bin = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$bin;$env:PATH"
$env:PYTHONPATH = "$bin/python"
python -B Scene/ShaderballGPIS/Bake.py
python -B Scene/ShaderballGPIS/Render.py --size 512 --spp 1024
```

两次渲染都读取 `build/GPIS-Talk/Shaderball-Falcor/Shaderball.gpis`。均值来自 Falcor 的 Knob 距离函数，采样为 609³ 个格点，间距为 0.005。振幅 σ = 0.08，相关长度 ℓ = 0.4。两条路径都使用 3σ 八叉树、相机种子 20261024、同一块白色地面和同一套色调映射。

开启 `shaderballReference` 后，两条路径均使用相同的绿色理想镜面、5 × 5 单面矩形光源和常量环境光。着色时继续追踪反射射线，命中矩形后读取辐亮度。此选项用于表格化 GPIS 的受控对照，会替代原有太阳光、场景环境和物体散射材质。关闭时沿用原有配置。

- `--mode macrofacet` 使用 `MacrofacetGPISPass`，每次散射后按无条件局部消光率重新采样自由程。默认使用 Delta Tracking，可指定 `--tracking integral`。
- `--mode lattice` 使用 `LatticeGPISPass` 的单层格点、三次核和反射起点条件，格距 Δ = 0.5ℓ = 0.2，核支撑半径为 3ℓ。

默认依次渲染两张图。每个采样检查点分别保存线性 RGB 数组、Filmic PNG 及参数记录。两种模式互为对照。比较亮度时读取线性数组，底座区域取原始 256 × 256 画幅的 [44, 213) × [164, 216)，按实际分辨率缩放。

## 上部环形凹槽

上述 512 × 512、1,024 spp 的渲染完成后，使用含 NumPy 和 SciPy 的 Python 环境运行 `python -B Scene/ShaderballGPIS/CompareGroove.py`，在同一输出目录生成 `512px-1024spp/groove.json`。

取均值模型中内球与切口球的交线，投影到画面。选取像素中心离投影线不超过 16 像素的区域，以投影椭圆中心为原点按画面方位等分为四段。相对变化为 Lattice 与 Macrofacet 的区域平均线性亮度之差除以 Macrofacet 的区域均值。另存 8、12、20 像素半宽的结果，并用两组互不重叠的 512 spp 检查变化方向。屏幕区域包含可能被遮挡的弧段，测得的差异不能视作相对独立真值的误差。
