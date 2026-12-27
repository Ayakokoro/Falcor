# Falcor 的 ReCache GPIS

这是按 [Aguerre, ReCache-GPIS 第 3 节](https://arxiv.org/pdf/2612.25430#page=3) 实现的独立 D3D12 渲染通道。它和原有 Lattice、Macrofacet 共用插件与标量 `.gpis` 资产。该版本论文第 8 页说明审稿期间尚未发布配套仓库。本项目使用 Falcor 的光照代码与本地 Tungsten 场景，无法逐位复现论文的 CUDA 输出。

## 运行

在 Falcor 根目录使用 Release 构建。已有 Dragon、Statue 资产可以直接复用。首次导入云时需要相邻仓库的 `bounded-gpis/data/example-scenes/gpis-cloud`，也可以给导入器指定 `--source`。生成的云均值、参数网格、相机和环境图位于 `build/ReCacheCloud`。

```powershell
./tools/.packman/cmake/bin/cmake.exe --build build/windows-vs2022 --config Release --target LatticeGPISPass
$release = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$release;$env:PATH"
$env:PYTHONPATH = "$release/python"
python -B Scene/ReCacheCloud/Import.py
python -B Scene/DragonGPIS/RenderReCache.py --width 1024 --samples 256
python -B Scene/ReCacheCloud/RenderReCache.py --width 1024 --samples 256
python -B Scene/Statue/RenderGPIS.py --renderer recache --width 1024 --samples 256
```

两个 `RenderReCache.py` 也可以直接在 Mogwai 中打开。原有四个 Tungsten 场景继续默认使用 Lattice。可以在启动 Mogwai 前设置 `$env:FALCOR_GPIS_RENDERER = "recache"`，然后打开原来的 `RenderGPIS.py`。

| 选项 | 含义 |
|---|---|
| `--kappa 2` | 每个相关长度的目标体素数。缓存密度影响插值偏差和性能。CoffeeMug 入口默认 1 以控制显存。 |
| `--octree-sigma 3` | 复用场景入口的参数名，设置静态稀疏块半带宽。此处使用两级网格。 |
| `--max-scatters 2` | 最多两次散射，包含地面，最后仍追踪逃逸射线。 |
| `--tile-bound` | 按论文使用每块均值梯度上界。默认使用更局部的每体素上界。 |
| `--freeze-realization` | 固定一个三维随机场，继续采样路径。仅适合检查单次几何。 |
| `--directional` | Dragon 改用项目原有 GGX 和方向光，默认是铜色理想反射和方形面光源。 |
| `--cosine-env` | Cloud 的环境光采样对照。默认使用 Falcor 的等面积亮度层级做重要性采样。 |
| `--primary` | 只显示首碰反照率和覆盖率。 |

## 可复现实验

```powershell
python -B Scene/TungstenGPIS/ValidateReCacheCorners.py
$options = @("--warmup","16","--frames","48","--spp","128","--reference","--compare-bounds","--check-spp","6","--png","--out","build/ReCache/final")
python -B Scene/TungstenGPIS/ValidateReCache.py DragonGPIS --dragon-quad @options
python -B Scene/TungstenGPIS/ValidateReCache.py ReCacheCloud @options
python -B Scene/TungstenGPIS/ValidateReCache.py Statue @options
python -B Scene/TungstenGPIS/ValidateReCache.py DragonGPIS @options
```

在 RTX 4060 Laptop、D3D12、1024×512、2 次散射、κ = 2、3σ 下测试。时间为预热 16 帧后 48 帧的 GPU 中位数，单位为 ms/spp。每帧生成一个新随机场。完整时间含角点、标记和追踪，不含一次性上传、布局、编译、显示与读回。各列分别取中位数。128 spp 预览在计时后另行累积。

| 场景 | 生成角点 | 标记 | 追踪 | 完整 | 块级上界完整 | 关闭动态裁剪完整 | [论文表 3](https://arxiv.org/pdf/2612.25430#page=6) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dragon 面光源 | 1.17 | 0.018 | 4.24 | 5.44 | 7.09 | 31.51 | 6.2 |
| Cloud | 1.24 | 0.016 | 2.12 | 3.38 | 3.14 | 5.47 | 3.9 |
| Statue | 1.55 | 0.032 | 4.67 | 6.25 | 6.16 | 15.13 | 8.6 |
| Dragon 方向光 | 1.18 | 0.018 | 4.80 | 6.02 | 7.77 | 27.49 | — |

论文用 RTX 4080 SUPER 和 CUDA。Dragon 使用现有 Falcor 场的包围盒、平面地面、Schlick 铜色反射与向下的单位方形光源。Statue 延续项目中用方向光加环境贴图近似室内灯光的方案。云使用 Chen 场景 `cloud2.vdb` 重采样到 501×301×301，反照率 0.7，原 JSON 指定的 HDR 不在目录，使用同名 4K EXR。光照、场导出和硬件均有差异，表中数字只能比较量级。

Cloud 默认按环境亮度采样，其他场景默认按余弦半球采样，两者均与 BSDF 采样做幂启发式 MIS。两组 2048 spp 云图中，以线性亮度超过 3×3 邻域中值 1.0 为亮点判据，排除一圈边界，余弦半球采样有 1413 个亮点，环境重要性采样为 0 个。全图平均亮度分别为 0.63266 和 0.63112。未裁剪 HDR 值或使用降噪。

## 实现与误差

- [静态布局](../../Source/RenderPasses/LatticeGPIS/ReCacheLayout.cpp) 读取一或两个物体的三线性均值、标准差及相关长度场。在 3σ 带上加入均值梯度余量，计算分块索引与每体素的保守均值范围。每块边长初值为全局最短相关长度的 16/κ 倍，块内每轴分辨率为 ceil(Tκ/ℓmin)，限制在 1 到 16。地址表上限为 400 万项。当前缓存池总量保护为 4 GiB，另需预留场纹理和临时空间。
- [角点计算](../../Source/RenderPasses/LatticeGPIS/ReCacheCorners.cs.slang) 按样本与物体生成独立种子。沿用 Chen 的二倍尺度混合与每格 10 个脉冲，按本地相关长度设置截断半径 3ℓ/√2，梯度和值共用权重。每 256 个线程通过共享内存复用脉冲。每个角点存一个 float4，包含噪声和三维梯度。
- [标记](../../Source/RenderPasses/LatticeGPIS/ReCacheFlags.cs.slang) 将角点噪声极值与均值范围相加，只保留可能包含零的体素和块。[追踪](../../Source/RenderPasses/LatticeGPIS/ReCacheTrace.cs.slang) 对所有射线执行两级 DDA，在候选段内按 max(|F|/L,hμ) 步进，寻找正到负的穿越。每轮并行评估两层二分的三个位置，四轮实现八次二分。法线使用均值中心差分和插值噪声梯度。
- 逐体素上界使用局部均值边差估计，两个原始 FP16 均值极值和一个 FP32 上界合计 8 字节。它保留同一个缓存场。最小步长和有限细分仍可能改变首碰。在各 3,145,728 条主射线中，两种上界的命中状态分别有 Dragon 54、Cloud 66、Statue 55 条不同，共同命中距离的平均绝对差分别为 2.74e-6、2.26e-5、6.24e-6 世界单位。
- `--reference` 关闭本次随机场的块和体素标记，保留同一静态窄带和求交器。以上四组各 6 帧原始 RGBA 均逐位一致。该对照检查动态裁剪，无法度量静态截断、跨分辨率块边界插值差异或最小步长造成的误差。独立种子回放和冻结对照也会自动执行。
- 合成角点测试在两块等分辨率网格上检查共享面，并在 8 个位置与双精度直接求和比较。9826 个角点均为有限值，最大共享面差异 1.04e-7，最大 CPU/GPU 差异 7.72e-7。
