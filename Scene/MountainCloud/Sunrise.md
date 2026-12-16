# 日出群山与云海

在 Mogwai 中打开 [RenderSunrise.py](RenderSunrise.py)，以 16∶9 查看完整构图。[Sunrise.pyscene](Sunrise.pyscene) 只提供相机，LatticeGPISPass 自行加载山体和云。Falcor 提示场景没有网格并创建占位网格属于预期行为。

静态视角可用 `--denoise guided --linear` 保存低采样滤波图和同一批路径的原始均值。详见 [GPIS 降噪与对照实验](../TungstenGPIS/README.md#静态视角降噪)。

## 准备资产

在仓库根目录执行。示例沿用已配置的 Windows Release 构建，生成山体需要 NumPy 和 SciPy。云资产来自 [Walt Disney Animation Studios](https://media.disneyanimation.com/uploads/production/data_set_asset/1/asset/Cloud_Readme.pdf)，下载和分发说明见[资产署名](SunriseCredits.md)。

```powershell
cmake --build build/windows-vs2022 --config Release --target CloudLayoutBake LatticeGPISPass Mogwai
python Scene/MountainCloud/GenerateSunriseTerrain.py
python Scene/MountainCloud/FetchDisneyCloud.py
build/windows-vs2022/bin/Release/CloudLayoutBake.exe build/sunrise/assets/wdas_cloud_quarter.vdb Scene/MountainCloud/SunriseClouds.json build/sunrise/SunriseClouds.vdb
```

山体生成器默认用固定种子生成 321×321 个地形采样点，将边缘和底面封闭，并输出 OBJ、MTL 和 1536² 的岩雪反照率纹理。`--nodes` 和 `--texture` 分别控制地形和纹理分辨率。

[云海布局](SunriseClouds.json) 用 21 个实例铺满山谷。修改布局后只需重新运行 CloudLayoutBake。

| 参数 | 含义 |
| --- | --- |
| `center`、`size` | 实例的世界空间中心和尺寸。原网格的活跃索引范围连同插值边界映射到这个尺寸。 |
| `yaw` | 绕 Y 轴的角度，正 90° 将局部 +X 转向世界 +Z。 |
| `strength` | 实例的密度乘数，重叠区域取最大值。 |
| `min`、`max`、`spacing` | 布局以 `min` 为原点，默认步长为 0.021，向上取整覆盖至 `max`。范围外的密度为零。 |
| `filterSigma` | 合成后沿三个轴做高斯预过滤的世界空间标准差，默认布局为 0.0315，相当于 1.5 个密度体素。设为 0 或省略可关闭。 |

工具对原始密度做三线性采样，输出单个 `density` 网格。预过滤可减轻云边的体素轮廓，也会平滑细节并改变局部透射率。此参数独立于渲染时的 GP 振幅和相关长度。

## 离线渲染和对照

使用能导入 Falcor 的 Python 环境。脚本在 D3D12 上无窗口运行，两次使用相同的相机、种子和色调映射。每帧每像素一个样本，先累积线性 RGB，再用 HejiHableAlu 输出 PNG。`--linear` 另存色调映射前的 RGB 数组。

```powershell
$bin = (Resolve-Path build/windows-vs2022/bin/Release).Path
$env:PATH = "$bin;$env:PATH"
$env:PYTHONPATH = "$bin/python;$env:PYTHONPATH"
python Scene/MountainCloud/RenderSunrise.py --width 1024 --height 576 --samples 1024 --linear
python Scene/MountainCloud/RenderSunrise.py --width 1024 --height 576 --samples 256 --extinction 0 --linear --output build/sunrise/terrain-only.png
```

两张图生成后，用浏览器打开 [SunriseCompare.html](SunriseCompare.html) 拖动比较。对照组关闭云的贡献，保留 VDB 范围以对齐采样网格。两组采样数不同，适合观察构图与遮挡。做定量比较时可统一样本数。快速预览可用 `--width 512 --height 288 --samples 32 --output build/sunrise/preview.png`。

如需比较预过滤前后，把布局复制一份并将 `filterSigma` 设为 0，用 CloudLayoutBake 输出到另一个 VDB。在第一条渲染命令末尾加上 `--cloud 新文件路径 --output build/sunrise/sunrise-unfiltered.png`。刷新对照页即可选择“对比密度预过滤”。

## 场与光照

- 山体的有符号距离和云的密度在同一组世界坐标上采样。云的目标消光由密度乘以 `--extinction` 得到，默认系数为 13。转换成 GP 均值后，与山体均值平滑合并，每个节点保存均值、振幅、相关长度及云材质权重。
- 默认 3 层 Clipmap，每层 129³ 个节点。用 `--resolution` 选择 9、17、33、65 或 129，用 `--levels` 控制层数。交互模式每帧为 CPU 采样分配 2 ms，离线模式在首帧完成所有层。山体和云的振幅与相关长度分别手动设为 (0.0025, 0.04) 和 (0.085, 0.052)。此场景没有对各层重新拟合核参数，也没有使用独立云 LOD 实验的透射率校正。
- 方向光的可见性由命中处出发的条件射线计算，山与云共用八叉树和一维三次求交器。三倍标准差的裁剪可能略去罕见交点。需要无裁剪参考时将 `fieldBandSigma` 设为 0。
- `sdfSunDirection` 指向太阳，`sdfSunIrradiance` 控制直射光，`sdfSunSkyScale` 控制天空补光。`sunriseSky` 默认关闭，这个预设将其打开，加入风格化天空、太阳圆盘和视距雾。地平线以上的细条纹来自背景着色器，山谷中的云海来自 VDB。云沿用 GPIS 漫反射散射近似。

## 路径追踪参考和随机相位

内置 `PathTracer` 能渲染三角形山体。这个版本没有在路径中采样 VDB 的非均匀体积散射。[山体对照脚本](RenderSunriseStockPT.py) 使用 VBufferRT、内置 PathTracer 和近似天空环境图，保留 OBJ 材质，不包含云、镜头雾或太阳圆盘。该图只用于检查相机、几何和光照。

完整场景的参考使用 `VolumeReferencePass` 插件中独立注册的 `SunrisePathTracer`。它沿 BVH 求实际三角形交点，在命中距离内用 delta tracking 采样原生 VDB 的自由程，使用各向同性相函数多次散射。太阳阴影同时测试网格遮挡并用 ratio tracking 估算云的透射率。地形使用三角面法线和漫反射反照率。该路径与 GPIS 共用相机抖动、原始贴图、日光、天空、视距雾和色调映射。两者从第 3 次散射后开始俄罗斯轮盘赌，均限制路径深度。两种方法的散射模型不同，参考图也有采样噪声。

在已准备好资产和 Falcor Python 环境的仓库根目录运行以下命令。

```powershell
cmake --build build/windows-vs2022 --config Release --target VolumeReferencePass LatticeGPISPass CloudLayoutBake PathTracer GBuffer
python Scene/MountainCloud/RenderSunriseStockPT.py
python Scene/MountainCloud/ValidateSunrisePhase.py --samples 1024
```

[验证脚本](ValidateSunrisePhase.py) 为默认预过滤和未预过滤的云各生成一组 512×288 的参考、固定相位和随机相位图。打开 `build/sunrise/phase/compare.html` 选择输入密度和测量区域。所有数据来自同一相机与种子。两个 GPIS 版本只改变一维格点相位。单独渲染时可分别给 `RenderSunrise.py` 添加 `--reference` 或 `--random-phase`。两者均不指定时保留原有固定格点。

在 Mogwai 中，空间 Clipmap 模式的 **Random lattice phase** 开关对应 `randomLatticePhase` 属性，默认关闭。开启后每段主射线、反弹和阴影射线各抽一个相位 ξ ∈ [0,1)，格点时间为 (i + ξ)Δ。沿同一段射线跨体素、八叉树和 LOD 均保留该相位。条件采样在物理起点 t = 0 计算，起点的格点坐标是 −ξ。相邻分段端点仍用场值和导数构建三次 Hermite 多项式。这个开关不移动三维 Clipmap。

`metrics.json` 使用色调映射前的线性 RGB。每组样本分成等长两半，分别计算 GPIS 与对应参考图的误差。两个半组的误差逐元素相乘后取平均得到 `cross_mse`，用于减轻有限采样方差对 MSE 的影响。`half_delta_rgb_mse` 报告每半组中随机相位减去固定相位的 MSE，负值代表误差降低。`column_step_error_rms` 在指定区域内先按列平均亮度，再比较相邻列差分与参考图的差距。它对竖纹敏感，也受云本身的亮度变化影响。

## 密度插值顺序与求交对照

准备好上述资产及 Python 环境后运行

```powershell
cmake --build build/windows-vs2022 --config Release --target CloudLayoutBake VolumeReferencePass LatticeGPISPass
python Scene/MountainCloud/ValidateSunriseOrder.py --samples 1024
```

[验证脚本](ValidateSunriseOrder.py) 在默认预过滤和未预过滤的两份 VDB 上分别运行下列实验。输出目录为 `build/sunrise/order`。打开 `compare.html` 可切换输入、放大云边，并在右下角切换 D 与 E。若已经有所有 PNG、线性数组与日志，可在第二条命令后加 `--report-only` 重新生成页面和 `metrics.json`。

| 组别 | 单图渲染参数 | 采样与求交 |
| --- | --- | --- |
| A | `--reference` | SunrisePathTracer 直接三线性采样对应 VDB。 |
| B | `--coarse-pt` | 同一 PT 在自由程和阴影估计中改用三层 Clipmap 的三线性密度。 |
| C | `--band 0` | 每个节点先将密度与山体距离转换为 GPIS 均值、振幅、相关长度和材质权重，沿射线插值这些参数。 |
| D | `--density-first --band 0` | 先插值密度和山体距离，再做非线性转换、真空过渡与山云混合，按链式法则求梯度。 |
| E | `--density-first --refine-roots --band 0` | 在 D 的三次多项式给出候选根后，复用同一条射线的格点样本检查实际场值。 |

B 至 E 使用一致的节点位置、三层 129³ 布局和层间过渡。C 至 E 固定一维格点相位，关闭八叉树的带宽跳过。A 与 B 比较的是密度网格的改变。C 与 D 比较的是整套非线性转换的次序，包括山云混合。B 与 GPIS 还存在散射模型及山体几何表示的差异，不能用两者的图像误差单独衡量插值质量。

实验选项 `densityFirst` 和 `refineDensityRoots` 默认关闭，适用于空间 Clipmap。开启前者时，节点存储山体距离与原始密度，原有的参数范围不再适合做八叉树带宽判断，因此自动禁用该跳过。检查体素时临时切回原有参数网格。在 E 中，若候选根处的场值绝对值大于 max(0.02σ, 10⁻⁵)，且子段仍宽于格点间距的 1/256，缩短当前区间重新求交。每一段仍使用三次 Hermite 多项式。此检查只复核已有候选，无法保证找回漏掉的根。

每个输入的前景云海测量区域为 [135,382) × [190,268)，竖纹区域为 [208,258) × [200,236)，坐标从左上角开始。除线性 RGB 误差和相邻列亮度差外，`highpass_rmse` 比较两张图分别减去 9×9 局部平均亮度后的结果，只统计窗口完整的像素。该指标会同时响应真实轮廓、块状伪影与采样噪声。各项 `cross_mse` 保留两半样本误差乘积的符号。

## 纯云透射率和首碰距离

在相同的 Falcor Python 环境中运行 [首碰验证脚本](ValidateSunriseTransmission.py)。第二条命令使用上一个实验生成的未预过滤 VDB。

```powershell
python Scene/MountainCloud/ValidateSunriseTransmission.py --samples 1024
python Scene/MountainCloud/ValidateSunriseTransmission.py --samples 1024 --cloud build/sunrise/order/raw.vdb
```

打开 `build/sunrise/transmission/compare.html` 和 `raw-compare.html`。B 用 delta tracking，C 至 E 用一维 GPIS。所有模式保留山体包围盒以对齐 Clipmap，去掉山的遮挡及山云混合，关闭着色。纯云的真空背景为 32σ。相机射线未命中的比例是整条射线的透射率。首碰距离仅对命中的射线求平均。

透射率对照先用 B 的前半样本选出透射率在 5% 到 95% 之间的像素，再用各组的后半样本比较。`metrics.json` 的 `partial` 同时记录交换两半的结果。另在竖纹区域测量首碰深度误差。E 采用相关长度 0.052 和一维格距 0.020，`fine` 只把格距改成 0.010，`short` 在相同细格距下把相关长度改为 0.026，并按相同的目标消光重新转换均值。调整格距也会改变有限格点近似的核，不能将它的影响全部归于三次求交。

## 纯云的 Lattice 格距实验

[BenchmarkCloudSpacing.py](BenchmarkCloudSpacing.py) 固定 Sunrise 机位、预过滤云海、三层 129³ 节点 Clipmap、±3σ 符号树和 6σ 自适应跳跃，关闭山体贡献。使用预先解码的 GP 参数、固定相位、Renewal+ 和 3ℓ 核支撑。每组内只改变一维格距。即使单独渲染云，统一着色器仍按两种相关长度的最小值计算间距。定义实际比值 $q=\Delta/\ell_{\rm cloud}$，应将 `latticeSpacingInEll` 设为 $q\ell_{\rm cloud}/\min(0.04,\ell_{\rm cloud})$。在这里，$q=0.75$ 对应默认云的 0.975 和短相关长度云的 0.75。

在 Release Python 环境下从仓库根目录依次运行。第二次质量测试与测速使用相同分辨率。

```powershell
foreach ($ell in @("0.0065", "0.052")) {
    python -B Scene/MountainCloud/BenchmarkCloudSpacing.py timing --ell $ell
    python -B Scene/MountainCloud/BenchmarkCloudSpacing.py quality --ell $ell
    python -B Scene/MountainCloud/BenchmarkCloudSpacing.py quality --ell $ell --width 512 --samples 96 --lit-samples 48 --output build/sunrise/spacing/large
}
python -B Scene/MountainCloud/AnalyzeSunriseSpacing.py
python -B Scene/MountainCloud/AnalyzeSunriseSpacing.py --folder build/sunrise/spacing/large --timings build/sunrise/spacing
```

结果位于 `build/sunrise/spacing` 和其 `large` 子目录中的 `metrics.csv`、`metrics.json`。每组以 $q=0.25$ 为数值参考，以原配置 `latticeSpacingInEll=0.5` 为测速基线。首碰法线和距离、完整光照分别计时。遍历统计和读回在计时之外运行。

每组先用独立的 64 帧选择至少一次命中的云区，再对先导命中率在 5% 至 95% 的半透明像素单独统计。`T_pp` 和 `partial_pp` 为两种区域的透射率差，单位为百分点。`cdfMax_pp` 是在先导命中距离的九个十分位点上，首碰累计概率与参考的最大绝对差，未命中算作无限远。`Y_pct` 是云区平均线性亮度的相对变化。置信区间由逐帧配对差估计，跨格距的同种子样本不对应同一个空间实现。区块均方误差扣除了抽样方差，负估计值表示在这批样本中尚未分辨出偏差。
