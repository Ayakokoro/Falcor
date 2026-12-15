# WeatheredStatue

这组实验把材质固定在整座雕像上，比较几何降采样对轮廓、衣纹、暗部与高光的影响。原纹理另有独立场景。现有的 `Scene/Statue` 是 Tungsten 的场景，两个目录可以并存。

## 在 Falcor 中查看

在 Mogwai 中选择 PathTracer，打开下表的任一场景。实验使用方形画幅，颜色为线性 RGB，三个通道取相同的值。

| 场景 | 反射模型 | 基色 | 粗糙度 | 金属度 |
| --- | --- | --- | --- | --- |
| [Lambert.pyscene](Lambert.pyscene) | PBRTDiffuseMaterial | 0.4 | — | — |
| [Glossy.pyscene](Glossy.pyscene) | StandardMaterial | 0.4 | 0.30 | 0 |
| [Metal.pyscene](Metal.pyscene) | StandardMaterial | 0.7 | 0.20 | 1 |

三组共用 `StatueClosed.obj`、平滑网格法线、方向光和 `../Statue/studio_small_08_4k.hdr`，没有颜色或法线贴图。可先看 Glossy 的全景，再看 Metal 特写里的衣褶和面部高光。

烘焙完成后可在 Mogwai 加载 [RenderGPIS.py](RenderGPIS.py)。默认用 256³ 细场投影到 128³ 的 Lattice，材质为 Glossy。以下命令在 Mogwai 控制台中切换方法、材质、粗网格和机位。

```python
statue("mean",    "Glossy", 64, "full")
statue("macro",   "Glossy", 64, "full")
statue("lattice", "Glossy", 64, "full")
statue("lattice", "Metal", 128, "close")
```

脚本从网格场景读取相机和环境图，GPIS 射线仅查询烘焙场。Mogwai 预览使用项目的 Filmic 色调映射，定量比较请打开下方实验报告。

## 复现实验

在仓库根目录执行。需要配置好的 Windows Release 构建、可用的 D3D12 设备、Falcor Python 模块以及 NumPy 和 SciPy。

```powershell
cmake --build build/windows-vs2022 --config Release --target MeshSDFBake LatticeGPISPass
python -B Scene/WeatheredStatue/Experiment.py
```

默认对 256³ 细 SDF 分别投影到 128³、64³ 和 32³。每个视角输出 256 × 256、1024 spp 的线性 HDR 平均，无降噪。两种机位各渲染三组材质，每组一张网格参考和九张粗场结果，共 60 张。主入口接受以下参数。

- `--stage bake` 仅生成 `build/WeatheredStatue/fields/statue-N-K.vdb`。当网格或烘焙程序更新时自动重建。使用 `--force-bake` 强制重建。
- `--stage reference` 运行网格 PT，`--stage render` 运行三种粗场方法，`--stage report` 从已保存的图像生成报告。
- `--fine 256 --grid 128 64 32` 中的数字是每轴采样节点数。可以独立指定图像宽度 `--size` 和每像素采样数 `--samples`。不同实验建议分别指定 `--out`。
- `--material Lambert Glossy Metal` 和 `--view full close` 均可选子集。

快速检查可以只跑一个机位、一档网格。

```powershell
python -B Scene/WeatheredStatue/Experiment.py --grid 64 --material Glossy --view full --samples 64 --out build/WeatheredStatue/quick
```

默认结果在 [high/report.html](../../build/WeatheredStatue/high/report.html)，支持切换视角与网格、同步放大、显示四倍绝对误差和亮区重叠。每组的 `.npy` 保留线性 RGB，`pt-mask.npy` 为参考覆盖率。另有每个机位和分辨率的 PNG 对照图、`metrics.csv` 和 `metrics.json`。

## 1024 spp 实测

[64³ 全景](../../build/WeatheredStatue/high/full-64.png)中，相对于网格 PT 的前景 RGB 平均绝对误差如下。按 PT 前景覆盖率加权，三通道在相同的 Reinhard 与 sRGB 显示变换后比较，越小越好。

| 固定材质 | Mean Only | Macrofacet | Lattice | Lattice 相对 Mean Only 的误差变化 |
| --- | ---: | ---: | ---: | ---: |
| 漫反射 | 0.03674 | 0.02827 | 0.02794 | −24.0% |
| 光泽石材 | 0.04294 | 0.03397 | 0.03360 | −21.7% |
| 灰色金属 | 0.12042 | 0.12383 | 0.12353 | +2.6% |

64³ 的纯均值场丢失了部分底座薄边。另取全景上方 140 行排除底座，光泽石材从 0.0325 降至 0.0297。[同档特写](../../build/WeatheredStatue/high/close-64.png)的光泽石材误差降低 8.5%。金属特写在 PT 亮度最高的 5% 区域里，误差从 0.3410 降至 0.2045，但整体前景误差上升 8.7%，平均前景亮度比 PT 高约 13%。

128³ 的全景中，三种材质的 Lattice 与纯均值场前景误差相差均不到 0.0003。全部 18 组里，Lattice 和 Macrofacet 的前景 MAE 差值均低于 0.0004。这个场景展示了粗场过滤和固定材质的关系，单次采样序列下的微小差距不足以证明两种统计方法有稳定的优劣。

## 控制变量

- **网格 PT** 使用 1,107,848 个三角形和顶点平滑法线。先在四周各保留一个像素的边界，从 GBuffer 世界位置恢复子像素抖动，再按可分离帐篷滤波核重建辐亮度和前景覆盖率。GPIS 两个 pass 直接按同一帐篷分布采样。
- **Mean Only** 对最小二乘投影得到的三线性均值场求零点。
- **Macrofacet** 从粗场的局部统计量计算消光并采样可见法线，活跃体素内沿射线取 16 步积分。
- **Lattice** 复用相同的粗场均值、振幅和标量相关长度，沿射线使用 Δ = 0.5 ℓmin 的一维格点和三次多项式求首次穿越。几何核支撑半径为 3 ℓ。细场先验振幅为零。
- **材质** 跨层固定粗糙度，不叠加纹理噪声。VDB 使用白色占位材质以启用现有材质路径。实际着色时用 `sdfFixedAlbedo` 覆盖颜色。GGX 模式使用相同的固定粗糙度和金属度，开启 `sdfFrostbiteDiffuse` 对齐 Falcor 的漫射项。旧场景默认关闭这两个覆盖选项。

本实验选择两个渲染器都支持的标量相关长度场，未使用各向异性梯度矩拟合。固定材质可观察几何过滤对不同 BSDF 的影响。验证几何与材质的联合拟合还需要带空间变化的材质和相应消融。

## 资产与署名

[Statue](https://www.artec3d.com/3d-models/statue) 由 Artec Group inc. 提供，压缩包内附 [CC BY 3.0 授权文件](license.txt)。工作副本在原坐标 x = 1748 处修剪并封闭底座，将原 −X 转到 +Y，等比缩放至高度 2。底部新封面沿用边缘的固定 UV。场景用的摄影棚环境图复用项目中 [Studio Small 08](https://polyhaven.com/a/studio_small_08) 的 4K 文件。

[Statue.pyscene](Statue.pyscene) 保留扫描颜色、原预览镜头和白色环境，未计入三组实验。16K 原图约 202 MB，仅保留在本地。新工作区可用以下命令从 Artec 的原始 ZIP 恢复并校验，或显式允许下载。三组实验无需该贴图。

```powershell
python -B Scene/WeatheredStatue/RestoreTexture.py --zip path/to/statue.zip
python -B Scene/WeatheredStatue/RestoreTexture.py --download
```
