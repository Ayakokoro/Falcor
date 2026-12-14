# 双向可见性采样对照

## 固定表面样本数，增加掩码方向

以下命令复用下方表面采样实验的 Mesh PT 和 4×4、128 样本结果。方向实验中每个体素使用 32 个表面样本，投影面积查找表、逐方向深度图的空间分辨率、材质和光照均保持不变。

```powershell
python scripts/mask_sampling/experiment.py build 4x4 8x8 8x8-paired
foreach ($key in "4x4","8x8") { python scripts/mask_sampling/build_plugin.py $key }
python scripts/mask_sampling/experiment.py bake 4x4 8x8 8x8-paired
python scripts/mask_sampling/render.py 4x4 8x8 8x8-paired
python scripts/mask_sampling/directions.py
```

- `LSV_MASK_RESOLUTION` 设定八面体方向贴图边长 R。每条掩码记录占 R²N/8 + 4 字节，N 为表面样本数。4×4 支持 32、128、512，8×8 支持 32、128。默认维持 4×4 和 32。8×8 的 32 样本与 4×4 的 128 样本均占 260 字节，加载时还须匹配文件头的 R、N。
- `8x8` 在 64 个方向上筛选可见面片、接受表面点和生成掩码。相同种子不能保证不同方向集接受相同的点。`8x8-paired` 在烘焙时定义 `LSV_MASK_PAIRED`，用额外 16 张 4×4 方向的深度图复现原始筛选规则，仅序列化 64 方向的结果，两组共用 `8x8` 渲染器。分析脚本校验原筛选与基线的 lobe 元数据一致，没有另存采样点坐标。
- 结果位于 `captures/Falcor-mask-directions/index.html`。包括等存储对比、原筛选对比、线性 EXR、相同曝光的 PNG、差异图和 CSV。报告仅列出常规 4×4 和 8×8 的独立烘焙时间。原筛选组仅用于诊断，不参与耗时比较。

## 固定方向，增加表面样本数

实验固定八面体贴图的 4×4 方向和相机的 1024 spp，只改变每个体素用于构造掩码的表面样本总数 N。有效材质 lobe 按原编号压紧后，序号为 k 的 lobe 占用区间 [floor(Nk/L), floor(N(k+1)/L))，L 为压紧后的 lobe 数。采样按每个 lobe 的原始编号和体素种子独立生成。加大 N 时，每个 lobe 的起始样本不变。

VBM1 每条记录按 32 个样本分组，每组依次存储 16 个方向的 uint32 位掩码，末尾有一个 uint32 元数据。每条记录占 2N + 4 字节。跨组 lobe 查询先累计角度插值后的共同可见数和出射可见数，再做除法。无出射样本时沿用原回退值 1。

## 运行

本机在 Falcor 根目录使用 VS 2022 x64 开发者 PowerShell。使用已配置好的 Windows Ninja Release 构建、LargeSceneVoxelization 的依赖、上一轮投影面积实验的相机、模型、网格及 Mesh PT 参考图。外部 Python 需提供 NumPy 2、Pillow、OpenEXR。Mogwai 复用上一轮 capture 脚本的 Python 环境。

```powershell
python scripts/mask_sampling/experiment.py build 32 128 512
foreach ($n in 32,128,512) { python scripts/mask_sampling/build_plugin.py $n }
python scripts/mask_sampling/experiment.py bake 32 128 512
python scripts/mask_sampling/verify.py
python scripts/mask_sampling/render.py 32 128 512
python scripts/mask_sampling/results.py
```

- 专用烘焙器、渲染插件、纯漫反射着色器副本和日志位于 `build/voxel-mask-sampling/<N>`。标准构建仍为 32，加载 128 或 512 时使用对应的实验运行目录。
- 新网格及烘焙记录位于 `resource/comparison_bakes/MaskSampling/<N>`。测时均关闭附加的投影面积比表。32 样本复现检查要求 .bin、.vmat、.vbm 与上一轮的 SHA-256 相同，渲染基线使用上一轮这三个文件。已验证的烘焙和相同配置的渲染会被复用。
- `verify.py` 按每个 lobe 的区间核对两个相邻档的全部可见性前缀位，检查元数据，并统计有效 lobe 在正面方向中心的缺样率。该比例不含未填满的无效 lobe，也不代表连续插值渲染中的回退频率。
- `results.py` 检查三档关闭掩码的结果和原 32 样本结果是否逐像素复现，输出 `captures/Falcor-mask-sampling/index.html`、线性 EXR、预览图、逐像素差异图和 CSV。每组仅使用一个固定种子，512 样本是高采样实验档，误差参考为 Mesh PT。
