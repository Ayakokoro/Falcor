# OURS 与 PT 渲染对比配置

共 6 个场景、18 组、36 张图。每组用同一台相机和同一套灯光，分别渲染体素（OURS）和三角网格（PT），**每种方法各 1024 spp**。网格为 `N³`，两张图都渲染为 `N × N` 像素。切换分辨率时保持构图不变。

## 场景和相机

使用原场景世界坐标，保留模型尺度和位置。`target` 是相机看向的世界坐标点，视线方向为 `normalize(target - position)`。统一使用 `up = (0, 1, 0)`、24 × 24 mm 画幅、宽高比 1、近远裁剪面 0.1 和 1000，关闭景深。水平和垂直视场角相同。

| 场景 | N | 光照 | position | target | 焦距 / 视场角 |
|---|---|---|---|---|---|
| Helmet | 64, 128, 256, 512 | DI | (47.55649948, 13.79249954, 44.82450104) | (0, 0, 0) | 35 mm / 37.84929° |
| JapaneseCypress | 64, 256 | DI | (-2.01976514, 1.02177525, -0.90900838) | (-1.10745239, 0.89440119, -0.51982796) | 35 mm / 37.84929° |
| Greasewood | 64, 128, 256, 512 | DI | (-0.63800526, 1.40110111, 1.76173210) | (-0.33885953, 1.01085567, 0.89097351) | 21 mm / 59.48976° |
| Chandelier | 64, 256, 512 | GI | (0.19, 0.46, 0.28) | (-0.24, -0.19, -0.34) | 35 mm / 37.84929° |
| RainbowCoralReef | 64, 256, 512 | GI | (-3.74432921, 1.25338101, -1.63507783) | (-2.82759762, 1.15251076, -1.24851811) | 35 mm / 37.84929° |
| Arcade | 256, 512 | GI | (-3.61, 3.16, 3.68) | (-3.02, 2.66, 3.05) | 21 mm / 59.48976° |

## 光照与采样

- **DI** 只计算带阴影的直接光照，间接反弹上限为 0。**GI** 包含直接光照和最多 2 次间接反弹。相机到首个表面不计入反弹次数，最后一个表面仍计算直接光照。
- **环境光** 强度 1，RGB 乘数 (1, 1, 1)，不旋转。关闭解析光源和自发光。除 Helmet 外，照明和背景均使用 `Scene/EnvMap/White.exr`。
- **Helmet** 使用 `Scene/EnvMap/nature_reserve_forest_4k.exr` 照明和反射，相机未命中时显示纯白。Falcor 经纬图中心朝向 -Z，顶部朝向 +Y，+X 位于横向 75% 处。
- **材质** 两边均使用 Lambert 漫反射 + GGX 镜面，保留原始底色、金属度和粗糙度。六个场景均为不透明材质。Helmet、JapaneseCypress、Greasewood 和 Chandelier 开启双面，另两个场景单面。
- **累积** 预热 32 帧后清零，每帧 1 spp，双精度累积 1024 帧。PT 使用分层像素采样，开启 NEE、MIS 和 BSDF 采样，关闭俄罗斯轮盘和 RTXDI。

## 模型与材质细节

路径相对于 Falcor 项目根目录。

| 场景 | 三角网格输入 | 复现要点 |
|---|---|---|
| Helmet | `Scene/Helmet/Helmet-centered.glb` | 使用已居中的模型。面罩金属度 1、粗糙度 0。 |
| JapaneseCypress | `Scene/Japanese Cypress/japanese tree.glb` | 使用 GLB 和内嵌纹理。 |
| Greasewood | `build/voxel-area-comparison/greasewood-opaque.glb` | 也可用 `Scene/Greasewood/greasewood.glb`，把全部材质设为 OPAQUE，透明度阈值 0，保留完整叶片三角形。 |
| Chandelier | `Scene/Chandelier/Chandelier.glb` | Body 金属度 1、粗糙度 0.2，蜡烛不发光。 |
| RainbowCoralReef | `Scene/RainbowCoralReef/rainbow_coral_reef.obj` | 底色使用同目录的 `textures/Image_0.jpeg`，金属度 0、粗糙度 1。 |
| Arcade | `Scene/Arcade/Arcade.fbx` | 使用平面海报版本。Poster 金属度 0，其余材质金属度 1，粗糙度均为 1。 |

Greasewood 的 PT 临时模型额外提供了与法线正交的顶点切线，保留原始位置、索引、法线、UV 和纹理。跨项目比较请使用本组 PT 参考图，早期存档的平均亮度相差约 0.45%。

## Falcor 参数与输出

- PT 的 `maxSurfaceBounces`、`maxDiffuseBounces`、`maxSpecularBounces`、`maxTransmissionBounces` 和 OURS 的 `maxBounce` 均按 DI / GI 设为 0 / 2。
- OURS 使用单层网格，投影采样 1024，BVH 求交生成 4 × 4 方向、每个方向 32 位的 Bitmask。`internalVisibilityMode=1`，`transmissionBricks=true`，`transmissionRoulette=false`。本次独立着色器已将漫反射改为 Lambert，`lambertDiffuse=false` 用于保留 GGX，直接套用该开关无法替代着色器修改。
- 数值比较使用未降噪的 32 位浮点线性 RGB EXR。PNG 预览使用 0 EV、ACES 拟合和 sRGB 编码。Helmet 的 EXR 用预乘前景加 `1 - 覆盖率` 合成白底，PNG 先对前景做色调映射，再合成白底。
- 结果目录为 `captures/lambert-ggx-1024spp/<场景>/<N>/`。每组的 `settings.json` 记录完整相机数值、材质、网格路径和着色器修改。`pairedWallSeconds` 是两种方法合计耗时，不能用于单独比较速度。
