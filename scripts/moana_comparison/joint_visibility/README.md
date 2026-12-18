# Moana 六株灌木的联合可见性实验

[查看结果](../../../captures/moana-joint/report/compare.html) · [完整指标](../../../captures/moana-joint/report/metrics.csv) · [拟合统计](../../../captures/moana-joint/fit/stats.json)

测试沿用六株 Bay Cedar、M1 相机、原地面和纯漫反射直接光照。每张图 512 spp，从 1280 × 540 投影截取左上角为 (736,352) 的 128 × 96 区域。原光照复用先前的 PBRT 参考。另三组用独立白色远光源，光源方向与灌木中心指向相机的方向成 0°、90°、120°。120° 让逆光光源保持在地平线上方。单独的灰板校验见 [calibration.json](../../../captures/moana-joint/light/calibration.json)。

## 复现

在仓库根目录的 VS 2022 x64 开发者 PowerShell 下运行。使用本机已有的六株场景与 PBRT 原光照、黑地面参考（captures/moana-shrub-512）、本机 Embree 3、已配置的 Windows Ninja Release、Moana PBRT 和 Falcor。以下默认 python 使用带 NumPy 2 和 SciPy 的环境，校验与报告使用安装了 OpenEXR、Pillow、flip_evaluator 的 Python 3.14。PBRT、FLIP 和 Embree 路径对应本机安装。输出写入 captures/moana-joint 和 build/moana-joint，重复运行会更新实验数据。

~~~powershell
$j = "scripts/moana_comparison/joint_visibility"
$analysisPython = "$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe"
python "$j/reference.py"
& $analysisPython -X utf8 "$j/verify_light.py"
python LargeSceneVoxelization/scripts/joint_bvh.py build bake pack verify
python "$j/fit.py"
python "$j/audit.py"
python "$j/build.py"
python "$j/launch.py" --timed
& $analysisPython -X utf8 "$j/evaluate.py"
~~~

烘焙通过 LSV_JOINT_BVH 独立编译。build.py 从现有 Ninja 命令生成专用渲染插件和着色器副本。正式插件、全岛脚本、参考场景和旧网格保持原样。实验只接受本次单一、无变换的原型和单个 lobe 缓冲。当前固定中心视向仅用于内部可见性，BRDF、相机光线与跨体素阴影保留正常计算。请勿将实验运行时用于漫游或其他场景。

## 统计和拟合

1. 用体素内裁剪后的面片以 Embree 构建 BVH。按拟合时的着色法线分组，按三角形面积分层抽取每组 128 点。同一点复用于所有方向，用与该侧一致的几何法线计算正向相机投影权重。过滤源面片，没有用深度图预先剔除遮挡点。
2. 使用 8 × 8 全球八面体方向的 64 × 64 有序方向对。每个观察方向按一个确定的切向方位补充 2°、5°、10°、20°。projected_joint.npy 的轴依次为法线组、观察方向 v、入射方向 l，值为 mean(max(n·v,0) M(v) M(l))。对角线是相机可见的投影面积占比。用同一行对角线归一化得到条件可见性。这里加了观察方向投影权重，矩阵通常不对称。
3. 拟合遮挡量 1−C。只使用朝向相机与光源且分母非零的方向对，按相机投影权重、入射余弦和八面体方向的立体角加权。两项指数为 1−exp(−β(1−l·v))，β 取 4 和 64，系数非负且和不超过 1。每组写出两个 UNORM8。
4. 共享基在 β 取 4、64、1024 的三个指数函数与两个局部余弦的二次多项式所成的 18 维空间内拟合。白化 PCA 初始化，交替最小二乘学习四个共享函数，写成 32³ RGBA16F，角度轴采用 ((1−l·v)/2) 的四次方根。每组存四个独立量化到 8 位的系数，全场景共用缩放与偏置。没有用 PBRT 图像训练。此模型近似假定绕法线旋转对称。
5. 相机中心和三个测试光方向有单独的求交记录，未提供给拟合器。未压缩对照在三个方向光下直接取测试射线的条件统计。原光照对固定中心视向的 64 个入射可见性值做八面体双线性插值。3,015 个朝向相机的组里有两个没有可见点，未压缩查询回退为 1，约占出射投影权重的 0.001%。三种方法都在 lobe 累加内应用一次，保留跨体素阴影和 Coverage。全部 Falcor 模式使用新烘焙的同一组几何和材质。
6. 输出含 5 次渲染时间和每组的中位数。首轮后打乱顺序，每组重置种子和累积，逐次验证浮点图像。Falcor 在完整帧缓冲上对裁切区之外提前返回，时间包括帧循环、累积、末次同步和回读。PBRT 采用 EXR 自报时间。两者都不含烘焙、建场和启动。FLIP 为本机命令行的 67 PPD、0 EV、8 位 sRGB LDR 模式。区域指标先在原生分辨率生成误差图，再取同一掩码内的平均值。

## 如何解读

194 像素掩码由旧的 PBRT 黑地面图 Y > 0.005 决定，边界可能含地面。报告中也保留两处中心合计 98 像素和全裁切指标。四组光照等权平均后，双指数与未压缩对照的 FLIP 分别约 0.0929 和 0.0930，四系数模型约 0.0940。仅凭本次结果不足以判断三者的速度排名。5° 时共享基比双指数更符合训练样本的近顺光过渡。

逆光时关闭体素内部遮挡仍暗约 25.5%。[法线诊断](../../../captures/moana-joint/fit/normal_probe.json) 对每组的代表法线余弦与表面点几何法线余弦进行对照。它没有包含图像采样权重、纹理、地形或外部阴影，只用于提示法线聚合可能损失受光贡献。不能将其数值直接解释为像素亮度差。

double_exp.u8 和 shared.u8 分别为 18,016 和 36,032 字节。共享查找表另占 262,144 字节。gpu.bin 是同时装入三种方法用于切换的测试缓冲，含定视角未压缩记录和对齐开销。上述系数大小只描述模型存储，不能当作此次进程的实际显存用量。
