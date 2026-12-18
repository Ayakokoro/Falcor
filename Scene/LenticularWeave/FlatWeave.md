# 平坦均值面与拟合方向材质

如果目标只是让织物从左右两侧看起来像不同印花，能否把细褶皱完全去掉？这个对照将几何固定为平坦厚板，用两幅印花和一个全局参数拟合方向性。它在本场景的首碰反照率上优于当前的联合 GPIS。保持同一组参数、改用顶光后，平板会偏亮。

![同一机位的平面、细网格与联合 GPIS 首碰反照率](FlatComparison.png)

## 使用

使用已经编译的 Release 版本，在 Falcor 根目录运行

```powershell
.\build\windows-vs2022\bin\Release\Mogwai.exe --script .\Scene\LenticularWeave\RenderJoint.py
```

在 Mogwai 图选择器中选择 **Flat sheet / fitted directional albedo**，也可以在控制台中切换。

```python
joint_lod(101)              # 同时设置两个 GPIS 的节点数和平面每幅印花的宽度
joint_show("Flat")
joint_view(-45)
joint_view(45)
joint_view(45, along=True)  # 绕另一条轴观察，沿褶皱方向倾斜
flat_directional(False)     # 同一平面和同一分辨率，A、B 各占一半
flat_directional(True)      # 恢复拟合的 beta
flat_lod(800)               # 仅平面改用两幅原始 800 × 500 印花
joint_lod(101)              # 恢复相同 XZ 节点数，可选 201、101、51
joint_lighting(True)        # 顶部直射光，False 恢复首碰反照率
joint_show("Lattice")
joint_show("Macrofacet")
```

`joint_material(0)` 也会把平面设成等量混色。模式 1 和 2 在平面上均使用拟合参数，平面不加随机材质噪声。`joint_ray_spacing` 只控制 Lattice。加载自定义 JGP1 路径只会切换 GPIS 渲染图，平面对照专用于这件织物。

## 拟合数据与公式

`FlatWeavePass` 直接求射线与厚板 $[-1,1]\times[-0.02,0]\times[-0.625,0.625]$ 的交点。正面的法线为 $(0,1,0)$，背面和边缘沿用深蓝底色。对于正面命中点 $x$，用 $u=x_x/2+0.5$ 和 $v=x_z/1.25+0.5$ 读取两幅已知的线性 RGB 印花 $A(u,v),B(u,v)$。设 $\omega$ 为从命中点指向相机的单位向量，X 为跨褶皱方向。颜色由以下关系给出

$$
p_\beta(\omega)=\frac{1+\tanh(\beta\omega_x)}{2},\qquad
C_\beta(x,\omega)=(1-p_\beta)A(u,v)+p_\beta B(u,v).
$$

每条射线使用自己的方向，透视和相机抖动都参与计算。$\beta=0$ 时即使改变方向，两幅图案的混合比例始终为 1:1。该权重是颜色解码参数，未强制其等于几何可见率。

训练视角为 $\mathcal T=\{\pm15^\circ,\pm30^\circ,\pm60^\circ\}$。针对每个训练视角 $k$，取细三角面可见区间数值积分的线性 RGB 参考图 $R_k$。以平面投影和 $8\times8$ 子像素帐篷滤波计算原始印花模板 $A_{ki},B_{ki}$。在去掉轮廓及四个边界像素的区域 $\Omega_k$ 内，求

$$
\beta^*=\arg\min_{0\le\beta\le16}
\frac{1}{|\mathcal T|}
\sum_{k\in\mathcal T}\frac{1}{3|\Omega_k|}
\sum_{i\in\Omega_k}
\left\|A_{ki}+p_\beta(\omega_{ki})(B_{ki}-A_{ki})-R_{ki}\right\|_2^2 .
$$

离线拟合用每个像素中心的出射方向近似像素内方向。GPU 评估逐样本计算。六个视角等权，三个颜色通道和全部 LOD 共用同一个 $\beta^*=1.31661681$。训练集的均方误差从等量混色的 0.0239993 降至 0.0001668。

平面保留两幅已分离的印花。对每幅印花分别在 X 和 Z 轴将原始线性 RGB 最小二乘投影到低分辨率的线性基，裁剪到 $[0,1]$ 后编码为 sRGB PNG。GPU 解码后在单幅印花内部双线性插值。平面只读图集与拟合参数，不加载三角面、GPIS 或逐视角图像。相同的 XZ 分辨率仅代表采样尺寸相同，两种方法的存储和监督不同。联合网格使用表面几何与材质的观测。平面还使用已知的 A、B 图案分组和六个方向的参考颜色。

## 未参与训练的视角

图像为 224 × 140，64 spp，种子 37183。左右侧视取 −45° 和 +45°，使用与 [联合网格实验](JointGrid.md) 相同的相机、三角面参考、内部评价区域和线性 RGB 误差。切换保留率是两侧的 B 模板投影系数之差相对于细网格的比例。正视、沿褶皱倾斜 45° 及背面作为额外检查。

| 每幅印花 XZ 尺寸 | 平面等量混色侧视 MAE | 平面方向材质侧视 MAE | 平面切换保留率 | Lattice 联合侧视 MAE | Macrofacet 联合侧视 MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 201 × 126 | 0.15054 | 0.02646 | 85.1% | 0.04532 | 0.05868 |
| 101 × 64 | 0.15630 | 0.03877 | 82.5% | 0.06986 | 0.08001 |
| 51 × 33 | 0.17227 | 0.06833 | 75.5% | 0.10383 | 0.11083 |
| 800 × 500 原始印花 | 0.14888 | 0.02225 | 86.3% | — | — |

101 档平面在左右两侧的 B 投影分别为 0.1506 和 0.8486。沿褶皱倾斜 45° 时为 0.5016，细网格参考为 0.5033。切换方向系数和纹理分辨率均不改变平面首碰深度。

## 保持拟合参数，改用垂直方向光

![相同拟合参数在顶光下的直接辐亮度](FlatLighting.png)

每个渲染图使用相同的顶部方向光，法向辐照度 $E=4$，只计算 Lambert 直射项。平面使用 $L_o=4 C_\beta/\pi$。细几何正面是单值高度场 $y=h(x)$，垂直光线不受其他褶皱遮挡。参考对相机可见区间中的每个三角面先乘 $4/(\pi\sqrt{1+h'(x)^2})$，再做像素积分。两个 GPIS 使用采样到的法线和各自的阴影射线。所有结果均未针对灯光重新拟合。

| 方法 | 左右侧视平均辐亮度 | 左右侧视辐亮度 MAE | 正视辐亮度 MAE |
| --- | ---: | ---: | ---: |
| 细网格参考 | 0.2970 | — | — |
| 平面，101 × 64 | 0.4541 | 0.1573 | 0.1264 |
| 平面，800 × 500 | 0.4486 | 0.1517 | 0.1205 |
| Lattice，101 × 5 × 64 | 0.3195 | 0.0719 | 0.0613 |
| Macrofacet，101 × 5 × 64 | 0.3247 | 0.0829 | 0.0615 |

误差在显示裁剪前计算。顶光下，平面把所有可见坡面当成朝上的表面，丢失了坡度与照明余弦的联系。提高印花分辨率无法补回这一项。此处测试的是依赖观察方向的有效反照率，未拟合入射方向、遮蔽或满足互易性的完整 BSDF。只测试了一种直接光照，结论不能推广到所有方向材质或所有光照。

## 复现

从 [联合网格文档](JointGrid.md) 设置 Release Python 环境、装好 NumPy 和 SciPy。单独验证平面与顶光可以直接使用随场景提供的文件。重新拟合只需执行 `BakeFlat.py`，加 `--output` 可另存一份。

```powershell
cmake --build build/windows-vs2022 --config Release --target LatticeGPISPass --parallel 6
python Scene/LenticularWeave/BakeFlat.py
python Scene/LenticularWeave/ValidateFlat.py --spp 64 --lighting
```

原始数据在 `build/JointGrid/flat`。`metrics.json` 保存 40 组反照率结果，`lighting.json` 保存 12 组辐亮度结果。使用已有 `build/JointGrid/final` 对照时，运行以下命令生成离线报告。若没有该目录，先运行 `python Scene/LenticularWeave/ValidateJoint.py --output build/JointGrid/final --spp 64`。

```powershell
python Scene/LenticularWeave/ReportJoint.py --input build/JointGrid/final --flat build/JointGrid/flat
```

打开 `build/JointGrid/comparison.html`，切换“平面方向材质”和“顶光”。完整的其他对照选项在 [联合网格复现实验](JointGrid.md#复现实验) 中。
