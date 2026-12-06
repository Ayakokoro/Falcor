# 体素网格实例化

`RayMarchingPass` 可以从场景清单加载一组局部体素网格。一个原型可以摆放多次，实例共享其网格和 GPU 数据。场景的相机、环境光和解析光源仍由 Falcor 的 `.pyscene` 提供。

## 在 Mogwai 中摆放两株 Greasewood

1. 加载 [SimplyRendering 渲染图](../../scripts/SimplyRendering.py) 和 [Greasewood 场景](../../Scene/Greasewood/greasewood.pyscene)。
2. 在 `RayMarchingPass` 的 **Open voxel scene or grid...** 中选择 [greasewood.json](../../scripts/voxel_instances/greasewood.json)。示例引用 `resource/comparison_bakes/Greasewood/64/greasewood.bin` 及其烘焙伴随文件。
3. 选择正常着色模式（`drawMode=0`）看直接光照，或选择 Coverage 看轮廓。修改清单中的矩阵后重新读取文件，即可查看新的摆放。打开单个 `.bin` 可以切回单网格模式。

渲染脚本也可以直接选定清单。下面的路径从仓库根目录解析。

```python
from pathlib import Path

scene = Path("scripts/voxel_instances/greasewood.json").resolve()
marching = createPass("RayMarchingPass", {
    "voxelScene": str(scene),
    "drawMode": 0,
    "maxBounce": 0,
    "outputResolution": 512,
})
```

## 清单格式

```json
{
  "prototypes": [{"file": "grids/mesh_000.bin"}],
  "instances": [
    {"prototype": 0},
    {"prototype": 0, "transform": [
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      2, 0, 0, 1
    ]}
  ]
}
```

`file` 相对于清单所在目录。原型在 mesh 自身的局部坐标中烘焙，并和单网格模式使用同一套 `.bin`、`.meta`、`.vmat` 和可选的 `.vbm` 文件。`prototype` 是从零开始的下标。`transform` 是从原型局部坐标到世界坐标的静态仿射矩阵，采用 glTF 的 16 数列主序。省略矩阵代表单位变换。示例中的第二个实例沿世界 X 轴平移 2 个单位。节点存在父子关系时需导出累乘后的世界矩阵。

每个原型用局部网格包围盒建立一个 BLAS，各实例及变换组成独立的体素 TLAS。相机、反射、透射和阴影射线在实例内遍历各自的八叉树。透过一个实例后，其他实例仍可以遮挡同一条射线。场景支持静态非均匀缩放，方向掩码在原型空间查询，着色法线按逆转置变换。原始三角形的单体素裁剪 inspector 在单网格模式下使用。

已有按源 mesh 索引命名的局部网格（例如 `mesh_000.bin`、`mesh_007.bin`）时，可直接从 GLB 的活动场景导出清单：

```powershell
python scripts/python/export_voxel_instances.py model.glb grids instances.json
```

## 与 Dyagn 对齐烘焙

Metropolis 的比较可以直接使用 `resource/comparison_bakes/Metropolis/instanced-max256/instances.json` 和 `Scene/metropolis/Metropolis_Lights.pyscene`。重新生成这份比较资产时，从仓库根目录执行：

```powershell
python scripts/python/bake_instanced_voxels.py Scene/metropolis/Metropolis.glb ../dyagn/comparison_bakes/Metropolis/per-mesh-max256 resource/comparison_bakes/Metropolis/instanced-max256
```

脚本需要 NumPy 和 Release 版 `LargeSceneVoxelization`。它读取 Dyagn 的逐 mesh 局部输入与实际网格边界，用 Falcor 独立烘焙各个原型，最后从源 GLB 导出摆放。手工对齐其他模型时，可向烘焙器传 `--grid-layout minX minY minZ pitch nx ny nz`，其中 `pitch` 是局部立方体素的边长。
