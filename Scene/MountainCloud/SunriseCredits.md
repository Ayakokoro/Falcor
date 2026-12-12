# 日出群山与云海 · 资产来源

## 云密度场

本场景使用 Walt Disney Animation Studios 发布的 [Cloud Data Set](https://media.disneyanimation.com/uploads/production/data_set_asset/1/asset/Cloud_Readme.pdf)。原始数据版权归 Disney Enterprises, Inc. 所有，Copyright 2017 Disney Enterprises, Inc.，采用 [Creative Commons Attribution-ShareAlike 3.0 Unported](https://creativecommons.org/licenses/by-sa/3.0/) 许可。

Disney 在原始 `README.txt` 中注明，云模型参考了 Kevin Udy 在 Colorado Clouds Blog 发布的[积云照片](https://coclouds.com/436/cumulus/2012-07-26/)，该照片同样采用 CC BY-SA 3.0 许可。

日出场景把 Disney 的云密度场复制、缩放、旋转并放置在山谷中，合成后进行高斯预过滤，得到新的云海密度场。该衍生云场继续采用 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) 许可。分享云场时请保留上述署名、来源、修改说明与许可链接。

山体由本项目的程序化地形脚本生成。此处的云资产许可仅说明原始云数据及衍生云场的授权范围。

## 获取原始数据

在仓库根目录执行以下命令。默认提取官方的四分之一分辨率网格和原始许可说明，保存在 `build/sunrise/assets`。脚本按字节范围下载，校验文件大小与 ZIP 中的 CRC32，并复用已经校验通过的文件。

```powershell
python Scene/MountainCloud/FetchDisneyCloud.py
```

添加 `--level eighth` 可获取较小的八分之一分辨率网格。若已下载 [Disney 官方 ZIP](https://assets.disneyanimation.com/wdas_cloud.zip)，可完全离线提取。

```powershell
python Scene/MountainCloud/FetchDisneyCloud.py --archive "D:/assets/wdas_cloud.zip"
```

## 图片署名示例

> Cloud data adapted from the Walt Disney Animation Studios Cloud Data Set, © 2017 Disney Enterprises, Inc. The density volume was instanced, scaled, rotated, combined and filtered to form a mountain cloud sea. Original and adapted cloud data licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Original photographic reference by [Kevin Udy](https://coclouds.com/436/cumulus/2012-07-26/).
