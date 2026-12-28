# Contour Mold

**Blender 5.0 及以上版本适用，两个版本都免费开源** · [English](README.md)

[**下载 Studio**](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/dist/Contour-Mold-Studio-3.4.9.zip) · [**下载基础版**](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/dist/Contour-Mold-0.1.0.zip) · [看基础版操作演示](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/docs/Contour-Mold.mp4)

蝴蝶结上的一道褶子，我愿意花一下午慢慢捏。可每换一个造型，外框也得从头再画一遍。于是我用 Codex 做了这个插件，让 Blender 顺着模型生成外壳，打印前还能先看看要用多少硅胶。

## 下载哪一个？

| 版本 | 适合做什么 | Blender 侧栏 |
| --- | --- | --- |
| [基础版 0.1.0](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/dist/Contour-Mold-0.1.0.zip) | 蝴蝶结这类平背件。可选硅胶间距、检查内腔、导出分片外壳。 | Contour Mold |
| [Studio 3.4.9](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/dist/Contour-Mold-Studio-3.4.9.zip) | 除了平背件，还能做立体对合模、随形双片模，支持正模中空和夹位检查。 | Contour Mold Studio |

两个版本都能独立安装、离线使用，也都可以加自己的文字或图案。公开版面板为英文，下文保留了按钮原名，方便对照。

## 安装

1. 从上面的链接下载所需版本的 ZIP，保持压缩包原样。绿色 **Code** 菜单下载的是整个源码包。
2. 在 Blender 打开 **编辑 → 偏好设置 → 获取扩展**。打开右上角菜单，选 **从磁盘安装**，选择插件 ZIP。若没有显示面板，到 **偏好设置 → 插件** 确认已启用。
3. 在物体模式选中一个封闭网格。鼠标移到 3D 视图，按 **N**，打开对应的侧栏标签，先核对毫米尺寸。模型最长边不能超过 400 mm。

## Studio 使用方法

选好模式后点 **Generate** 即可。面板推荐仅供参考，只有点 **Apply recommendation** 才会切换到推荐模式。

| 模式 | 用法 |
| --- | --- |
| **Flat Back 平背随形** | 调整硅胶间距和外壳壁厚，正模与底板一起打印，围边分片拆卸。底部略不平可以先预览切平效果。大件可从底部掏空正模。 |
| **Press Mold 立体对合** | 每半个正模与底板连成一件，围框默认分开打印。把围框对准底板夹紧，两边分别灌硅胶。固化后得到带凹凸定位的两半软模。默认先放料再对扣，需要浇口时再勾选 **Add casting sprue**。启用浇口后，每侧围框与底板会合为一件打印。 |
| **Split Shell 随形双片** | 打印两块带正模的底板和两件随形硬壳，两边分别灌硅胶。成型后可以继续用硬壳托住两片薄硅胶，减少变形。 |

- **检查装配。** 看分型面、倒扣、排气路径和夹子能否夹到。必要时输入手头夹子的实际尺寸。平背模式默认壳厚 2.4 mm，底板边缘厚 2.2 mm，台阶高 2.0 mm。斜面贴合和一体挡胶边有助于减少渗漏，灌胶前请试装、试漏。
- **加自己的标志。** 展开 **Logo**，勾选 **Add a logo to the silicone**，输入文字或选择平面图形。文字可以沿边排列。生成后查看位置和读字方向。
- **导出打印件。** 选中生成的零件，导出装有各件 STL 的 ZIP。硅胶预览保留在 Blender。打印前在切片软件里检查尺寸和接触面。

目前做了数字模型检查。实际夹力、困气、漏胶和脱模情况仍需实物验证，建议先打印一套小样试灌。

## 基础版使用方法

[![在 Blender 中看基础版操作演示](docs/preview.jpg)](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/docs/Contour-Mold.mp4)

### 用自己的模型试一次

1. 在物体模式下，**选中一个封闭、有平背的网格**，核对毫米尺寸和正面朝向。

   遇到曲面背或背面未封闭的网格，把纹理朝上并启用 **Flat-Back Relief（浮雕补平背面）**。自动模式从世界 +Z 向下投影，在副本上填实背面和倒扣，原件保留。投影只取正面可见纹理，请复核小孔和侧面细节。

2. 用 **Silicone gap** 调正模到围壳内壁的间距，用 **Shell thickness** 调打印壳厚。第一次可以保留 **Auto split and tab placement**，让插件安排分缝和夹耳。也可以手选 2、3 或 4 片，调整各条分缝的角度。
3. 点 **Generate Mold Box** 生成。用 **Gap** 看间距，用 **Open** 展开围壳，检查夹子能否伸进去、浇口和排气孔是否合适。点 **Pour** 拖动液面，看预计用胶量。点 **Flip & Stand** 看硅胶模翻过来后支脚能否放平。
4. 想换一套参数，点 **Generate New Set** 生成新的一组。原模型和之前的结果都会保留，方便对比。
5. 选中目标组里的任一零件，导出 STL 压缩包。正模和底板合成一份 STL，每片围壳各一份。硅胶预览留在 Blender 里。切片时请再核对尺寸。

### 刻上自己的标志

生成前勾选 **Engrave logo on base**。选 **Custom Text** 输入文字，或选 **Object** 指定已有的填充曲线、文字或平面网格。图形应放在自身的 XY 平面上，轮廓闭合，从上方看能正读。生成时让正模保持为活动物体。

插件会把图形镜像后凹刻在底板台面上，硅胶成模后就能得到正读的凸字。打印前用 **Base** 和 **Check Logo on Silicone** 核对字向。空间不足时插件会跳过标志。切片时无需再镜像。

### 试装、灌胶和脱模

先试装，检查围壳接缝和底板能否夹紧。灌胶时保持排气孔畅通。启用 **Cast cross-shaped feet** 后，灌至齐口并刮平，槽里的硅胶和模具一起固化，翻过来就能当支脚。

自动分模时，面板会提示硅胶固化后怎样拆硬壳。

- **侧拉（Pull the sections outwards）**。两侧有退出空间时，松开夹子，把各片围壳向外拉开。
- **先上提再分开（Lift the shell first, then separate）**。如果侧拉容易卡住，插件会在悬挑下方让出空间，局部用胶量可能增加。高度不超过硅胶间距的浅浮雕也会采用上提。此时自动浇口会取消喇叭扩口。如果手动保留扩口，上提前检查是否需要修掉凸出的浇口料。

**正模能否脱胶要单独看。** 硬壳拆掉后，倒扣仍可能让硅胶抱住正模。提前看看哪里能翻开软胶，是否要留出开刀的位置。拆壳和倒扣提示仅供参考，预览无法预测困气、漏胶或硅胶变形。

## 从源码打包和测试

在仓库根目录运行以下命令。打包只需要 Python 3 标准库，两个插件安装包都会生成到 `dist/`。

```sh
python3 build.py
```

用独立的 Blender 后台进程测试源码。若命令行找不到 `blender`，请换成 Blender 可执行文件的路径。

```sh
blender --background --factory-startup --python-exit-code 1 --python tests/run.py
blender --background --factory-startup --python-exit-code 1 --python tests/studio.py
```

基础版测试会生成 8 种样件并读回导出的 STL。只想快速检查一件，可以在第一条测试命令末尾加 `-- TinyFloret`。Studio 测试会同时加载两个插件，运行三种模式，检查 12 个导出的 STL。数字验证使用 Blender 的 Python 模块（`bpy 5.3.1`）。

## 开源许可

本插件采用 [GNU 通用公共许可证第 3 版或更高版本](LICENSE)（`GPL-3.0-or-later`）。你可以按许可条款使用、研究、修改和再分发插件。
