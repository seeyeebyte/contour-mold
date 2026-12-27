# Contour Mold

**Blender 5.0+ 免费开源随形母模插件 · 0.1.0 测试版** · [English](README.md)

每次做硅胶模，我都得在 Blender 里沿着正模的起伏，一点点画出包住它的围壳。想省点硅胶，就得反复调间距。分好片以后，还得挪动夹耳，给夹子留出位置。

我想，做硅胶模的朋友应该也常碰到这些事。于是我和 Codex 一起做了 Contour Mold。选中一个平背正模，就能生成带正模的底板和可拆的随形围壳。

**[下载插件安装包](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/dist/Contour-Mold-0.1.0.zip)** · [观看演示视频](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/docs/Contour-Mold.mp4)

[![点击观看 Contour Mold 在 Blender 中的操作演示](docs/preview.jpg)](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/docs/Contour-Mold.mp4)

**当前是测试版。** 我用 Blender 的 Python 模块（`bpy 5.3.1`）跑了 8 种自动生成的样件，检查了几何结构和 STL 导出。这一版还没做实物打印和灌胶验证，建议先试一件小样。

## 安装

1. 下载 [Contour-Mold-0.1.0.zip](https://raw.githubusercontent.com/seeyeebyte/contour-mold/main/dist/Contour-Mold-0.1.0.zip)，保留 ZIP 格式。仓库右上角的 **Code → Download ZIP** 下载的是整份源码。
2. 打开 Blender 的 **编辑 → 偏好设置 → 获取扩展**，点右上角菜单，选 **从磁盘安装**，再选刚才的插件安装包。
3. 在 3D 视图按 **N**，打开侧栏里的 **Contour Mold**。如果没看到这个标签，到 **偏好设置 → 插件** 确认已启用。

插件在本机运行，无需另装依赖。面板使用英文，下面保留了按钮原名，方便对照。

## 用自己的模型试一次

1. 在物体模式下，**选中一个封闭、有平背的网格**，核对毫米尺寸和正面朝向。

   遇到曲面背或背面未封闭的网格，把纹理朝上并启用 **Flat-Back Relief（浮雕补平背面）**。自动模式从世界 +Z 向下投影，在副本上填实背面和倒扣，原件保留。投影只取正面可见纹理，请复核小孔和侧面细节。

2. 用 **Silicone gap** 调正模到围壳内壁的间距，用 **Shell thickness** 调打印壳厚。第一次可以保留 **Auto split and tab placement**，让插件安排分缝和夹耳。也可以手选 2、3 或 4 片，调整各条分缝的角度。
3. 点 **Generate Mold Box** 生成。用 **Gap** 看间距，用 **Open** 展开围壳，检查夹子能否伸进去、浇口和排气孔是否合适。点 **Pour** 拖动液面，看预计用胶量。点 **Flip & Stand** 看硅胶模翻过来后支脚能否放平。
4. 想换一套参数，点 **Generate New Set** 生成新的一组。原模型和之前的结果都会保留，方便对比。
5. 选中目标组里的任一零件，导出 STL 压缩包。正模和底板合成一份 STL，每片围壳各一份。硅胶预览留在 Blender 里。切片时请再核对尺寸。

## 刻上自己的标志

生成前勾选 **Engrave logo on base**。选 **Custom Text** 输入文字，或选 **Object** 指定已有的填充曲线、文字或平面网格。图形应放在自身的 XY 平面上，轮廓闭合，从上方看能正读。生成时让正模保持为活动物体。

插件会把图形镜像后凹刻在底板台面上，硅胶成模后就能得到正读的凸字。打印前用 **Base** 和 **Check Logo on Silicone** 核对字向。空间不足时插件会跳过标志。切片时无需再镜像。

## 试装、灌胶和脱模

先试装，检查围壳接缝和底板能否夹紧。灌胶时保持排气孔畅通。启用 **Cast cross-shaped feet** 后，灌至齐口并刮平，槽里的硅胶和模具一起固化，翻过来就能当支脚。

自动分模时，面板会提示硅胶固化后怎样拆硬壳。

- **侧拉（Pull the sections outwards）**。两侧有退出空间时，松开夹子，把各片围壳向外拉开。
- **先上提再分开（Lift the shell first, then separate）**。如果侧拉容易卡住，插件会在悬挑下方让出空间，局部用胶量可能增加。高度不超过硅胶间距的浅浮雕也会采用上提。此时自动浇口会取消喇叭扩口。如果手动保留扩口，上提前检查是否需要修掉凸出的浇口料。

**正模能否脱胶要单独看。** 硬壳拆掉后，倒扣仍可能让硅胶抱住正模。提前看看哪里能翻开软胶，是否要留出开刀的位置。拆壳和倒扣提示仅供参考，预览无法预测困气、漏胶或硅胶变形。

## 从源码打包和测试

在源码根目录运行以下命令。打包只用 Python 3 标准库，生成的安装包位于 `dist/Contour-Mold-0.1.0.zip`。

```sh
python3 build.py
```

用独立的 Blender 后台进程测试源码。若命令行找不到 `blender`，请换成 Blender 可执行文件的路径。

```sh
blender --background --factory-startup --python-exit-code 1 --python tests/run.py
```

在命令末尾加 `-- TinyFloret` 可快速检查一款小件。完整测试会生成 8 种样件，检查实体闭合、灌胶体积、上提模式的自动浇口和支脚落地高度，再逐个读回导出的 STL。

## 开源许可

本插件采用 [GNU 通用公共许可证第 3 版或更高版本](LICENSE)（`GPL-3.0-or-later`）。你可以按许可条款使用、研究、修改和再分发插件。
