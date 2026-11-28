# 粒子水槽 · Particle Water Tank

一个能直接在浏览器里玩的 3D 水槽：水由上万个粒子实时模拟，用 WebGL2 画成连续的水面。可以搅水、倒水、染色、抽水、扔浮球，还能倾斜和晃动水槽。

**在线试玩：<https://doushui133.github.io/particle-water-tank/>**

![粒子水槽截图](docs/screenshot.jpg)

不依赖任何库，也没有构建步骤：一个 `index.html` 加 `src/` 下的几个脚本。

## 能做什么

| 工具 | 操作 |
|---|---|
| 搅动 | 在水里按住拖动，用探针球搅起水流和水花 |
| 倒水 | 按住在水槽上方倒水，拖动移动水流 |
| 染色 | 倒入彩色的水，看颜色怎么扩散、混合 |
| 抽水 | 按住指向水面，把那里的水吸走 |
| 放球 | 点一下放下浮球或铁球；水里的球可以直接抓起来扔 |
| 晃动 | 拖动来晃水槽，松手后它会自己摆回去 |

右侧面板还有：4 个场景（溃坝、双向溃坝、静水浮球、水球坠落）、倾斜控制盘和「摇一摇」、水体 / 粒子 / 流速三种显示、流动性和重力滑块、低 / 中 / 高三档粒子精度（溃坝场景约 8 千 / 1.3 万 / 2.1 万个粒子）。

视角：在水槽外拖动或右键拖动旋转，滚轮缩放；手机上单指旋转、双指缩放。

快捷键：`1`–`6` 切换工具 · `空格` 暂停 · `R` 重置 · 方向键 倾斜 · `S` 摇一摇 · `V` 切换显示。

## 原理

- **物理（`src/sim.js`）**：CPU 上的 3D FLIP/PIC 流体。粒子携带速度，一个带实心边界的 MAC 交错网格负责压力投影（不可压缩）；粒子间互相推开保持分布均匀，并用密度修正保持体积。浮球受浮力（按淹没体积）、水流拖曳和重力作用，和水双向作用。
- **渲染（`src/render.js`）**：WebGL2 屏幕空间流体渲染。先把粒子画成球体深度，做双边滤波平滑出水面，再累积厚度和颜色吸收，最后合成折射、Beer–Lambert 吸收、菲涅尔反射、高光和泡沫；水槽底的焦散随水深变化。
- **交互（`src/app.js`）**：相机、工具、界面、自适应分辨率。

各模块的接口约定见 [`docs/architecture.md`](docs/architecture.md)。

## 本地运行

需要支持 WebGL2 的浏览器（新版 Chrome、Edge、Firefox、Safari）。

```bash
node tools/serve.js        # 然后打开 http://localhost:5178/
```

也可以直接双击打开 `index.html`。

物理测试和性能基准（Node.js）：

```bash
node test/sim.test.js
```

打包成单个 HTML 文件（`dist/preview.html`）：

```bash
node tools/build.js
```

## 致谢

FLIP 的整体步骤参考了 Robert Bridson 的流体模拟方法，以及 Matthias Müller「Ten Minute Physics」里 2D FLIP 演示的结构；这里的 3D 实现是重新编写的。

## 许可证

[MIT](LICENSE)
