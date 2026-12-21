# quack-fg

用 Rust 编写的 Windows 实时帧生成（Frame Generation）原型，思路类似 Lossless Scaling「小黄鸭」：捕获一个目标窗口，在 GPU 上做稠密光流估计 + 运动补偿插帧，再把插好的帧显示在一个全屏无边框、置顶、点击穿透的覆盖窗口里。面向 NVIDIA（RTX 3060 Laptop 实测，DX12 后端）为默认路径，但整套管线只用 WGSL / wgpu，AMD / Intel 同样可运行。

## 用法

```powershell
Set-Location 'D:\sgames\quack-fg'
$env:Path = "C:\Users\huanh\.cargo\bin;$env:Path"

# 1. 找到要捕获的窗口标题
cargo run --release -- list-windows

# 2. 实时模式（Ctrl+Alt+Q 退出）
cargo run --release -- --target "记事本" -m 2
.\\target\\release\\quack-fg.exe --target "记事本" -m 2 --gpu nvidia
.\\target\\release\\quack-fg.exe --fullscreen -m 2        # 默认捕获当前前台窗口

# 3. 自测与性能基准
.\\target\\release\\quack-fg.exe selftest
.\\target\\release\\quack-fg.exe bench --width 1920 --height 1080 --iters 30
```

常用参数：`--target <标题子串>`（缺省取当前前台窗口）、`-m/--multiplier 1..4`（每捕获 1 帧最多生成几帧，2 = 翻倍）、`--mode flow|blend`、`--fullscreen`（覆盖层铺满显示器）、`--gpu <子串>`、`--cursor`、`--sharp 0..1`（输出锐化，默认 0.15）。

用法：把游戏/视频窗口放在前台或指定 `--target`，覆盖层会跟随目标窗口位置（每 300ms 用 DWM 扩展边框对齐，每 1s 重新置顶）。在竞技类在线游戏中使用前请先确认其反作弊政策：捕获 + 覆盖窗口属于注入式的“外观改动”，部分反作弊会判定违规。

## 管线（全部在 GPU 上，`src/gpu/frame_gen.rs`）

1. 捕获：`windows-capture`（Windows Graphics Capture）抓单窗口 BGRA8 帧，单槽覆盖式邮箱丢旧帧。
2. 亮度金字塔：全/半/四分之一分辨率 R32Float。
3. 分层块匹配光流（双向）：粗层 1/4 分辨率 8x8 块全搜索 ±16 → 中层 ±4 → 精细层 ±2，3x3 中值滤波 `smooth.wgsl`。
4. 逐像素细化 `refine.wgsl`：3x3 窗口 SAD 在块流 ±1 邻域搜索，把 8x8 块流变成 W×H 稠密流。
5. 逐像素传播 `propagate.wgsl`：候选 = 自身 + 8 邻域位移，5 点十字 SAD 打分；代价相同者在 9 个候选中取“支持者最多”的位移（共识投票），把被边缘锚定的真实运动扩散到平色区域和物体边界；4 对乒乓 pass。
6. 有效性掩码 `validate.wgsl`：前向/后向流一致性 + 3x3 块亮度 SAD 光度一致性，输出 A/B 两帧逐像素 mask。
7. 前向逐像素 splat（`splat.wgsl`，PointList + 加法混合到 Rgba16Float 累积缓冲）：A 帧每像素按 `dest = src + t·flow` 搬移、权重 t；B 帧按 `dest = src + (1-t)·g` 搬移、权重 1-t；mask 无效的源像素丢弃。
8. 解析 `resolve.wgsl`：有覆盖 → 除以累积权重得到 t/(1-t) 交叉淡入；无覆盖（遮挡/消失/流失败）→ 看邻域哪一帧在运动，取静止那一帧的当前像素（被遮挡的背景），都不动则交叉淡入或取最近端点帧。

节奏控制（`src/app.rs`）：按到达间隔 dt 与显示器刷新周期算出本次需要插几帧，依次生成 `k/n … 1` 的中间帧；输入帧率已足够时直通拷贝。

## 自测结果（RTX 3060 Laptop, DX12, release）

`quack-fg selftest` 5 项全过：

| # | 测试 | 结果 |
|---|------|------|
| 1 | 40x40 方块平移 (48,-24)px，t=0.5 中点帧质心误差 | PASS，0.26 px |
| 2 | 光流 A→B / B→A / 静态区域 | PASS，精确 (48,-24) / (-48,24) / (0,0) |
| 3 | 静态同帧恒等 | PASS，max diff 0 |
| 4 | t=1.0 输出等于 B 帧 | PASS，max diff 0 |
| 5 | 物体消失遮挡兜底 | PASS，输出严格等于真实帧像素 |

## 性能与已知限制（重要）

- `bench` 1080p 实测（release）：**flow 234 ms / 捕获帧**（fwd+bwd，主要是 `propagate.wgsl` 的 4 对 pass 与 `refine.wgsl`），interp 2.2 ms/生成帧，upload 2.3 ms/捕获帧。也就是说当前 1080p 下只能支撑约 4 输入 fps 的实时处理，**还没有达到游戏实时可用的性能**。下一步优化方向：把 propagate 降到半分辨率或减到 2 对 pass 并同步调整自测阈值、把 refine 的 3x3×9 SAD 改为 5 点或半分辨率、按需只对非零块做细化；更彻底的方向是接入 NVIDIA Optical Flow SDK（NVOF）拿硬件光流，`flow_fwd_pix/flow_bwd_pix` 纹理接口不变即可替换掉第 3–5 步。
- 帧生成必然增加约 1 帧（或更多，取决于缓冲深度）的显示延迟；`-m 2` 时输出刷新率翻倍但延迟不会降低。
- 平色/周期纹理区域光流存在多解，靠传播共识 + mask 校验 + 遮挡兜底压制；大相对运动边界处可能出现少量混合像素或 1–2px 的毛边（合成测试中点方块 1600 像素里约 580 个内部像素因重叠累加呈半混合色，质心仍准确）。真实游戏高纹理场景会好很多，但未在真实游戏上验证。
- 遮挡区域（新露出的背景）在该时刻只存在于一帧中，兜底选帧逻辑为启发式，可能出现边缘短暂拖影/跳变，这是所有纯光流帧生成的共同局限。
- 覆盖窗口是独立置顶透明点击穿透窗（`WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`，`WM_NCHITTEST` 返回 -1），不是注入进游戏进程。
- 仅在 RTX 3060 Laptop（DX12）上跑过自测/基准；实时模式只用合成自测验证，未做真实窗口冒烟测试。

## 目录

```
src/main.rs            入口
src/cli.rs             命令行参数
src/app.rs             实时主循环、节奏控制、DWM 跟随
src/capture.rs         windows-capture 单窗口捕获 + 邮箱
src/overlay.rs         置顶透明点击穿透覆盖窗 + 热键
src/selftest.rs        合成帧自测与 bench
src/gpu/mod.rs         wgpu 初始化（DX12 优先）
src/gpu/frame_gen.rs   帧生成管线编排
src/gpu/presenter.rs   交换链呈现 + 锐化 blit
src/shaders/*.wgsl     luma_color / luma_down / flow / smooth / refine / propagate / validate / splat / resolve / blit
.cargo/config.toml     crates.io 走 rsproxy 镜像
```