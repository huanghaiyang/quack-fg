# quack-fg

用 Rust 编写的 Windows 实时帧生成（Frame Generation）原型，思路类似 Lossless Scaling「小黄鸭」：捕获一个目标窗口，在 GPU 上做稠密光流估计 + 运动补偿插帧，再把插好的帧显示在一个全屏无边框、置顶、点击穿透的覆盖窗口里。面向 NVIDIA（RTX 3060 Laptop 实测，DX12 后端）为默认路径，但整套管线只用 WGSL / wgpu，AMD / Intel 同样可运行。

附带一个用 CPUI 0.4.3（CPU 软件渲染的原生 GUI 框架）写的图形控制台：不带参数启动 exe（双击）或 `quack-fg gui` 打开，把会话状态、帧率曲线、13 个 GPU 阶段的实时流向、窗口选择、GPU 自测/基准和运行日志放进同一个窗口。应用图标（橡皮鸭 + 两道青色残影）已嵌入 exe，并作为控制台窗口图标与侧栏 logo。

## 用法

```powershell
Set-Location 'D:\sgames\quack-fg'
$env:Path = "C:\Users\huanh\.cargo\bin;$env:Path"

# 0. 图形控制台（不带任何参数启动 exe 也会打开它，默认在「控制台」页）
.\target\release\quack-fg.exe
.\target\release\quack-fg.exe gui --tab pipeline --target "记事本" --autostart   # 打开管线页并立刻开始帧生成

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

## 控制台（CPUI GUI，`src/gui.rs`）

```powershell
.\target\release\quack-fg.exe                    # 无参数 = 打开控制台
.\target\release\quack-fg.exe gui                # 同上
.\target\release\quack-fg.exe gui --tab windows  # 直接打开某一页
```

`gui` 子命令接受全部运行参数（`--target/-m/--mode/--fullscreen/--gpu/--cursor/--sharp`）用来预填会话配置，另有三个启动选项：

| 选项 | 作用 |
|------|------|
| `--tab console\|pipeline\|windows\|lab\|about` | 打开时停在哪一页（默认 `console`） |
| `--autostart` | 打开后立即用 `--target` 开始帧生成（需要目标） |
| `--autorun selftest\|bench` | 打开后在后台线程跑 GPU 自测或基准，界面不卡 |

五个页面（左侧栏切换，底部状态卡实时显示会话状态与「CPU 渲染 / CPUI 0.4.3」）：

- **控制台**：顶部状态条（待机 / 运行中 / 失败，右侧「开始帧生成」或「停止帧生成」按钮；运行中显示正在为哪个窗口生成、分辨率 → 输出分辨率、刷新率、倍率、锐化、GPU 型号）；4 张统计卡（捕获 / 输出 / 生成帧率、插帧倍率与运行时长）；最近 60 秒帧率曲线（每 0.25 s 一个采样点、最多 240 点，捕获 / 输出 / 生成三条线 + 60 Hz 刷新率参考虚线）；会话配置卡（目标窗口下拉 + 刷新列表 / 浏览窗口、1× 直通 / 2× / 3× / 4× 分段选择、光流插值 / 交叉淡入、全屏覆盖与捕获鼠标指针开关、锐化滑块、GPU 选择）；运行日志卡（与实时管线共用 `log` 输出，环形保留 400 行）。会话进行中配置自动禁用并提示「停止后才能修改配置」。
- **管线**：13 张阶段卡按 3 行蛇形排布（第一行 窗口捕获 → 单槽邮箱 → 上传双槽 → 亮度金字塔；第二行 分层块匹配 → 中值滤波 → 逐像素细化 → 矢量传播 → 有效性掩码；第三行 加窗 splat → 解析合成 → 锐化 blit → 覆盖层呈现），行内箭头与行尾折返箭头连成完整链路；运行中捕获 / 光流 / 合成三组卡片按事件脉冲点亮。下方「调度状态」每 250 ms 刷新一次快照：当前相位 t、配对队列、光流频率、生成帧率、上传耗时、录制+提交、捕获 → 输出尺寸、显示刷新率、GPU；再往下是每一阶段的文字说明。
- **窗口**：枚举当前桌面可见的顶层窗口（标题、尺寸、PID），可按标题或 PID 过滤，点「设为目标」写入会话配置；控制台自身与覆盖窗不出现在列表里。
- **测试台**：GPU 自测（5 项合成帧检查，逐项展示通过/失败与实测误差，并附完整控制台输出）与 GPU 基准（分辨率、迭代次数可调，展示光流 / 插值 / 上传耗时条与 2× 帧生成每捕获帧 GPU 成本、理论吞吐上限）。两者都在后台线程运行。
- **关于**：版本 / CPUI / 系统徽章、功能一览、命令行速查、使用提示。

运行机制：实时会话在工作线程里跑 `app::run_with`，与界面通过 `LiveMonitor`（`src/monitor.rs`）共享快照，`log` 输出经 `logbus` 环形缓冲进入界面；关闭覆盖窗、按 Ctrl+Alt+Q 或点「停止帧生成」都会结束会话并回到待机。界面在会话活跃时每 50 ms、空闲时每 300 ms 请求重绘。窗口默认 1280×860 并居中，启动时按当前显示器工作区（做 DPI 换算）自动收缩，最小 1000×660；从资源管理器 / 双击启动时，本进程独占的控制台窗口会在进入 GUI 后关闭（从终端里 `quack-fg gui` 启动则不动该终端）。

![控制台：待机](shots/01-console.png)
![管线：13 个阶段与调度状态](shots/02-pipeline.png)
![窗口：挑选捕获目标](shots/03-windows.png)

测试台与「关于」页：

![测试台](shots/04-lab.png)
![测试台：自测通过](shots/05-lab-selftest.png)
![测试台：基准结果](shots/06-lab-bench.png)
![关于](shots/07-about.png)

运行中（`gui --target "豆包" --autostart`，RTX 3060 Laptop，目标窗口 3840×2088 即 2575×1407@150%）：

![控制台：运行中](shots/08-live-console.png)
![管线：运行中的实时调度状态](shots/09-live-pipeline.png)

截图由 `scripts/shot.ps1` 用 `PrintWindow` 抓取（锁屏或窗口被遮挡时也能拿到完整画面，纯窗口坐标不需要交互）：

```powershell
pwsh -File scripts\shot.ps1 -Out shots\01-console.png
```

## 应用图标

`scripts/make_icon.py`（Pillow）生成整套图标素材：深蓝圆角方块 + 顶部琥珀柔光，一只向右的橡皮鸭，身后两道青色残影代表被插入的中间帧。

- `assets/`：`icon_1024.png`（1024×1024 母版）、`icon_256.png`（256×256，控制台窗口图标与侧栏 logo，编译期 `include_bytes!` 进程序，用 CPUI `Bitmap::from_png` 载入）、`icon_256.rgba`（256×256 原始 RGBA 字节，备用）、`icon.ico`（16 / 24 / 32 / 48 / 64 / 128 / 256 多尺寸）。
- `build.rs` 用 `winresource` 把 `assets/icon.ico` 和版本资源（ProductName `quack-fg`、FileDescription、FileVersion `0.1.0`、LegalCopyright `MIT License`）编进 exe。

重新生成：`python scripts/make_icon.py`（改图标只改脚本，再 `cargo build --release`）。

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
- 仅在 RTX 3060 Laptop（DX12）上跑过自测/基准；实时模式用控制台 `gui --target "豆包" --autostart` 对 2575×1407 的真实窗口做过冒烟（WGC 捕获、光流、覆盖层呈现均正常，捕获 1.2 fps、输出帧率 1.2 fps——即上述 4K 输入下的性能现状），未在真实游戏上验证。

## 目录

```
build.rs               构建脚本：把 assets/icon.ico 与版本信息嵌入 exe（winresource）
assets/                应用图标（icon.ico / icon_1024.png / icon_256.png / icon_256.rgba）
scripts/make_icon.py   用 Pillow 生成应用图标
scripts/shot.ps1       窗口截图脚本（PrintWindow，锁屏/窗口被遮挡时也能抓 GUI 画面）
shots/                 控制台截图 01–09（见上文）
src/main.rs            入口：无参数 → 控制台；带参数 → 原 CLI
src/cli.rs             命令行参数（含 gui 子命令）
src/gui.rs             CPUI 控制台：控制台 / 管线 / 窗口 / 测试台 / 关于 五页
src/monitor.rs         实时会话统计快照（LiveMonitor，250 ms 采样、60 s 历史）
src/logbus.rs          log 环形缓冲（400 行），控制台与实时管线共用
src/app.rs             实时主循环、节奏控制、DWM 跟随、窗口枚举
src/capture.rs         windows-capture 单窗口捕获 + 邮箱
src/overlay.rs         置顶透明点击穿透覆盖窗 + 热键
src/selftest.rs        合成帧自测与 bench（CLI 输出 + 控制台用的报告结构）
src/gpu/mod.rs         wgpu 初始化（DX12 优先）、适配器枚举
src/gpu/frame_gen.rs   帧生成管线编排
src/gpu/presenter.rs   交换链呈现 + 锐化 blit
src/shaders/*.wgsl     luma_color / luma_down / flow / smooth / refine / propagate / validate / splat / resolve / blit
.cargo/config.toml     crates.io 走 rsproxy 镜像
```