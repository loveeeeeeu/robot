# ROS1 / Gazebo 基础环境冒烟

当前主机 WSL 的 Ubuntu 为 26.04，未发现 ROS 或 Gazebo。为避免改动现有系统，本次使用 Docker Desktop 下载并运行 `osrf/ros:noetic-desktop-full`。ROS Noetic 的官方目标平台是 Ubuntu 20.04，已于 2025-05-31 结束官方维护，见 [ROS Noetic 维护结束公告](https://discourse.openrobotics.org/t/ros-noetic-end-of-life-may-31-2025/43160/)。这里仅作为既定 ROS1 论文方案的隔离仿真环境。

在项目目录的 PowerShell 中，Docker Desktop 已启动时运行：

```powershell
docker pull osrf/ros:noetic-desktop-full
docker run --rm --network none --mount "type=bind,source=$PWD\ros1_headless_smoke.sh,target=/tmp/ros1_headless_smoke.sh,readonly" osrf/ros:noetic-desktop-full bash /tmp/ros1_headless_smoke.sh
```

脚本在容器内启动 ROS 和无界面的 Gazebo 空世界，检查 `/gazebo/get_model_state` 服务及 `/clock` 消息。容器退出后自动移除，镜像保留在 Docker 中。本次已通过这项检查；它没有加载机器人、行人、传感器、导航栈或 DWA，也没有将本项目 A1–A4 与 ROS 接通。

本次为回环通信设置 `ROS_HOSTNAME=localhost`、`ROS_IP=127.0.0.1` 和 `no_proxy`，并禁用容器网络。后续多容器或跨主机通信需要重新配置 ROS 网络，不应直接沿用这个单容器隔离配置。

## TurtleBot3 与 DWA 静态障碍基线

`ros1_nav/Dockerfile` 在上述镜像中安装 `move_base`、DWA 与 TurtleBot3 仿真包。`corridor.world` 和生成的 `corridor.pgm` 描述一条走廊及一个固定箱体；小车从原点向 `(4, 0)` 发送导航目标。运行：

```powershell
docker build -t social-nav-noetic:dev ros1_nav
python ros1_nav/generate_map.py
New-Item -ItemType Directory -Path runs/my_ros_baseline
docker run --rm --network none --mount "type=bind,source=$PWD\ros1_nav,target=/workspace/ros1_nav,readonly" --mount "type=bind,source=$PWD\runs\my_ros_baseline,target=/workspace/output" social-nav-noetic:dev bash /workspace/ros1_nav/run_baseline.sh
```

请选用新的输出目录，脚本不会覆盖已有 `result.json`。本次结果为 `runs/ros_nav_baseline/result.json`：`move_base` 返回成功，记录到约 4.19 m 里程计路径。该试验固定 `map→odom` 为单位变换，相当于假设起始地图与里程计理想对齐；箱体是静态物体，距离指标由里程计估算。它**不验证定位、RGB-D 相机、行人、社交代价或宿主机 A1–A4 的桥接**，也不代表实机避障性能。官方 TurtleBot3 参数在本实验中采用 10 Hz 的 `move_base` 控制频率；尚未验证 20 Hz 控制或监测。

之后的容器—宿主机桥接需要重新配置网络，并明确帧时间戳、超时、过期结果和控制命令仲裁。不能把 VLM 输出的 `(v_h, ω_h)` 直接当作 DWA 自带的偏好输入；需要设计规划器/代价项接口并验证与 `move_base` 的控制关系。

下一步桥接设计建议：容器中的控制和监测循环不等待 HTTP；异步工作线程使用单槽最新帧和最多一个在途请求，携带 episode ID、帧序号和仿真时间，宿主机返回关联 ID 与决策。容器以本地单调时钟判断响应超时，丢弃跨 episode、乱序或过期结果；网络故障时执行事先定义并经过仿真验证的降速/停止策略。当前仅实现下节的手动意图仲裁与看门狗，宿主机服务、异步请求和社交代价项尚未实现。

## 第 1 步：静态人形、RGB-D 与手动仲裁

`stage1.launch` 在同一走廊中增加静态人形及 RGB-D 相机，并将 `move_base` 的输出重映射至 `/cmd_vel_nav`。`arbiter_node.py` 使用 20 Hz 目标周期处理手动注入的 STOP、SLOW 和 CLEAR；它发布 `/cmd_vel_arbiter`，独立 `base_watchdog.py` 是 `/cmd_vel` 的唯一预期发布者，以 0.12 s 的单调时钟输入超时归零。该阈值仅约为 2.4 个仲裁周期，高负载可能导致误停，尚需压力测试。由于 Gazebo 相机需要渲染，容器使用 Xvfb 和 Mesa 软件渲染；无需可见 GUI。

完整仿真验收（选择新的输出目录）：

```powershell
docker build -t social-nav-noetic:dev ros1_nav
New-Item -ItemType Directory -Path runs/my_stage1
docker run --rm --network none --mount "type=bind,source=$PWD\ros1_nav,target=/workspace/ros1_nav,readonly" --mount "type=bind,source=$PWD\runs\my_stage1,target=/workspace/output" social-nav-noetic:dev bash /workspace/ros1_nav/run_stage1_acceptance.sh
```

输出包括传感器核验 `sensor_probe.json`、RGB 图片 `rgb.png`、目标及故障注入结果 `acceptance.json` 和轨迹/控制日志 `trace.csv`。核验按图片/激光采样时间查询 TF；断流通过让仲裁节点忽略对应输入模拟，原始 ROS 话题仍由仿真发布；另对激光与里程计注入过期消息时间戳。`SIGKILL` 真实杀死仲裁进程，分别记录零命令时间及停稳窗口的起点：新鲜里程计的线速度低于 0.02 m/s、角速度低于 0.05 rad/s，且持续 0.15 s。现有测试只覆盖有限仿真场景，不能保证实机或所有负载下的停止时间。

2026-12-07 最终版本一次完整运行见 `runs/stage1_v2/`：手动 STOP 过期后保持停车，SLOW 将 0.22 m/s 导航建议限制为 0.08 m/s；三次强杀后的停稳窗口起点分别为 0.201、0.262、0.383 s。连续基线及手动阶段的仲裁周期 P50/P95/最大值为 50.10/50.17/50.32 ms；包含故意杀进程与重启时的最大间隔为 860.11 ms。单次实验中两种轨迹在终点附近各有一次超过 0.2 rad/s 的转向符号变化，不能据此宣称完全无振荡。DWA 演示参数调整为 `min_vel_theta=0.25`、`max_vel_theta=1.0`、`acc_lim_theta=1.5`，属于仿真参数而非实机标定。

为同场景的纯 DWA 对照，可运行 `run_pure_dwa.sh` 并输出至另一空目录；该对照保留命令超时看门狗，但不启用独立激光安全仲裁，**仅供隔离仿真**。在项目目录生成对照图：

```powershell
New-Item -ItemType Directory -Path runs/my_pure_dwa
docker run --rm --network none --mount "type=bind,source=$PWD\ros1_nav,target=/workspace/ros1_nav,readonly" --mount "type=bind,source=$PWD\runs\my_pure_dwa,target=/workspace/output" social-nav-noetic:dev bash /workspace/ros1_nav/run_pure_dwa.sh
python ros1_nav/plot_pure_vs_manual.py --pure runs/my_pure_dwa/pure_trace.csv --manual runs/my_stage1/trace.csv --output runs/my_stage1/comparison.png
```

Windows PowerShell 下运行 Python 回归测试时，先设置 UTF-8 输出，避免现有 A4 后台日志中的符号触发 GBK 编码错误：

```powershell
$env:PYTHONIOENCODING = "utf-8"
python -m unittest test_social_nav_e2e.py test_adapters_e2e.py test_photo_pipeline.py test_arbiter_core.py -q
```

本步骤使用简化静态人形、仿真传感器、理想 `map→odom` 对齐和试验性的机器人半径、扫描覆盖及制动参数。激光中的无穷值保守地不算作已验证覆盖，可能导致空旷环境停滞；旋转扫描仅是保守近似，不能证明整个车体扫掠区域安全。第 1 步单独运行时不启用认知服务；节点不具备实机安全认证。ROS1 的单发布者在该实验启动图中检查，并不能阻止其他进程擅自向 `/cmd_vel` 发布；实际底盘仍需独立硬件/控制器级命令超时保护。

## 第 2 步：异步认知服务与门禁

第 2 步仿真新增 `cognitive_service.py` 和 `ros1_nav/cognitive_worker.py`。宿主机服务只监听 `127.0.0.1`，容器使用 Docker Desktop 的 `host.docker.internal`；这里必须使用 Docker bridge，不能再使用 `--network none`。服务提供 `/health` 和 `/decide`，以非阻塞锁拒绝并发推理，繁忙时返回 429。服务日志不写 API Key 或图片内容；RGB 帧只在显式启用时存入仿真结果目录。

客户端默认启用办法三策略（`~vlm_policy:=combo`）：最低调用间隔、严格社交需求、SLOW/CLEAR 新鲜复用（默认**不**复用 STOP）、无社交时 CLEAR 并每约 6 s `empty_reprobe`；发起 `/decide` 前可本地注入 `SLOW_DOWN`。STOP 落地需证据（激光近障，或举手标签+YOLO 有人+分差≥0.05），否则降为 SLOW。慢行/停车时 `DecisionGate` 墙钟/仿真年龄上限约 7 s（`~gate_static_mono_age`），位移 0.5 m 与航向 30° 不变。Stage2 默认 `stage2.launch`（mesh 人物）；第 1 步仍用 `stage1.launch` 简化人。可用 `STAGE2_VLM_POLICY` / `STAGE2_VLM_EMPTY_REPROBE_S` 等覆盖。离线对比：`python compare_vlm_policy_live.py`（加 `--real`；`--static-gate-s 7`）。

容器保留原仲裁节点和看门狗；认知工作线程最多一个在途请求，采用最新帧覆盖。身份、时钟、空间门禁和意图采纳使用同一把锁，与 20 Hz 输出隔离。请求 HTTP 超时 6 s；墙钟/仿真年龄默认 3 s，慢行/停车准静态时可放宽到约 7 s；空间上限为 0.5 m 和 30°。时钟回退作废旧 epoch 并保守停车；STOP 失联保持直至锁存终止。两次 CLEAR 必须使用不同相机时间戳。当前仅仿真 RGB 决策，深度尚未关联行人距离。

在项目目录先启动 mock 服务（独立 PowerShell 窗口），再执行容器验收，使用新的空目录：

```powershell
New-Item -ItemType Directory -Path runs/my_stage2a
$env:PYTHONIOENCODING = "utf-8"
python -u cognitive_service.py --mode mock --bind 127.0.0.1 --port 18765 --log runs/my_stage2a/service.jsonl
```

```powershell
docker run --rm --network bridge --mount "type=bind,source=$PWD\ros1_nav,target=/workspace/ros1_nav,readonly" --mount "type=bind,source=$PWD\runs\my_stage2a,target=/workspace/output" social-nav-noetic:dev bash /workspace/ros1_nav/run_stage2.sh
```

`runs/stage2a_liveness/` 包含可追溯的服务端和容器端 JSONL 及 `stage2a_result.json`。故障测试大部分时间用零速度导航建议使机器人静止；STOP 断连测试切回真实 `move_base`，在机器人运动后触发。断流通过容器指定不可达端口模拟，时间戳重放用于模拟相机卡帧；并非对真实相机或网络物理故障的全面验证。单次 5 秒延迟测试期间周期 P50/P95/最大值为 50.12/50.20/50.25 ms；STOP 后有 5 秒挂起请求时，失联锁存在最近有效决策后约 10.05 s 触发。这些结果不能推断硬实时保证。

真实模型模式需要项目 `.env` 中可用的视觉模型配置。先创建另一个空目录并在独立 PowerShell 窗口启动：

```powershell
New-Item -ItemType Directory -Path runs/my_stage2b
$env:PYTHONIOENCODING = "utf-8"
python -u cognitive_service.py --mode real --bind 127.0.0.1 --port 18767 --log runs/my_stage2b/service.jsonl --warmup-image runs/stage2_mesh_yolo/rgb.png
```

real 模式预热完成前 `/health` 为 503/`warming`；看到日志 `cognition service ready` 或 `/health` 返回 `ready` 后再开容器。容器 `run_stage2.sh` 在 `STAGE2_ACCEPT=real` 时也会轮询 `/health`。调试可加 `--skip-warmup`（冷启动可能污染 Episode）。

待服务就绪后，在另一窗口运行：

```powershell
docker run --rm --network bridge -e STAGE2_TEST_ENABLED=false -e STAGE2_ACCEPT=real -e STAGE2_URL=http://host.docker.internal:18767/decide -e STAGE2_FRAME_DIR=/workspace/output/frames --mount "type=bind,source=$PWD\ros1_nav,target=/workspace/ros1_nav,readonly" --mount "type=bind,source=$PWD\runs\my_stage2b,target=/workspace/output" social-nav-noetic:dev bash /workspace/ros1_nav/run_stage2.sh
```

默认空缓存与空 L2；可通过 `--memory` 只读加载已有文件，模拟经验不应当成真实验证。该入口不调用 A3/A4，不做反馈，不写缓存/L2。

2B 当前未通过完整 Episode：`runs/stage2b_attempt2/` 的 60 s 试验在机器人接近目标时结束，另有三次因响应过期或服务繁忙而安全终止。最终版本 `runs/stage2b_restart/` 中，两次收到的响应均超过 3 s，机器人未移动并安全终止；`runs/stage2b_liveness/` 则因运行环境中断而不计入完整实验。combo + 静态门禁 7 s 短 Episode 复验见 `runs/stage2b_static_gate/`：90 s 内未到达（约 `(2.21, -0.77)`），但 19/20 次响应在 7 s 静态门禁下全部采纳、无 `mono_age` 丢弃；失败主因转为 VLM 过频 STOP/复用放大停车，而非 3 s 时效丢弃。第一帧中静态人形可见但 YOLO 报告 0 人，说明该简化模型存在域偏移；不能把全部帧的 0 人结果都算作漏检，因为部分帧可能已不含人。预热轮运行期间 26 次已收到响应中 4 次被 3 s 墙钟门禁丢弃；服务端及完整客户端日志可能还包含试验结束后落盘的尾部事件。`perception_summary.json` 的已收到响应比例以完整日志为分母，包括这类尾部事件；HTTP 超时与 429 分开统计。

第 2 步后的第 1 步回归见 `runs/stage1_after_stage2/`：三次 SIGKILL 的零命令均在 0.101–0.121 s 内发出，但第 2 次里程计停稳窗口直到 0.865 s 开始，超过 0.5 s 目标；轨迹显示零命令后出现明显角速度反弹，根因仍待分析。此前一次 3/3 通过不代表制动时间稳定，当前不能声称该安全验收已可靠通过。

## 制动原因与人物外观诊断

`ros1_nav/run_braking_diagnostic.sh` 启动原场景及看门狗，重复执行短时速度输入后停止发送，分别记录 `/cmd_vel`、世界里程计和轮关节位置。它模拟仲裁输入断流，**不执行 SIGKILL**。低速命令上限为 0.10 m/s、转弯角速度 0.15 rad/s；较高速度组目标为 0.22 m/s、0.60 rad/s。停稳要求线速度小于 0.02 m/s、角速度小于 0.05 rad/s，连续保持 0.15 s，并记录该窗口起点。

默认仿真现经 `render_candidate_robot.py` 将**主动轮** μ 设为 0.8（万向轮保持库存 0.1）；可用 `STAGE_WHEEL_MU=0.1` 复现旧滑移。该值是 Gazebo 接触量级修正，**不是**实机轮胎标定。`runs/stage2_stand_firm/braking_low_mu08/` 与 `braking_high_mu08/` 在该默认下低速 24/24、高速 12/12 均 ≤0.5 s。

原 TurtleBot3 库存 μ=0.1 下，低速直行 8 次均在 0.5 s 内，转弯 16 次中 5 次超时；较高速度 12 次中 3 次超时，其中一次在 2.2 s 观察期内未停稳。一个低速超时样本中，车轮约 0.22 s 后接近停转，而车体角速度仍增大再衰减，指向轮地接触滑移；这不是算法缺陷。

较高速度未停稳的样本在观察期内按里程计速度积分已行进约 0.190 m；当前安全层在目标线速度 0.22 m/s、反应时间 0.30 s、减速度 0.35 m/s² 下计算的动态距离项约 0.135 m（不含固定车体半径和余量）。二者的几何口径并不完全相同，不能直接当作碰撞结论，但表明制动模型亟须结合弯道扫掠区域与更多实测重新标定。统计见 `runs/braking_comparison/braking_high_summary.json`。

保留上游 [Gazebo 差速插件源码](https://github.com/ros-simulation/gazebo_ros_pkgs/blob/noetic-devel/gazebo_plugins/src/gazebo_ros_diff_drive.cpp)及版权说明于 `ros1_nav/diffdrive_experiment/`。候选版本按各轮实测速率计算受限轮速，仅在隔离试验加载；它仍有低速转弯 2/16 次超时，**没有替换默认插件**。单独将试验轮地 μ 设置为 0.8 后，低速 24/24 次和较高速度 12/12 次均在 0.5 s 内，但一次低速样本达 0.488 s；两组实际断流前状态不完全相同，μ 也未实机标定，不能将该结果当作可靠安全验证。对照图和数据见 `runs/braking_comparison/`，另见各试验原始目录。

可在空目录复现原插件低速诊断：

```powershell
New-Item -ItemType Directory -Path runs/my_braking_diagnostic
docker run --rm --network none --mount "type=bind,source=$PWD\ros1_nav,target=/workspace/ros1_nav,readonly" --mount "type=bind,source=$PWD\runs\my_braking_diagnostic,target=/workspace/output" social-nav-noetic:dev bash /workspace/ros1_nav/run_braking_diagnostic.sh
```

骨骼人物外观试验使用 Gazebo 自带网格，保留独立的静态碰撞柱，不改变默认场景。`runs/human_actor_batch_fresh/` 记录 10 张递增时间戳的同一人物帧：YOLO 10/10 检出，CLIP 10/10 输出“举手停止”，其中 5 帧分差门控通过；这不是独立样本，也不是实景准确率。人物骨骼原点与碰撞柱中心存在约 0.11 m 水平偏差，相机、深度和激光采样未同步，集成前须重新校准。

对同一张双臂向下图片，固定礼让规则只改变描述符，`qwen3-vl-plus` 分别输出 STOP 与 SLOW_DOWN；这只是单次配对探测。检查发现 `cognitive_service.py` 的只读入口遗漏了旧流程已有的门控风险提示，已补上，并为所有自动标签提示其未经核实；新增测试检查冲突原因及原图被传入 A2。提示不保证纠偏：修复后的单帧模型仍解释为抬手并选择 STOP，宿主机耗时 3.48 s（不含容器网络），超过 3 s 时效。照片和结果见 `runs/human_actor_batch_fresh/`。第 2B 步和实际安全验证仍未通过。
