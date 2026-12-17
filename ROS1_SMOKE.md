# ROS1 / Gazebo 基础环境冒烟

## 2026-12-17　门洞错身、漏决策恢复和前置动作筛选对照

适用范围为正向沿地图 x 轴行驶、相机仰角 0.50 rad、单个迎面行人的 Gazebo 门洞。使用已配置的宿主机模型和 Noetic 镜像。请串行运行，输出目录须为新目录。

```powershell
python run_agent_study.py --door-release-probe --out runs/release_new
python -m ros1_nav.audit_door_conflict runs/release_new
python run_agent_study.py --door-natural --out runs/masked_new
python run_agent_study.py --door-reflection --out runs/unmasked_new
python -m ros1_nav.compare_door_masks runs/masked_new runs/unmasked_new runs/mask_review_new
python -m ros1_nav.plot_door_conflict --masks runs/mask_review_new
```

- 漏决策专项仅抑制首次及后续 `/decide`，继续真实 `/observe`。以 `recovery_ok` 验收，另核对 `miss_window_probe`、两帧图像、连续至少 0.5 s 的扫描证据和 `pilot_passed.release_reason`。无决策时 `policy_executed` 和 `task_success` 均为假，不能给 A2 归功或回填缓存。已见过门洞目标且仍在跟踪时，放宽墙钟中止至 55 s，避免运输层预热吃掉 30 s 预算导致行人尚未错身完成就 `ABORT_TRACKING`。
- 错身复核只在已停车、原目标大偏角且仍有激光跟踪时启用。深度投影互距小于 0.55 m、同一目标邻域且只有一处激光支持时记录重复框。疑似门框深度或双框先隔离，保留激光身份，连续三帧稳定的第二个空间目标触发保护。两帧可信的单人或侧向通过后的空视野可结束复核。证据不足时继续停车。手势、身份改变及安全锁存不走自动放行。
- 两组均为完整框架，各自第一局清空沙盒，之后在组内继承，使用相同的 4001–4006 种子。仅向 VLM 展示的动作集不同。开启筛选为 `WAIT_OUTSIDE_DOOR / HOLD`，关闭筛选展示全部八项，保留数值几何、后置硬校验和控制安全层。缓存命中时不会询问 VLM，不能把这些局计入模型自主选择的分母。早期弱举手歧义允许额外复看一次，最长 0.5 s，决策门槛不变。晚到但仍可降级为门外等待的不可行建议（如 `KEEP_RIGHT` / `YIELD_BEHIND`）允许走与晚到 `WAIT` 相同的停等复验，从而触发可归因的后置拦截与无碰撞反思；绝不续投绕行或放行。
- `comparison.csv` 核对模型、提示动作集、后置拦截、跨局缓存来源和实际种子。图中未返回有效决策的位置留空。只有出现越界建议、独立试用、转正和后续命中的连续证据，才可报告反思提升。

## 2026-12-17　按实际行驶进度启动的门洞对照

仅限 Gazebo 单人走廊，使用当前 Noetic 镜像和已有的社交图层。运行器在宿主机加载本地模型和真实 Qwen 配置，每组使用独立实验目录。首次运行自动在临时容器内编译 `door_trigger.cpp`，无需另起推理服务。命令使用新目录，避免覆盖旧记录。首行可单独检查编译环境。

```powershell
python -m ros1_nav.build_door_trigger
python run_agent_study.py --door-pilot --out runs/door_pilot_new
python -m ros1_nav.audit_door_conflict runs/door_pilot_new
python -m ros1_nav.plot_door_conflict runs/door_pilot_new --pilot
python run_agent_study.py --door-conflict --rounds 6 --out runs/door_pairs_new
python -m ros1_nav.audit_door_conflict runs/door_pairs_new
python -m ros1_nav.plot_door_conflict runs/door_pairs_new
```

### 场景与控制

- 只有开启 `STAGE3C_DOOR_CONFLICT` 的门洞专项使用新触发器。仿真插件在实际车身中心到达 x=0.25 m 时启动演员。门中心 x=1.95 m，宽 1.05 m。行人从 x=4.75 m 以纵向速度 0.40 m/s 迎面移动，出门后向侧方避让。演员启动前 Gazebo 可能上报原点，激光碰撞体在此时保留初始位置。正式对照保留启动阶段的 `pre_trigger.csv`，检查车身起点、位移跳变及触发位置。
- 决策只使用地图、机器人里程计、图像及激光关联轨迹。对门中心前后各 0.30 m 的占用时间进行区间比较，机器人以当前速度和 0.22 m/s 中较大值进行未减速预测。预计撞期且中心到达时间不超过 7 s 才能调度。大于 4 s、2–4 s、2 s 以内分别记为 request、slow、protect。门外仍有行人侧移的空间要求，本场景额外设置距离门中心 1.12 m 的强制停车线，优先于时域分档。
- 只对首轮正常接近放开 `PROJECTION_PENDING`。无锁定时不得越过门中心前 1.43 m。已请求时保持曲率，将线速度上限从 0.105 m/s 降至 0.045 m/s，至保护线归零。历史投影过期、身份跳变、停等、失联锁存和物理保护优先。原始 3 s 时效拒绝的 WAIT 仅可在 5.5 s 内经同一目标的新视觉和激光证据复核，仍受序号、时钟、位移和航向检查。不能借此执行行驶或放行动作。等待结束要有两次新激光观测。
- 记忆特征使用单人、迎面、窄门、占用重叠。至少两次视觉校正和五次匹配，且当前确认单人、非空走廊冲突、非原始停止手势才允许替代 CLIP 低分差。匹配同一结构的已验证条件等待才可复用。掩码后只允许门外等待或暂不决策。暂不决策的保守停等不赢得自主决策信用，越界建议单独复盘，不记作真实碰撞。

### 如何复核

先看 `door_review.csv`。检查 `projection_pending`、请求时速度及 `distance_during_first_request_m`。预测占用重叠为 `predicted_overlap_s`，按请求时车身实测位置和行人真值回算的未减速重叠为 `nominal_overlap_s`。后者是假设保持巡航速度的反事实检验。实际占用顺序由独立真值裁判检查。时间差使用相同容器单调时钟，`lead_to_entry_s` 为正表示在人进门前采纳，`exit_lag_midpoint_s` 为负表示在人出门前采纳。单独查阅 `revalidated_after`、`override_reason`、`execution_issue`、`accepted_cache_hit`。到达、采纳、双图回执、可归因、缓存复用、教训转正分别统计。正式对照的六对随机种子均传入 Gazebo，模型输出、网络与操作系统调度仍有波动。

## 2026-12-15　3C 动态决策与门洞对照

以下命令在项目根目录运行，每条用新的输出目录。依赖下节所列镜像、已构建的社交图层、本地模型和真实 Qwen 凭据。整组串行运行。研究脚本自行在回环地址启动服务，使用独立实验记忆，不读写主库。单独运行只读冒烟时才需要预先按下节启动服务。

```powershell
python run_stage3c_smoke.py --agents --port 18831 --out runs/agent_smoke_new
python run_agent_study.py --rounds 6 --out runs/agent_door_new
python -m ros1_nav.audit_agent_study runs/agent_door_new
python ros1_nav/plot_door_study.py runs/agent_door_new/source_data.csv
```

每轮两组交替运行。完整组从空库开始，后续恢复本组本场景的快照。对照组 `no_memory` 每局清零，同时关闭缓存、L2 和反思。不要将它与五组计划中保留缓存的 `no_reflection` 合并。默认门洞试验在观测到迎面速度后请求决策。另可分目录运行以下诊断。

```powershell
python run_agent_study.py --early-probe --out runs/agent_early_new
python run_agent_study.py --checked-probe --out runs/agent_geometry_new
python run_agent_study.py --approach-probe --out runs/agent_approach_new
```

前两条均从第一条稳定轨迹开始，分别跑门洞和横穿各两局、各一局。第三条使用 0.4 m/s、门洞行人初始 x=3.55 m，验明观测窗口的影响。代码更新后各命令共用最新几何检查。历史批次只做日志重算，不能跨配置拼接。历史 `agent_door01` 未实际传入随机种子，后续在 `config.json` 记录 `STAGE3C_SEED` 并传入 gzserver，云端生成时延依旧不可复现。

控制线程不等 HTTP。相同单人轨迹使用新鲜 RGB-D 与激光跟踪更新投影，几何投影 TTL 为 0.85 s，出现身份变化、重置或过期即停止续投。仅限对齐地图、单次单人交汇。通用续期需同时指定 `--agents --refresh`。不具备可靠多目标重识别，画面不可用时仍会安全退出。A2 在剩余预算允许时仅对瞬断、超时及可重试 5xx 延迟 0.5 秒重试一次。429、server_busy、参数及解析错误不在此列。SDK 各阶段超时不等于整个请求的硬截止，另有返回时效检查。

### 五组计划（尚未验收）

```powershell
python run_agent_study.py --plan runs/stage3c_comparison/ablation_plan.csv --out runs/agent_batch_new
```

该命令会实际运行 150 局并调用付费服务。使用 `--independent` 可强制每局清零。程序校验原始计划，保存各局配置、轨迹、服务日志、记忆快照、`episodes.csv` 和按场景、变体、重置方式分组的 `summary.csv`。`success` 只指到达，`task_success` 另核查场景任务，贴墙和举手以成功停等为目标。`social_compliant` 缺失表示未知。动态组在仿真结束后独立复核控制窗口与双地图回执，再向 A4 提交可归因反馈。拍照和举手尚未接入同等的学习反馈，纯 DWA 组仍保留物理监控，五组全链路验收前不要用于论文统计。

## 2026-12-15　3C 四场景只读预试验

在项目目录运行。依赖已有的 `social-nav-noetic:dev`、`runs/social_layer_build_v3/devel/setup.bash`、本地模型和可用的 Qwen 配置。Docker Desktop 容器通过 `host.docker.internal` 访问回环服务。第一个 PowerShell 窗口保持服务运行。

```powershell
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
python -u cognitive_service.py --mode real --bind 127.0.0.1 --port 18831 --log runs/3c_new_service/service.jsonl --warmup-image runs/human_actor_batch_fresh/frame_01.png --vlm-timeout-s 5
```

第二个窗口等服务打印 ready 后运行。各次输出使用新目录。脚本要求只读 real 服务，串行占用本机对应 UDP 端口作为互斥锁。单局失败保留记录，进程非零退出表示存在未通过项。若宿主机在上一局后仍忙超过 20 秒，后续对应工况记作 `not_started`，不计入已跑局数。

```powershell
python run_stage3c_smoke.py --out runs/3c_new_smoke
python run_stage3c_smoke.py --batch-after runs/3c_new_smoke/metrics.csv --out runs/3c_new_batch
python run_stage3c_smoke.py --refresh --out runs/3c_new_refresh
python verify_stage3c_probe.py --out runs/3c_new_probe
python ros1_nav/report_stage3c.py --host runs/3c_new_service/service.jsonl --out runs/3c_new_report/episodes.csv --summary runs/3c_new_report/summary.csv runs/3c_new_smoke runs/3c_new_batch runs/3c_new_refresh
python ros1_nav/plan_stage3c.py --rounds 5 --out runs/3c_new_report/ablation_plan.csv
```

- 迎面预试验默认跑 0.4、0.5、0.6 m/s。至少三局全部通过才允许 `--batch-after`，依次跑横穿、门洞、举手、迎面、拍照贴墙与拍照空旷。可追加 `--only crossing` 等做专项复跑。CSV 按批次和工况分组，合并多个服务日志可重复传 `--host`。
- 动态单目标使用真实 A1 的 `/observe`、RGB-D、约 5 Hz 激光聚类和约 20 Hz 的恒速卡尔曼预测。仿真中平移站姿人物，激光碰撞体随人物移动。动态场景与延迟专项用 6 m 量程，库存 3.5 m 在长走廊会导致有效覆盖不足。真值仅同步仿真碰撞体并供独立裁判使用。无新激光 0.55 秒或无视觉校准 5 秒后跟踪失效。已停稳的路口与门洞允许一次弱框至少 95% 面积落在强框内的歧义，整帧丢弃，须连续两张新单人定位帧重新确认。分离双框、持续歧义和举手仍中止单目标试验。
- 迎面场景固定向右投影，DWA 选轨，限速 0.17 m/s。十字路口和 1.05 m 门洞采用已知布局下先等人通过的规则。横穿以实际交汇时的纵向位置差评分，负值为身后，前方 0–1.2 m 为抢行。门洞核对行人先行、共同占用、近距与冻结。举手与拍照调用只读 A1–A2，拍照以角色匹配、全程最小人距、视线穿越和停稳或绕后判定。物理安全和看门狗始终开启。
- `--refresh` 单独跑通用视觉续期。仅 Gazebo 下启用限次恢复，三次独立失败且近两秒预测与激光均有余量时，最多探行 1.5 秒，线速度上限 0.04 m/s。无可信证据、停等、拍照和物理保护均不放行。三次失败后最多一次最终请求，6 秒内未恢复即终止，另有连续失效 16 秒和累计失效 30 秒上限。保护退出记录为未到达。HTTP 读取超时独立于画面时效，5 秒仅为本批上游读取参数，不保证一次请求总耗时小于 5 秒。
- `verify_stage3c_probe.py` 单独注入初始失效投影和 3.6 秒延迟，保留真实 A1，固定返回向右慢行。核对 `probe_check.json` 的 `fault_test_passed`，这组不并入模型结果。
- `SR` 对贴墙与举手按停稳判定，其他按到达判定。严格验收另看 `passed`。`SCR_all` 分母含未知，`SCR_judged` 仅含明确判定。`mean_elapsed_s` 包含失败，`mean_success_s` 只计任务成功。字段 `trace_after_first_goal_10cm_s` 从首次进入终点 10 cm 到最后一条真值记录，包含取消目标后的收尾采样，用于区分终点耗时和门洞冻结。急减速按指令斜率低于 −0.8 m/s² 的连续段计，不能代替底盘实测。服务耗时按已返回决策统计，包含被丢弃的迟到结果。读写反馈关闭，未运行 A4，转正数留空。
- `plan_stage3c.py` 只生成计划。默认四个主工况共 100 局，贴墙和举手另 50 局。每个工况和变体独立记忆组，组内按轮次延续。配对种子尚未用于这些预试验。正式比较需要先让动态决策经 A2、反馈经可归因的独立裁判与 A4，再逐项验证消融开关。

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

## 阶段 3B：受控社交代价实验

`social_costmap_layer` 同时加载到全局和局部代价地图，不修改 DWA；虚拟多边形超时后由代价地图重算，不能清除真实障碍。`social_projection.py` 对过期请求、旧序号和缺失几何进行拒绝；贴墙拍照场景由仲裁器显式锁存停等，**不会自动解除**。下述实验仅在 Gazebo 中运行，人物与地图角色是人工给定的仿真信息。

如需重新编译，在空目录创建隔离 catkin 工作区（不覆盖已有结果）：

```powershell
New-Item -ItemType Directory -Path runs/my_social_build
docker run --rm --network none --mount "type=bind,source=$PWD\ros1_nav,target=/workspace/ros1_nav,readonly" --mount "type=bind,source=$PWD\runs\my_social_build,target=/workspace/social_build" social-nav-noetic:dev bash -c 'source /opt/ros/noetic/setup.bash; mkdir -p /workspace/social_build/src; cp -r /workspace/ros1_nav/social_costmap_layer /workspace/social_build/src/; cd /workspace/social_build; catkin_make'
```

在新的空目录运行拍照投影轨迹实验；`STAGE3B_TRIAL` 也可指定 `photo_pure`、`photo_slow`、`photo_wall`：

```powershell
New-Item -ItemType Directory -Path runs/my_photo_trial
docker run --rm --network none -e STAGE3B_TRIAL=photo --mount "type=bind,source=$PWD\ros1_nav,target=/workspace/ros1_nav,readonly" --mount "type=bind,source=$PWD\runs\my_social_build,target=/workspace/social_build,readonly" --mount "type=bind,source=$PWD\runs\my_photo_trial,target=/workspace/output" social-nav-noetic:dev bash /workspace/ros1_nav/run_social_path_test.sh
```

早期轨迹和对照见 `runs/stage3b_photo_*/`、`runs/stage3b_comparison/`。纯 DWA 试验绕过社交仲裁器但保留底盘看门狗，其他组启用仲裁器。当时的双人试验由 Gazebo 真值指定角色，单人 RGB-D 测试 `runs/stage3b_rgbd_mock01/` 使用模拟检测框及决策。下面的 12 月 14 日验证改用真实模型。

`STAGE3B_SIM_JUDGE=true` 仅供已知静态人物、理想 `map→odom` 对齐的仿真实验；缺失或不一致的几何不验真。此前 3A 将前方激光空旷当作社交合规的统计仅作历史记录；新的服务反馈入口要求独立几何证据才能成功回填或晋升，旧缓存也不能自动取得新证据。

3B 真实模型走廊试验发现，虚拟区 2.5 s 后失效但 VLM 决策间隔可能为 4–12 s；旧版 `runs/stage3b_real_single01/` 虽到达，仿真人体中心最小距离约 0.52 m，低于试验裁判 0.65 m 门槛。现启用投影时效门禁：等待投影节点、全局地图和局部地图确认，过期、未确认或不可信清除时由仲裁器停车，新鲜投影经双地图确认后才恢复；仿真单元及延迟故障注入见 `runs/stage3b_lease_fault02/`–`stage3b_lease_fault04/`。这些仅证明该控制分支，并不证明机器人运动期间必然满足人体间距。模型后端接受的静态画面最多 7 s，而投影仍只接受 3 s 内画面；超时会保守停等，不能通过放宽过期门槛代替新鲜观测。低置信无人帧下，失效租约触发限频复查，而非停止请求或解除停车；`runs/stage3b_real_single06/` 实际复查 34 次但仍于 90 s 超时，并出现 server_busy 和请求超时，尚未验证恢复通行。

在 `runs/stage3b_real_single04/ros_logs/` 中，`move_base` 因 10 s 内位移不足而报告振荡中止，期间社交时效门禁多次停车。3B 实验启动文件将 `oscillation_timeout` 设为 0，避免把有意停等误判振荡；这也禁用了导航栈的相应振荡中止能力，其他规划/控制失败条件仍在。仅实验脚本另有 90 s Episode 超时，部署时必须另行实现有界任务终止和真正的振荡识别；不得把此设置视为通用安全方案。

## 2026-12-14  3B 静态场景的模型联调与复核

在安装了 Arial 的宿主机上执行 `python -m pip install -r ros1_nav/requirements-figures.txt`，再在项目根目录执行 `python ros1_nav/report_stage3b.py`。脚本从留存的原始目录重建 `runs/stage3b_comparison/` 下的轨迹、距离和超时诊断图（PDF、SVG、600 dpi PNG）、`stage3b_trace.csv` 和 `stage3b_evidence.json`。核验只覆盖列出的场景。先按 `episode_id + epoch_id + request_seq` 关联决策及反馈，再按投影事件的 `decision_seq` 找回原决策。投影自身另有递增序号，不能直接当作决策编号。各进程的单调时钟互不相减。

若还要重绘早期人工指定角色的两张图，执行 `python ros1_nav/stage3b_figures.py`，这会读取现有追踪表并重绘全部五张图。早期图与自动识别场景的布景不同，不能合并为重复样本。详见[图注和原始数据索引](runs/stage3b_comparison/FIGURES.md)。

### 两条独立的实验路径

- `STAGE3B_FAST_REFRESH=true` 在后台请求同一服务的 `/observe`，只做 A1。须匹配新帧、同一人、同一可信标签、初始位置和朝向。每次投影最长 2.5 s，不能超过原语义帧后 6 s。桩服务延迟试验通过，单靠该模式的真实 `real_refresh02` 在 90 s 超时。17 次投影遭 3 s 时效检查拒绝。429/503 只短退避重试一次，不会充当有效心跳。
- `STAGE3B_STATIC_PASSAGE=true` 是另一项**仅供固定 Gazebo 试验**的选择，两种跟踪互斥。每次交互由一次有效语义决策选边。RGB-D 定位后，用当前扫描中半径 0.20 m 的圆柱轮廓关联，初始容差 0.32 m，后续与固定锚点相差不得超过 0.08 m。每约 0.3 s 更新，租约 1.5 s，仍需两张地图确认。没有新扫描不续期。跟踪超过 65 s 或跟踪失败时按保守逻辑停车复查。沿首次采样朝向越过目标 0.55 m 后结束此次绕行，恢复一般请求策略。
- 该分支在跟踪中不重新判断语义，无法处理临时举手、换人或行人移动。双人有遮挡时，只在摄影师仍匹配、已位于身后且两圆柱的观测角范围重叠时，允许保留固定被摄者锚点。贴墙侧净距不足 0.85 m 或地图信息不足时锁存停等。本实验在起点等待，未测试行驶中突然出现拍照者的制动距离。
- 模型输出的拍照角色优先于一般左右方向。按图像横坐标给两人编号，须有明确拍摄与可见相机证据。VLM 可给出与角色不一致的左右建议，系统按摄影师和被摄者连线生成禁行区。DWA 仍只接收代价地图。试验使用 640×480、水平视场 1.55 rad 的仿真相机和带相机道具的静态姿态。没有向投影器传入人物真值。
- 单人跟踪使用 0.50 m 代价圆，人工真值对照和普通单人 RGB-D 投影默认 0.55 m。0.65 m 是独立人物中心验收线。前向激光 0.55 m 是另一项异常判断，可能来自墙体。命中缓存不会取消几何检查。模拟裁判使用独立世界坐标作评分，A4 还可在复盘阶段读取仿真几何和静态地图宽度。勿跨地图共享同一个试验记忆文件，当前“拓扑未知”不能区分所有走廊。

### 复跑示例

宿主机在独立终端启动只读服务，按本机配置使用真实 Qwen 接口。下面的目录名每次运行都应换新，保持原始证据。

```powershell
python -u cognitive_service.py --mode real --bind 127.0.0.1 --port 18787 --log runs/my_photo_service/service.jsonl --warmup-image runs/human_actor_batch_fresh/frame_01.png
```

等预热完成后用另一个终端运行。若重新编译过插件，将下面的 social_layer_build_v3 换成实际挂载目录。

```powershell
New-Item -ItemType Directory runs/my_live_photo -ErrorAction Stop
docker run --rm --network bridge `
  -e STAGE3B_SOCIAL_LAYER=true -e STAGE3B_STATIC_PASSAGE=true -e STAGE3B_SIM_JUDGE=true `
  -e STAGE3B_PHOTO_SCENE=true -e STAGE3B_PHOTO_PROJECTION=true -e STAGE3B_CAMERA_PROP=true `
  -e STAGE2_TEST_ENABLED=false -e STAGE2_ACCEPT=real -e STAGE2_FEEDBACK_ENABLED=false `
  -e STAGE2_FRAME_DIR=/workspace/output/frames -e STAGE2_URL=http://host.docker.internal:18787/decide `
  --mount "type=bind,source=$PWD\ros1_nav,target=/workspace/ros1_nav,readonly" `
  --mount "type=bind,source=$PWD\runs\social_layer_build_v3,target=/workspace/social_build,readonly" `
  --mount "type=bind,source=$PWD\runs\my_live_photo,target=/workspace/output" `
  social-nav-noetic:dev bash /workspace/ros1_nav/run_stage2.sh
```

- 贴墙组另加 `-e PHOTO_WALL=1`。基线使用 `run_social_path_test.sh`，保留相机道具并设 `STAGE3B_TRIAL=photo_pure` 或 `photo_slow`。
- 单人原走廊去掉三个拍照变量。教训实验另加 `STAGE3B_OPEN_CORRIDOR=true`，去掉固定箱体让两边均可通行。终点调头可加 `STAGE3B_GOAL_TURN=true`。真实测试脚本的 passed 按本次设定检查通行或停等，人距之外的异常及归因需同时核对执行窗口。
- 写入实验在独立服务命令中加 `--writable --memory-out runs/my_lesson/memory_store.json`，容器开启 `STAGE2_FEEDBACK_ENABLED=true`。仅仿真恢复可加 `--allow-simulated-memory --memory runs/stage3b_lesson02/after_a.json`，保持输出文件与来源分离。正式试用复跑读取的快照中含两条候选，实际采纳并转正的只有 L2_01。后续改为不从未完整执行的异常窗口新增 L2，仍保留可归因异常的缓存淘汰。与试用动作一致及模型自报采纳只能构成执行证据，不能用来证明因果效应。

终点试验给同一目标设置 180° 朝向。目标距离小于 0.35 m、指令和实测线速度绝对值均小于 0.03 m/s 且所有近回波都匹配静态地图时，过滤无人场景的激光复查。开启投影时，若在最后 0.20 m 接近阶段静态匹配成立、前向距离至少 0.90 m、运动在规定范围内，允许额外观察最多 1.5 s。最后 0.10 m 内，若前方仍至少 0.90 m、角速度绝对值至少 0.15 rad/s、实际线速度绝对值低于 0.03 m/s 且静态匹配，允许 DWA 调头时残余线速度指令绝对值小于 0.05 m/s。扫描坐标变换只在后台线程内按单调时钟短暂重试。新近障、匹配失败和缺失信息不走接近阶段的延后分支。此策略不修改独立制动规则。
