# 3C 仿真预试验数据

所有相对路径从项目根目录执行。保留原始批次与复跑，按 `batch` 分层。每次启动场景使用新目录。测试记录对应多版代码和服务配置，不能汇总成论文的独立同分布样本。

| 文件 | 内容 |
|---|---|
| [episodes.csv](episodes.csv) | 每个已启动的预试验一行。按 `folder` 定位 `runs/` 下的配置、原始日志、世界轨迹和判定结果 |
| [summary.csv](summary.csv) | 分批、分场景汇总。任务成功、严格通过、已知社交合规三种口径分列 |
| [box_replay.csv](box_replay.csv) | 已停稳的两组历史歧义帧，离线重放检测门禁。正常返回代表允许继续跟踪，未实测移动 |
| [延迟注入](../stage3c_probe03/probe_check.json) | 真实感知和人为延迟语义，保护通过与导航到达分别记录 |
| [ablation_plan.csv](ablation_plan.csv) | 计划分配，全部为 planned，无测量值 |
| [unittest.log](unittest.log) | 本地单元与集成回归测试 |

## 样本范围

- `smoke01` 为固定三档速度迎面试验。`batch01` 至 `batch04` 为串行六工况计划。第二批只有五局真正启动。首批另一个调试进程与迎面和贴墙试验共用推理服务，存在负载干扰。
- `replay01` 是首批失败项的专项复跑。`replay02` 与 `replay03` 是横穿专项。`replay04` 是第四批贴墙专项。复跑不会修改原批次判定。
- `refresh02`、`refresh03` 为真实通用续期专项，记录保护退出。更早的开发调试、桩服务故障注入、离线门禁回放与消融计划均不纳入逐局统计。
- `A1_KF_rule` 使用规则与视觉跟踪。拍照和举手使用只读模型服务。前两批服务采用 45 秒读取超时，后两批采用 5 秒并关闭 SDK 自动重试。模型耗时按完成请求计，包含被丢弃的迟到响应。采纳耗时仅统计收到有效响应的请求。无模型请求时缓存率留空。
- `task_success` 采用各工况目标。贴墙和举手最少停稳 3 秒，其他要求到达。严格通过还要求验收脚本通过。最小距离按仿真中心距，动态迎面取碰撞体和人物网格两种距离的较小值。碰撞体为跟随模型的简化轮廓。门洞判定针对 1.05 m 固定开口。详见 [复现实验说明](../../ROS1_SMOKE.md)。

## 重建报表

```powershell
python ros1_nav/report_stage3c.py --host runs/stage3c_service01/service.jsonl --host runs/stage3c_service02/service.jsonl --out runs/stage3c_comparison/episodes.csv --summary runs/stage3c_comparison/summary.csv runs/stage3c_smoke01 runs/stage3c_batch01 runs/stage3c_replay01 runs/stage3c_batch02 runs/stage3c_refresh02 runs/stage3c_refresh03 runs/stage3c_batch03 runs/stage3c_replay02 runs/stage3c_replay03 runs/stage3c_batch04 runs/stage3c_replay04
python ros1_nav/replay_stage3c.py --host runs/stage3c_service02/service.jsonl --out runs/stage3c_comparison/box_replay.csv runs/stage3c_batch03/ep01 runs/stage3c_replay02/ep01
```
