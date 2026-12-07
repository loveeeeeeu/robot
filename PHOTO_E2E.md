# 合成照片离线联调

`test_images/` 的 10 张图由内置 imagegen 生成，采用「手机随手拍、教学楼走廊/门口、自然光」提示，分别覆盖空旷/贴墙双人拍照、迎面行人、单人/多人门洞、举手、空走廊和交谈。它们是合成图，不是真实手机采集。图像没有深度或雷达信息，示例运行中的距离和 A3 遥测均为模拟输入。

安装：`python -m pip install -r requirements.txt`。首次运行会下载 BGE、YOLOv8n 和 OpenCLIP 的预训练权重。默认 CPU；如 PyTorch 支持 CUDA，可添加 `--device cuda`。

```powershell
python perception_a1.py test_images/07_stop_corridor.png
python smoke_qwen.py --image test_images/07_stop_corridor.png
python run_photo_e2e.py --output runs/vision_run
```

本机的系统环境变量曾覆盖项目 `.env` 中的新地址；如希望以项目文件为准，可用 `--env-prefer-file`。当前所用接口可调用 `qwen3-vl-plus`，但 `qwen-vl-plus` 返回 404。以下命令显式选择已验证的替代型号：

```powershell
python smoke_qwen.py --image test_images/07_stop_corridor.png --env-prefer-file --vision-model qwen3-vl-plus
python run_photo_e2e.py --env-prefer-file --vision-model qwen3-vl-plus --simulate-execution --simulate-anomaly --output runs/new_qwen3_run
```

`--simulate-anomaly` 在首帧注入模拟近距异常，使 A4 向视觉模型请求反思并写入 L2；不代表真实执行产生了异常。

图片冒烟与 E2E 均严格要求图片送入所选视觉模型（默认 `qwen-vl-plus`）：请求失败时退出并记录错误，绝不以文本或 Mock 冒充成功。配置见 `.env.example`；如果当前账号、地域或 API 端点不提供该模型，需配置有权限的端点和密钥后重试，密钥不要提交到仓库。输出目录必须是新的，以免覆盖旧结果。

为单独测试当前已有的纯文本 API 与 A3/A4 缓存循环：

```powershell
python run_photo_e2e.py --text-only --disable-confidence-gate --simulate-execution --output runs/text_simulated
```

这一模式没有发送图片给 Qwen，不属于多模态成功；模拟遥测只能演示数据流。每次运行导出 `decision_metrics.csv`、`memory_store.json`、`perception_results.json` 和 `run_report.json`。日志记录视觉模型、实际决策模型、图片/传感器/遥测来源及错误。模拟验真生成的缓存仅作测试，不得用于实机或与真实验真混合。

`perception_ms` 包括加载图片、预处理、YOLO、CLIP、组装快照和 GPU 同步，不含初始化、BGE 路由和 VLM；CSV 的 `routing_ms` 是独立计时，`total_ms` 是三者之和。第一帧通常包含模型预热，不能据此承诺稳定低延迟。CLIP 分数是对十条提示词的相对余弦相似度，不是可靠概率；单张 RGB 无法测距或可靠判断运动方向、人与墙的真实空间关系。需要用标注实拍和传感器数据验证，尤其是停止手势漏检。

缓存额外要求活动标签、检测人数和拓扑描述一致，阻止已观察到的部分跨类误命中；标签本身可能误判，此规则不能保证动作安全。`test_images/09_empty_corridor.png` 虽使用了空走廊提示词，生成结果中仍有一名行人，故提示词清单不能用作真实标签。

默认 `--prompt-mode ensemble` 每类使用三条英文提示，先分别归一化文本向量，取均值再归一化；可用 `--prompt-mode single` 做单提示对照。默认 `--min-clip-margin 0.02` 是**未经标定的试验值**，度量 Top-1 与 Top-2 的原始余弦相似度差，并非概率。分差低于阈值，或分差缺失、无效时，路由强制 MISS，并将原图送入严格视觉慢通道；不确定场景不会回填缓存，异常反思结果也不会按不确定标签写入 L2。图像缺失或视觉接口失败时不会降级为文本或 Mock 成功。

CSV 中 `clip_top1_label`、`clip_top1_score`、`clip_top2_label`、`clip_top2_score`、`clip_margin`、`clip_margin_threshold`、`confidence_gate` 和 `cache_gate_reason` 用于审计门控。可用 `--min-clip-margin 数值` 修改试验门槛；`--disable-confidence-gate` 仅用于消融和兼容纯文本测试。门控不能排除高分误判，也不能作为物理安全保障。

检测器冲突门控独立于分差门控，不能通过 `--disable-confidence-gate` 关闭：YOLO 检出至少 1 人但原始 CLIP 标签为“空走廊”，或 YOLO 未检出人但原始标签为“双人拍照”时，强制 Miss、保留原始分数、将冲突原因和原图发送给视觉模型，并禁止缓存和 L2 回填。YOLO 未检出人并不证明现场无人；触发只是说明两路结果不一致，不能自动判定哪一路正确。文本测试如遇此冲突会报错，不会丢弃原图冒充视觉成功。

延迟基准可使用 `python benchmark_a1.py --warmup 5 --frames 50 --output runs/my_a1_benchmark.json`。报告单独列出图片读取、YOLO 管线及其内部推理、CLIP 预处理、CLIP 图像编码及相似度计算和 A1 总耗时的 P50/P95/最大值；不包含初始化、BGE 路由或 VLM，且默认是重复使用合成图。基准无法自动保证其他进程或系统负载完全空闲。

后续使用实拍图时，可复制 `photo_labels_template.csv`，逐图填入图片路径、人工判定的活动、人数与备注。活动标签应来自 `perception_a1.py` 的 `LABELS`，无法判定或不属于这些类别的场景应标记为“未知”，不要强行套用标签。人工标注后再对照 `perception_results.json` 和 CSV，分别检查停止手势漏检、分类错误和被门控拦截的比例。15–20 张图只能作为初步核对，不能充分标定或证明泛化能力。

标定目前只基于两对手写描述符，所得阈值仅供联调；需使用成对标注的实际场景，分别统计误命中和漏命中，再选择阈值和安全过滤策略。本文档中“阶段 1–4”指项目阶段 1 的四个子任务，并不代表 ROS 仿真、论文实验或实机迁移已完成。
