# CLIP 举手小标定（试验）

## 数据从哪来
- `images/sim_neg/`：Stage2 mesh 仿真站立帧（人工标：不是举手）
- `images/repo_pos|repo_neg/`：项目内合成测试图
- `images/gen/`：为补正负样本生成的走廊举手/站立图
- 曾尝试 HuggingFace `cj-mills/hagrid-sample-30k-384p`（HaGRID 派生，CC-BY-SA），当前 `datasets` 库解析报错，未能导入

## 相关开源（供后续手动下载）
- HaGRID：https://github.com/hukenovs/hagrid （`stop` 类很大）
- 中国交通手势 CTGD：https://github.com/pixmoving-moveit/traffic-gesture-recognition

## 怎么复现
```powershell
python build_clip_calibration_set.py --skip-hagrid
# 若已有 gen 图，保留 labels.csv 后：
python calibrate_clip_stop_gesture.py
```

## 免费图库集（用户标注）
- 源表：`free_stock/stop_gesture_labels.csv`
- 图片：`free_stock/images/01.jpg` … `42.jpg`（Pexels/Unsplash/Wikimedia）
- 监督 40 张（正 14 / 负 26）；`41/42` 为不确定挥手，未计入监督指标
- 报告：`free_stock/report.json`；合并集：`report_combined.json`

## 结论
- 仅免费图库：0.02–0.05 均可 F1=1.0（该域负样本很少误举手）
- 合并仿真假举手后：无门槛仍乱；**0.05** 仍是稳妥试验值
- **0.08** 开始漏检真举手
