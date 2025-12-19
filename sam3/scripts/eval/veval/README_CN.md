# SA-Co/VEval 数据集

**SA-Co/VEval** 是一个评估数据集，包含 3 个领域，每个领域都有验证集（Val）和测试集（Test）。

## 领域介绍
* **SA-Co/VEval - SA-V**: 视频来自 [SA-V 数据集](https://ai.meta.com/datasets/segment-anything-video/)。
* **SA-Co/VEval - YT-Temporal-1B**: 视频来自 [YT-Temporal-1B](https://cove.thecvf.com/datasets/704)。
* **SA-Co/VEval - SmartGlasses**: 来自 [Smart Glasses](https://huggingface.co/datasets/facebook/SACo-VEval) 的第一视角视频。

## 环境配置
安装 SA-Co/VEval 所需的环境：
```bash
pip install -e ".[veval]"
```

## 下载与预处理
README 提供了详细的目录结构建议（`data/annotation` 和 `data/media`）。您可以直接从 Roboflow 下载处理好的数据，或者通过提供的脚本进行手动下载和帧提取。

### 视频下载特别说明
- **YT1B**: 需要 `cookies.txt` 文件来绕过 YouTube 下载限制。由于 YouTube 视频可能会被删除或更改（FPS/时长变化），可能存在帧偏移（Frame Shifting）问题，影响结果复现。

## 标注格式
格式类似于 [YTVIS](https://youtube-vos.org/dataset/vis/)，包含 `info`, `videos`, `annotations`, `categories`, `video_np_pairs` 五个主要字段。

## 离线评估
项目提供了专门的评估脚本 `saco_veval_eval.py` 和示例笔记本 `saco_veval_eval_example.ipynb`。支持评估单个数据集（`one` 模式）或全部子集（`all` 模式）。
