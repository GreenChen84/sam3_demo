# SA-Co/Silver 基准测试

SA-Co/Silver 是一个用于图像中可提示概念分割 (PCS) 的基准测试。该基准包含与文本标签（名词短语，NPs）配对的图像，每张图像都详尽地标注了所有匹配标签的物体实例掩码。

SA-Co/Silver 包含 10 个子集，涵盖食品、艺术、机器人、驾驶等多个领域。与 SA-Co/Gold 不同，每个数据点只有一个真值（ground-truth），这意味着结果可能存在较大的方差。

## 包含的域：
- BDD100k (驾驶)
- DROID (机器人)
- Ego4D (第一视角视频)
- MyFoodRepo-273 (食品)
- GeoDE (地理多样性)
- iNaturalist-2017 (自然物种)
- National Gallery of Art (艺术品)
- SA-V (视频分割)
- YT-Temporal-1B (YouTube 视频)
- Fathomnet (海洋生物)

# 准备工作
## 下载标注文件
您可以从 [Hugging Face](https://huggingface.co/datasets/facebook/SACo-Silver) 或 [Roboflow](https://universe.roboflow.com/sa-co-silver) 下载标注。

## 下载图像和视频帧
对于不同的数据集（如 GeoDE, NGA, BDD100k 等），README 提供了详细的预处理脚本（如 `preprocess_silver_geode_bdd100k_food_rec.py`）和步骤。

# 使用方法
## 运行评估
SA-Co/Silver 的官方指标也是 **cgF1**。

### 评估 SAM 3
推理配置可以复现 SAM 3 的评估。请编辑 `eval_base.yaml` 并设置相应的路径。
运行示例（以 BDD100k 为例）：
```bash
python sam3/train/train.py -c configs/silver_image_evals/sam3_gold_image_bdd100k.yaml --use-cluster 0 --num-gpus 1
```

# 数据格式
与 Gold 类似，采用派生自 COCO 的格式。
