# SA-Co/Gold 基准测试

SA-Co/Gold 是一个用于图像中可提示概念分割 (Promptable Concept Segmentation, PCS) 的基准测试。该基准包含与文本标签（也称为名词短语，Noun Phrases, NPs）配对的图像，每张图像都详尽地标注了所有匹配该标签的物体实例掩码。SA-Co/Gold 包含 7 个子集，分别针对不同的标注领域：MetaCLIP 标注 NPs、SA-1B 标注 NPs、属性（Attributes）、拥挤场景（Crowded Scenes）、Wiki-Common1K、Wiki-餐饮（Wiki-Food/Drink）、Wiki-体育器材（Wiki-Sports Equipment）。图像最初来自 MetaCLIP 和 SA-1B 数据集。

<p align="center">
  <img src="../../../assets/saco_gold_annotation.png?" style="width:80%;" />
</p>

# 准备工作

## 下载标注文件
您可以从 [Hugging Face](https://huggingface.co/datasets/facebook/SACo-Gold) 或 [Roboflow](https://universe.roboflow.com/sa-co-gold) 下载 真值 (GT) 标注。

## 下载图像
评估数据集有两个图像来源：MetaCLIP 和 SA-1B。

1) **MetaCLIP 图像**：涉及 7 个子集中的 6 个，可从 [Roboflow](https://universe.roboflow.com/sa-co-gold/gold-metaclip-merged-a-release-test/) 下载。
2) **SA-1B 图像**：涉及 7 个子集中的 1 个（SA-1B 标注 NPs），可从 [Roboflow](https://universe.roboflow.com/sa-co-gold/gold-sa-1b-merged-a-release-test/) 或 [Meta 官网](https://ai.meta.com/datasets/segment-anything-downloads/) 下载。

# 使用方法

## 运行评估
SA-Co/Gold 的官方指标是 **cgF1**。

### 评估 SAM 3
我们提供了推理配置来复现 SAM 3 的评估结果。首先，请根据您下载图像和标注的路径编辑 [eval_base.yaml](https://github.com/facebookresearch/sam3/blob/main/sam3/train/configs/eval_base.yaml)。

可以在本地运行以下命令（以第一个子集为例）：
```bash
python sam3/train/train.py -c configs/gold_image_evals/sam3_gold_image_metaclip_nps.yaml --use-cluster 0 --num-gpus 1
```

# 数据格式
标注格式派生自 [COCO 格式](https://cocodataset.org/#format-data)。关键字段包括 `images`（包含 image-NP 对）、`annotations`（包含边界框和 RLE 格式的掩码）等。
