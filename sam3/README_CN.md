# SAM 3：带概念的任意模型分割 (Segment Anything with Concepts)

Meta 超级智能实验室 (Meta Superintelligence Labs)

[项目地址](https://ai.meta.com/sam3) | [论文](https://ai.meta.com/research/publications/sam-3-segment-anything-with-concepts/) | [在线演示](https://segment-anything.com/) | [博客](https://ai.meta.com/blog/segment-anything-model-3/)

![SAM 3 架构](assets/model_diagram.png?raw=true) 

SAM 3 是一个统一的基础模型，用于图像和视频中的可交互式分割。它可以利用文本提示或视觉提示（如点、框、掩码）来检测、分割和跟踪物体。与其前作 [SAM 2](https://github.com/facebookresearch/sam2) 相比，SAM 3 引入了对简短短语或示例指定的**开放词汇概念**进行详尽分割的能力。与以往的工作不同，SAM 3 可以处理规模庞大的开放词汇提示。在我们新的 [SA-CO 基准测试](https://github.com/facebookresearch/sam3?tab=readme-ov-file#sa-co-dataset)（包含 27 万个唯一概念，是现有基准的 50 倍以上）上，它达到了人类表现的 75-80%。

这一突破源于一种创新的数据引擎，该引擎自动标注了超过 400 万个唯一概念，创建了迄今为止规模最大、质量最高的开放词汇分割数据集。此外，SAM 3 引入了一种新的模型架构，包含一个 **Presence Token**，增强了对含义相近的文本提示（例如，“白衣球员”与“红衣球员”）的辨别能力，以及一种解耦的检测器-跟踪器设计，最大限度地减少了任务干扰并随着数据规模有效扩展。

<p align="center">
  <img src="assets/dog.gif" width=380 />
  <img src="assets/player.gif" width=380 />
</p>

## 安装

### 前提条件

- Python 3.12 或更高版本
- PyTorch 2.7 或更高版本
- 兼容 CUDA 12.6 或更高版本的 GPU

1. **创建一个新的 Conda 环境：**

```bash
conda create -n sam3 python=3.12
conda deactivate
conda activate sam3
```

2. **安装带 CUDA 支持的 PyTorch：**

```bash
pip install torch==2.7.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

3. **克隆仓库并安装：**

```bash
git clone https://github.com/facebookresearch/sam3.git
cd sam3
pip install -e .
```

4. **安装额外的示例笔记或开发依赖：**

```bash
# 用于运行示例笔记本
pip install -e ".[notebooks]"

# 用于开发和训练
pip install -e ".[train,dev]"
```

## 快速上手

⚠️ 在使用 SAM 3 之前，请在 SAM 3 [Hugging Face 仓库](https://huggingface.co/facebook/sam3)申请访问权限。通过后，需要进行身份验证才能下载权重。您可以运行以下[步骤] (https://huggingface.co/docs/huggingface_hub/en/quick-start#authentication)（例如，在生成访问令牌后运行 `hf auth login`）。

### 基本用法

```python
import torch
#################################### 图像处理 ####################################
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
# 加载模型
model = build_sam3_image_model()
processor = Sam3Processor(model)
# 加载图像
image = Image.open("<图像路径.jpg>")
inference_state = processor.set_image(image)
# 使用文本提示模型
output = processor.set_text_prompt(state=inference_state, prompt="<你的文本提示>")

# 获取掩码、边界框和评分
masks, boxes, scores = output["masks"], output["boxes"], output["scores"]

#################################### 视频处理 ####################################

from sam3.model_builder import build_sam3_video_predictor

video_predictor = build_sam3_video_predictor()
video_path = "<视频路径>" # JPEG 文件夹或 MP4 视频文件
# 开始会话
response = video_predictor.handle_request(
    request=dict(
        type="start_session",
        resource_path=video_path,
    )
)
response = video_predictor.handle_request(
    request=dict(
        type="add_prompt",
        session_id=response["session_id"],
        frame_index=0, # 任意帧索引
        text="<你的文本提示>",
    )
)
output = response["outputs"]
```

## 示例

`examples` 目录包含演示如何使用各种提示方式调用 SAM 3 的笔记本：

- [`sam3_image_predictor_example.ipynb`](examples/sam3_image_predictor_example.ipynb)
  ：演示如何在图像上使用文本和视觉边界框提示。
- [`sam3_video_predictor_example.ipynb`](examples/sam3_video_predictor_example.ipynb)
  ：演示如何在视频上使用文本提示，并通过点进行交互式微调。
- [`sam3_image_batched_inference.ipynb`](examples/sam3_image_batched_inference.ipynb)
  ：演示如何在图像上进行批量推理。
- [`sam3_agent.ipynb`](examples/sam3_agent.ipynb)：演示如何使用 SAM 3 Agent 在图像上分割复杂的文本提示。
- [`saco_gold_silver_vis_example.ipynb`](examples/saco_gold_silver_vis_example.ipynb)
  ：展示一些 SA-Co 图像评估集的示例。
- [`saco_veval_vis_example.ipynb`](examples/saco_veval_vis_example.ipynb) ：
  展示一些 SA-Co 视频评估集的示例。

示例目录中还有其他笔记本，演示如何将 SAM 3 用于图像和视频中的交互式实例分割（SAM 1/2 任务）、作为 MLLM 的工具，以及如何在 SA-Co 数据集上运行评估。

运行 Jupyter 笔记本：

```bash
# 确保已安装笔记本依赖
pip install -e ".[notebooks]"

# 启动 Jupyter 笔记本
jupyter notebook examples/sam3_image_predictor_example.ipynb
```

## 模型

SAM 3 由共享视觉编码器的检测器和跟踪器组成。它拥有 8.48 亿个参数。检测器是基于 DETR 的模型，以文本、几何和图像样本为条件。跟踪器继承了 SAM 2 的 Transformer 编码器-解码器架构，支持视频分割和交互式微调。

## 开发

设置开发环境：

```bash
pip install -e ".[dev,train]"
```

代码格式化：

```bash
ufmt format .
```

## 贡献

请参阅 [贡献指南](CONTRIBUTING.md) 和 [行为准则](CODE_OF_CONDUCT.md)。

## 许可

本项目采用 SAM 许可证 - 详情请参阅 [LICENSE](LICENSE) 文件。

## 引用 SAM 3

如果您在研究中使用 SAM 3 或 SA-Co 数据集，请使用以下 BibTeX 条目。

```bibtex
@misc{carion2025sam3segmentconcepts,
      title={SAM 3: Segment Anything with Concepts},
      author={Nicolas Carion and Laura Gustafson and Yuan-Ting Hu and Shoubhik Debnath and Ronghang Hu and Didac Suris and Chaitanya Ryali and Kalyan Vasudev Alwala and Haitham Khedr and Andrew Huang and Jie Lei and Tengyu Ma and Baishan Guo and Arpit Kalla and Markus Marks and Joseph Greer and Meng Wang and Peize Sun and Roman Rädle and Triantafyllos Afouras and Effrosyni Mavroudi and Katherine Xu and Tsung-Han Wu and Yu Zhou and Liliane Momeni and Rishi Hazra and Shuangrui Ding and Sagar Vaze and Francois Porcher and Feng Li and Siyuan Li and Aishwarya Kamath and Ho Kei Cheng and Piotr Dollár and Nikhila Ravi and Kate Saenko and Pengchuan Zhang and Christoph Feichtenhofer},
      year={2025},
      eprint={2511.16719},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2511.16719},
}
```
