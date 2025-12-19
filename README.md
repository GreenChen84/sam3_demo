# SAM 3 Demo (Segment Anything Model 3 演示项目)

这是一个基于 Meta 推出的 **SAM 3 (Segment Anything Model 3)** 的本地演示项目。SAM 3 是一个统一的基础模型，支持图像和视频中的可交互分割。它可以通过文本提示或视觉提示（点、框、掩码）来检测、分割和跟踪物体。

本项目包含一个 FastAPI 后端和简单的 HTML/JS 前端，方便用户快速体验 SAM 3 的强大功能。

## 功能特点
* **文本驱动分割**：输入文字（支持中文，自动翻译成英文）即可分割图像中的对应物体。
* **高性能**：集成 SAM 3 核心模型，支持多种开放词汇概念。
* **本地化部署**：支持在本地 GPU 环境中运行。

## 项目结构
* `app.py`: 基于 FastAPI 的后端服务，负责模型推理和图像处理。
* `index.html`: 前端界面。
* `sam3/`: SAM 3 的核心源码库。
* `sam3.pt`: SAM 3 模型权重（需自行准备或下载）。

## 环境准备

### 前提条件
* Python 3.12+
* PyTorch 2.7+ (支持 CUDA)
* NVIDIA GPU (建议 12GB+ 显存)

### 安装步骤
1. **安装核心依赖**:
   ```bash
   cd sam3
   pip install -e .
   ```

2. **安装演示所需依赖**:
   ```bash
   pip install fastapi uvicorn pillow numpy opencv-python deep-translator
   ```

3. **模型权重**:
   确保 `sam3.pt` 文件位于项目根目录下。如果尚无权重文件，请访问 [SAM 3 Hugging Face](https://huggingface.co/facebook/sam3) 获取授权并下载。

## 如何运行

1. 启动后端服务器：
   ```bash
   python app.py
   ```
2. 在浏览器中访问 `http://localhost:8000` 即可开始使用。

## 文档翻译 (Chinese Documentation)
项目中的原始文档已翻译为中文：
* [SAM 3 核心介绍 (README_CN.md)](sam3/README_CN.md)
* [模型训练指南 (README_TRAIN_CN.md)](sam3/README_TRAIN_CN.md)

## 致谢
感谢 Meta Superintelligence Labs 开源 SAM 3 项目。
本 Demo 仅供学术交流和学习使用。
