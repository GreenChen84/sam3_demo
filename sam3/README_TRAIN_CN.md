# 训练指南 (Training)

本仓库支持在多节点或本地环境中针对自定义数据集对 SAM 3 模型进行微调（Finetuning）。训练脚本位于 `sam3/train/train.py`，并使用 Hydra 进行配置管理，以处理复杂的训练设置。

## 安装

```bash
cd sam3
pip install -e ".[train]"
```

### 训练脚本用法

主要的训练脚本位于 `sam3/train/train.py`。

#### 基本用法

```bash
# 示例：在 Roboflow 数据集上训练
python sam3/train/train.py -c configs/roboflow_v100/roboflow_v100_full_ft_100_images.yaml
# 示例：在 ODinW13 数据集上训练
python sam3/train/train.py -c configs/odinw13/odinw_text_only_train.yaml
```

请参考 [`Roboflow 100-VL`](https://github.com/roboflow/rf100-vl/) 下载 roboflow 100-vl 数据集。参考 [`GLIP`](https://github.com/microsoft/GLIP) 下载 ODinW 数据集。数据文件夹应按如下结构组织，并在任务配置中填入您的 `roboflow_vl_100_root` 和 `odinw_data_root`。

```
roboflow_vl_100_root:
  13-lkc01
    train
    valid
    test
  2024-frc
  ...
odinw_data_root:
  AerialMaritimeDrone
    large
      train
      valid
      test
  ...
```

#### 命令行参数

训练脚本支持多个命令行参数：

```bash
python sam3/train/train.py \
    -c CONFIG_NAME \
    [--use-cluster 0|1] \
    [--partition PARTITION_NAME] \
    [--account ACCOUNT_NAME] \
    [--qos QOS_NAME] \
    [--num-gpus NUM_GPUS] \
    [--num-nodes NUM_NODES]
```

**参数说明：**
- `-c, --config`: **必填。** 配置文件路径（例如：`sam3/train/configs/roboflow_v100_full_ft_100_images.yaml`）
- `--use-cluster`: 是否在集群上启动（0：本地，1：集群）。默认使用配置中的设置。
- `--partition`: 集群运行的 SLURM 分区名称。
- `--account`: 集群运行的 SLURM 账户名称。
- `--qos`: SLURM QOS (Quality of Service) 设置。
- `--num-gpus`: 每个节点的 GPU 数量。默认使用配置中的设置。
- `--num-nodes`: 分布式训练的节点数量。默认使用配置中的设置。

#### 本地训练示例

```bash
# 单 GPU 训练
python sam3/train/train.py -c configs/roboflow_v100/roboflow_v100_full_ft_100_images.yaml --use-cluster 0 --num-gpus 1

# 单节点多 GPU 训练
python sam3/train/train.py -c configs/roboflow_v100/roboflow_v100_full_ft_100_images.yaml --use-cluster 0 --num-gpus 4
```

### 配置文件

训练配置存储在 `sam3/train/configs/`。配置文件使用 Hydra 的 YAML 格式，支持：

- **数据集配置**: 数据路径、变换（Transforms）和加载参数。
- **模型配置**: 架构设置、权重路径和模型参数。
- **训练配置**: 批次大小（Batch size）、学习率、优化设置。
- **启动配置**: 分布式训练和集群设置。
- **日志配置**: TensorBoard、实验跟踪和输出目录。

### 监控训练

训练脚本会自动设置日志并将输出保存到实验目录：

```bash
# 日志保存在配置中指定的 experiment_log_dir
experiment_log_dir/
├── config.yaml              # 原始配置
├── checkpoints/             # 模型检查点
├── tensorboard/             # TensorBoard 日志
└── logs/                    # 文本日志
```

您可以使用 TensorBoard 监控训练进度：

```bash
tensorboard --logdir /path/to/experiment_log_dir/tensorboard
```

### 评估脚本用法

通过类似的设置，设置 `trainer.mode = val` 时，运行以下命令可以进行评估（如在 RF100-VL 和 ODinW13 数据集上进行零样本评估）：

```bash
# 示例：在 Roboflow 数据集上评估
python sam3/train/train.py -c configs/roboflow_v100/roboflow_v100_eval.yaml
# 示例：在 ODinW13 数据集上评估
python sam3/train/train.py -c configs/odinw13/odinw_text_only.yaml
```
