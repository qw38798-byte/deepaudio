# deepaudio

`deepaudio` 是一个面向音频研究与实验迭代的 Python 框架，重点放在模块复用、训练组织、配置管理和快速验证想法。

当前仓库采用 `src/` 布局：

```text
deepaudio/
├── src/deepaudio/    # Python 包源码
├── main/             # 训练入口、Hydra 配置、实验脚本
├── demo/             # 演示资源
├── tutorial/         # 教程 / 验证记录
├── env.example.sh    # 环境变量模板
└── pyproject.toml    # 包安装配置
```

## 环境配置

`deepaudio` 不把个人机器路径写死在源码里，数据集、workspace 和预训练权重路径都通过环境变量配置。

推荐做法：

```bash
cp env.example.sh local_env.sh
# 修改 local_env.sh 中的本地路径
source local_env.sh
```

几个约定：

- `env.example.sh` 可以提交到仓库，用来描述团队共享的环境变量接口
- `local_env.sh` 只保留在本地，不提交到 Git
- 如果新增了环境变量，需要同时更新 `env.example.sh`

如果你是团队成员，日常更新代码时通常只需要：

```bash
git pull
source local_env.sh
```

如果依赖或打包配置发生变化，再额外执行一次：

```bash
pip install -e .
```

## 快速上手

首次使用推荐按下面的步骤：

下载anaconda/miniconda或者其他虚拟环境管理包。

创建虚拟环境，建议使用python3.12:
```
conda create -n py312 python=3.12 -c conda-forge
```

根据显卡和cuda版本安装torch:
```
pip3 install torch torchvision
```

安装torchcodec:
```
conda install "ffmpeg"
pip install torchcodec
```

安装依赖和配置系统变量:
```bash
git clone <repo-url>
cd deepaudio
cp env.example.sh local_env.sh
# 修改 local_env.sh 中的本地路径
source local_env.sh
pip install -e .
```

如果你需要 `stable_codec` 相关能力，再额外安装可选依赖：

```bash
pip install -e ".[stable-codec]"
```

这个 extra 会拉入 `k_diffusion` / `dctorch`，当前会要求 `numpy < 2`。如果你原环境是 `numpy 2.x`，安装该 extra 时 `pip` 可能会自动降级 `numpy`。

如果你想先装 requirements，也可以：

```bash
pip install -r requirements.txt
pip install -e .
```

如果你走这条路径但又需要 `stable_codec`，就在最后再执行一次：

```bash
pip install -e ".[stable-codec]"
```

如果你需要 `onnx` / `onnxruntime` 相关能力，建议单独用 conda 安装，而不是交给 `pip`：

```bash
conda install -c conda-forge onnx onnxruntime
```

也就是说，基础安装流程仍然是：

```bash
pip install -e .
```

只有在你确实需要 `onnx` 推理或导出相关功能时，再额外执行上面的 conda 安装。
只有在你确实需要 `stable_codec` 时，再额外安装 `.[stable-codec]`。

一个典型的训练入口在 `main/` 下：

```bash
cd main
python train.py \
  +data_module=music_source_separation \
  +model_or_dict=dynasep/temporal/baseline \
  +task=music_source_separation
```

更多实验脚本见：

- [main/scripts](/Users/zhuyin/Desktop/Project/deepaudio/main/scripts)
- [main/configs](/Users/zhuyin/Desktop/Project/deepaudio/main/configs)

## 模块简介

仓库目前按“可复用源码”和“项目运行入口”两层组织。

### `src/deepaudio/`

Python 包源码，主要包括：

- [src/deepaudio/protocol](/Users/zhuyin/Desktop/Project/deepaudio/src/deepaudio/protocol)
  定义协议、类型、枚举和跨模块共享的抽象边界

- [src/deepaudio/datasets](/Users/zhuyin/Desktop/Project/deepaudio/src/deepaudio/datasets)
  数据集读取与 sample 组织

- [src/deepaudio/data_module](/Users/zhuyin/Desktop/Project/deepaudio/src/deepaudio/data_module)
  batch 组织、DataModule 和 dataloader 侧逻辑

- [src/deepaudio/task](/Users/zhuyin/Desktop/Project/deepaudio/src/deepaudio/task)
  具体任务层，例如 music source separation

- [src/deepaudio/lightning](/Users/zhuyin/Desktop/Project/deepaudio/src/deepaudio/lightning)
  Lightning 训练基础设施，包括 module、adapter、GAN 扩展、callback / optim / log mixin

- [src/deepaudio/model](/Users/zhuyin/Desktop/Project/deepaudio/src/deepaudio/model)
  任务模型定义

- [src/deepaudio/module](/Users/zhuyin/Desktop/Project/deepaudio/src/deepaudio/module)
  可复用神经网络基础模块

- [src/deepaudio/loss](/Users/zhuyin/Desktop/Project/deepaudio/src/deepaudio/loss)
  loss 系统，包括 `single / multiple / task / gan / utils`

- [src/deepaudio/evaluator](/Users/zhuyin/Desktop/Project/deepaudio/src/deepaudio/evaluator)
  评估逻辑

- [src/deepaudio/wrapper](/Users/zhuyin/Desktop/Project/deepaudio/src/deepaudio/wrapper)
  推理封装与外部适配层

- [src/deepaudio/plotter](/Users/zhuyin/Desktop/Project/deepaudio/src/deepaudio/plotter)
  绘图和监控可视化

- [src/deepaudio/environ](/Users/zhuyin/Desktop/Project/deepaudio/src/deepaudio/environ)
  环境变量读取与路径配置入口

### `main/`

项目运行入口与实验编排，主要包括：

- [main/train.py](/Users/zhuyin/Desktop/Project/deepaudio/main/train.py)
  训练入口

- [main/configs](/Users/zhuyin/Desktop/Project/deepaudio/main/configs)
  Hydra 配置组

- [main/scripts](/Users/zhuyin/Desktop/Project/deepaudio/main/scripts)
  常用实验脚本

### 其他目录

- [demo](/Users/zhuyin/Desktop/Project/deepaudio/demo)
  演示资源和样例结果

- [tutorial](/Users/zhuyin/Desktop/Project/deepaudio/tutorial)
  教程 / 验证型 notebook

## 特性说明

`deepaudio` 当前比较强调下面这些能力：

- 模块化分层
  从 `protocol -> datasets -> data_module -> task -> lightning -> model/module` 逐层组织，尽量把协议、实现、任务语义和训练基础设施分开

- 面向实验的配置系统
  基于 Hydra 组织 `data_module / model_or_dict / task / optimizer` 等配置组，支持命令行覆盖和脚本化实验

- 可安装的包结构
  采用 `src/deepaudio/` 布局，支持 `pip install -e .`

- 训练基础设施独立化
  `lightning` 作为单独模块维护 callback、optimizer、scheduler、log 和 GAN 训练扩展，而不是把这些逻辑散在各个 task 里

- 任务与模型解耦
  `task` 负责任务级训练语义，`model` / `module` 负责模型结构，`loss` / `evaluator` 负责目标与评估

- 面向研究迭代
  支持 notebook、demo、shell scripts、Hydra 配置和包源码并行维护，方便快速试验和逐步工程化

## 补充说明

- 该仓库仍然是一个持续演化中的研究框架，不承诺稳定 API
- 某些目录结构和接口会随着实验推进继续调整
- 如果你是第一次阅读，建议从 `main/` 和 `src/deepaudio/protocol`、`src/deepaudio/task`、`src/deepaudio/lightning` 开始
