# DeepAudio Quick Reference

**Why:** 快速理解 deepaudio 仓库的环境配置、核心组件和常用模式，避免每次对话都重新探索代码结构。
**How to apply:** 在开始新任务前，先查阅本文档了解相关组件的使用方式和环境要求。

---

## 环境配置

### 必需环境变量

```bash
# 1. 复制环境变量模板
cp env.example.sh local_env.sh

# 2. 修改 local_env.sh，填入你的本地路径
export DEEPAUDIO_DATASET_DIR="/path/to/dataset"      # 数据集根目录
export DEEPAUDIO_WORKSPACE="/path/to/workspace"      # 实验输出/checkpoints
export DEEPAUDIO_PRETRAINED="/path/to/pretrained"    # 预训练权重

# 3. 激活环境（每次打开新终端都需要）
source local_env.sh

# 4. 安装包（首次或依赖更新时）
pip install -e .
```

**重要：** `local_env.sh` 不提交到 Git，只有 `env.example.sh` 提交。

### 可选数据集特定变量

如果某些数据集放在非标准位置，可以覆盖：

```bash
export MUSDBHQ_DATASET_DIR="/custom/path/musdbhq"
export AUDIOSET_DATASET_DIR="/custom/path/audioset"
export VCTK_DATASET_DIR="/custom/path/vctk"
# ... 等等
```

完整列表见 `env.example.sh`。

### Python 环境

- **推荐版本：** Python 3.12
- **必需依赖：** torch, torchvision, torchcodec
- **可选依赖：** onnx, onnxruntime（如需导出/推理 ONNX 模型）

```bash
# 创建环境
conda create -n py312 python=3.12 -c conda-forge
conda activate py312

# 安装 PyTorch（根据你的 CUDA 版本）
pip3 install torch torchvision

# 安装 torchcodec
conda install "ffmpeg"
pip install torchcodec
```

---

## 仓库结构

```
deepaudio/
├── src/deepaudio/              # Python 包源码
│   ├── protocol/               # 协议、类型、枚举（抽象边界）
│   ├── datasets/               # 数据集读取
│   ├── data_module/            # Batch 组织、DataModule
│   ├── task/                   # 任务层（training logic）
│   ├── lightning/              # Lightning 基础设施
│   ├── model/                  # 完整模型定义
│   ├── module/                 # 可复用神经网络模块
│   ├── loss/                   # Loss 系统
│   ├── evaluator/              # 评估逻辑
│   ├── wrapper/                # 推理封装
│   ├── environ/                # 环境变量读取
│   └── framework/              # 研究框架（flow matching, MAE 等）
│
├── main/                       # 训练入口和 Hydra 配置
│   ├── train.py                # 主训练脚本
│   ├── configs/                # Hydra 配置组
│   └── scripts/                # 实验脚本
│
├── tutorial/                   # 教程 notebook
├── demo/                       # 演示资源
├── docs/                       # 文档（本文件）
└── env.example.sh              # 环境变量模板
```

**架构原则：**
- `protocol` → `datasets` → `data_module` → `task` → `lightning` 逐层组织
- `model` 和 `module` 分离：模型组合模块，模块不依赖具体任务
- `loss` 和 `evaluator` 独立于任务和模型

---

## 核心组件使用

### 1. DynaCodec（音频 Codec）

**位置：** `src/deepaudio/model/dynacodec/`

**用途：** 基于 FSQ (Finite Scalar Quantization) 的音频编解码器

```python
from deepaudio.model.dynacodec import DynaCodec, Config

# 创建模型
config = Config(
    in_channels=2,              # 立体声
    sample_rate=44100,
    num_codebooks=64,
    levels_per_codebook=(5, 5, 5, 5),
)
model = DynaCodec(config)

# 或从预训练加载
model = DynaCodec.from_version("stereo_24kbps_v1")

# 使用
import torch
waveform = torch.randn(1, 2, 44100)  # (batch, channels, samples)

# 编码
encoded = model.encode(waveform)
# encoded.quantized_latents: (batch, time, hidden_dim)
# encoded.indices: (batch, time, num_codebooks, codebook_dim)

# 解码
reconstructed = model.decode(encoded.quantized_latents)

# 端到端
output = model(waveform)
```

**关键属性：**
- `num_codebooks`: 64
- `hidden_size`: 1024（编码器输出维度）
- `codebook_dim`: 4（每个 codebook 的量化维度）

---

### 2. DiT（Diffusion Transformer）

**位置：** `src/deepaudio/model/dit/`

**用途：** 潜在空间的扩散/流匹配 Transformer

```python
from deepaudio.model.dit import ClassicDiT, Config

config = Config(
    num_codebooks=64,
    codebook_dim=4,
    hidden_dim=1024,
    num_layers=12,
    num_heads=8,
    condition_dim=768,      # T5-base
    max_sequence_length=4096,
    use_mhc=False,          # 是否使用 HyperConnection
)
model = ClassicDiT(config)

# 前向传播
import torch
x = torch.randn(1, 100, 64, 4)      # (batch, time, num_codebooks, codebook_dim)
t = torch.randn(1)                   # timestep
condition = torch.randn(1, 768)     # text condition

velocity = model(x, t, condition)
```

**特点：**
- adaLN (Adaptive Layer Normalization) 用于条件注入
- 可选 mHC (multi-head context) 支持
- 输入/输出形状：(B, T, num_codebooks, codebook_dim)

---

### 3. Dirichlet Tempering（MoE 负载均衡）

**位置：** `src/deepaudio/module/dirichlet_tempering/`

**用途：** 动态调整 MoE 路由器温度，防止专家坍塌

```python
from deepaudio.module.dirichlet_tempering import ADT

# 创建 ADT gate
adt = ADT.from_kwargs(
    num_experts=8,
    strategy="std",              # "std" | "var" | "range"
    betas=(0.9, 0.999, 0.999),   # EMA decay rates
    temperature="log1p",         # "log1p" | "log" | "abslog"
    prior_strength=None,         # 贝叶斯先验强度
    num_groups=1,                # 分组数量
)

# 在路由器中使用
import torch
logits = torch.randn(4, 8)  # (batch, num_experts)
weights = adt(logits)       # 自动应用温度缩放

# 监控
metrics = adt.monitor
# {
#     "expert_means": ...,
#     "expert_vars": ...,
#     "alpha": ...,
#     "temperature": ...
# }
```

**核心思想：**
- 统计专家使用情况（EMA）
- 根据 Dirichlet 分布的方差估计负载不均衡度
- 动态调整温度：不均衡 → 高温 → 均衡；均衡 → 低温 → 专业化

---

### 4. Dynamic Conv（动态卷积 / MoE）

**位置：** `src/deepaudio/module/dynamic_conv/`

**用途：** 基于 ADT 的动态卷积专家路由

```python
from deepaudio.module.dynamic_conv import DynamicConv1d, ADTRouter1d

router = ADTRouter1d(
    channels=64,
    num_experts=8,
    num_groups=1,
    weight_norm=False,
    dropout=None,
    strategy="std",
    betas=(0.9, 0.999, 0.999),
)

conv = DynamicConv1d(
    in_channels=64,
    out_channels=128,
    kernel_size=8,
    num_experts=8,
    stride=2,
    segment_size=2048,
    router=router,
)

# 使用
import torch
x = torch.randn(4, 64, 1000)  # (batch, channels, time)
output = conv(x)              # (4, 128, 500)
```

---

## 训练流程

### Hydra 配置系统

训练使用 Hydra 组织配置，支持命令行覆盖：

```bash
cd main

python train.py \
  +data_module=music_source_separation \
  +model_or_dict=dynasep/temporal/baseline \
  +task=music_source_separation
```

**配置组结构：**
- `data_module/`: 数据加载配置
- `model_or_dict/`: 模型配置
- `task/`: 任务特定配置
- `optimizer/`: 优化器配置
- `scheduler/`: 学习率调度
- `trainer/`: Lightning trainer 配置

### 常用命令模式

```bash
# 覆盖特定配置
python train.py +model_or_dict=dynacodec/baseline optimizer.lr=1e-4

# 多个实验
python train.py +model_or_list=[dynacodec/baseline,dynacodec/large]

# 使用预设脚本
bash main/scripts/train_dynacodec.sh
```

---

## 代码约定

### 命名规范

- **Config 类：** 使用 dataclass，放在每个模块的 `config.py` 或与 `module.py` 同文件
- **from_kwargs：** 所有 Config 和主要 Model 提供 `from_kwargs()` 类方法用于快速实例化
- **Protocol：** 接口定义在 `protocol/` 下，使用 `typing.Protocol`

### 导入模式

```python
# 推荐：从包根导入
from deepaudio.model.dynacodec import DynaCodec, Config
from deepaudio.module.dynamic_conv import ADTRouter1d

# 避免：深层导入
from deepaudio.model.dynacodec.model import DynaCodec
```

### 环境变量使用

```python
from deepaudio.environ import DYNACODEC_DIR, DATASET_DIR

# 读取路径
checkpoint_path = f"{DYNACODEC_DIR}/stereo_24kbps_v1.ckpt"
```

---

## 常见问题

### Q: 如何运行测试？

```bash
# 激活环境
source local_env.sh

# 运行单元测试（如果有）
pytest tests/

# 或者在 tutorial/ 中使用 notebook 验证
jupyter notebook tutorial/model/test_dynacodec.ipynb
```

### Q: 如何添加新模型？

1. 在 `src/deepaudio/model/` 下创建新目录
2. 实现 Config 和 Model 类
3. 在 `src/deepaudio/model/__init__.py` 中注册
4. 在 `main/configs/model_or_dict/` 下添加 Hydra 配置

### Q: 如何调试环境变量问题？

```python
# 检查环境变量是否正确加载
import os
from deepaudio.environ import DATASET_DIR

print(f"DATASET_DIR: {DATASET_DIR}")
assert os.path.exists(DATASET_DIR), "Dataset directory not found!"
```

### Q: 训练时显存不足？

- 使用 `gradient_checkpointing`
- 减少 `batch_size` 或 `num_workers`
- 使用混合精度训练（Lightning 默认开启）
- 检查模型中是否有不必要的 `retain_graph=True`

---

## 扩展阅读

- **模块设计哲学：** `src/deepaudio/module/README.md`
- **框架层说明：** `src/deepaudio/framework/README.md`
- **任务层示例：** `src/deepaudio/task/music_source_separation/`
- **训练基础设施：** `src/deepaudio/lightning/`
