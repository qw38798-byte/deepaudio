# deepaudio

个人自用的音频研究框架，重点是快速验证想法、复用组件、管理实验，而不是面向外部用户的开源产品。

## 项目定位

- 这是我的长期实验仓库（audio codec / tagging / separation / 自监督等）
- GitHub 的主要用途是展示工程实现能力与研究迭代能力
- `tutorial/` 在这个仓库里本质上是测试和验证记录（不是面向新手的完整教程）

## 我希望这个仓库体现的能力

- 多层架构抽象：`datasets -> data_module -> task/pl_module -> model/module`
- 可组合实验系统：基于 Hydra 的配置分组与命令行覆盖
- 训练工程化：Lightning 训练入口、logger、脚本化实验管理
- 模型与算法实现：codec、transformer、flow matching、masking 等方向
- 研究迭代习惯：notebook + scripts + 子目录文档并行维护

## 代码导航（建议先看）

1. 训练入口与实验配置
   `main/train.py`
   `main/configs/`

2. 任务与训练封装
   `task/`
   `pl_module/`

3. 模型与可复用模块
   `model/`
   `module/`

4. 数据侧实现
   `datasets/`
   `data_module/`
   `preprocess/`

5. 评估与工具
   `evaluator/`
   `loss/`
   `utils/`

## 结构概览（按职责）

```text
deepaudio/
├── main/            # 训练入口 + Hydra 配置 + 实验脚本
├── task/            # 任务层接口（codec/tagging/unimod/...）
├── pl_module/       # Lightning 训练逻辑编排
├── model/           # 模型定义
├── module/          # 基础神经网络模块
├── datasets/        # 数据集读取
├── data_module/     # DataModule 和 batch 组织
├── preprocess/      # 数据预处理
├── loss/            # 损失函数
├── evaluator/       # 评估逻辑
├── wrapper/         # 推理/封装适配
├── notebook/        # 实验分析记录
└── tutorial/        # 测试/验证型 notebook
```

## 运行方式

首次使用：

```bash
cp env.example.sh local_env.sh
# 修改 local_env.sh 中的本地路径
source local_env.sh
pip install -e .
```

如果你更习惯先装依赖，也可以继续用：

```bash
pip install -r requirements.txt
```

示例训练（Hydra）：

```bash
cd main
python train.py +data_module=bmd+aug +model_or_dict=dynacodec_small +optimizer=adam_small_lr +task=codec task.name=demo_codec
```

更多实验组合见：
`main/scripts/*.sh`

## 团队协作流程

新人首次拉仓库：

```bash
git clone <repo-url>
cd deepaudio
cp env.example.sh local_env.sh
# 修改 local_env.sh 中的本地路径
source local_env.sh
pip install -e .
```

日常 pull：

```bash
git pull
source local_env.sh
pip install -e .
```

补充说明：

- 如果 [env.example.sh](/Users/zhuyin/Desktop/Project/deepaudio/env.example.sh) 有更新，需要手动把新增变量同步到本地的 `local_env.sh`
- `local_env.sh`、`.env`、数据集路径、checkpoint 路径都不应提交到 Git
- 如果代码新增了环境变量，必须同步更新 [env.example.sh](/Users/zhuyin/Desktop/Project/deepaudio/env.example.sh)

日常 push：

```bash
git checkout -b <feature-branch>
# 开发和测试
git add .
git commit -m "your message"
git push
```

提交前请确认：

- 没有把 `local_env.sh`、`.env`、个人路径或本地数据提交进去
- 配置改动如果依赖新环境变量，已经同步更新 [env.example.sh](/Users/zhuyin/Desktop/Project/deepaudio/env.example.sh)

## 说明

- 该仓库没有承诺稳定 API
- 配置、目录和接口会随实验推进持续调整
- 如果你是面试官/评审，建议按“代码导航”顺序阅读
