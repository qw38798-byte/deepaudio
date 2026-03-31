# loss

`deepaudio.loss` 负责定义训练和评估中使用的 loss 模块，以及 loss 的组合方式。

这一层的目标不是只放“一个个损失函数”，而是把 loss 拆成清楚的层次：

- 基础单项损失怎么定义
- 多项损失怎么组合
- 具体任务怎么组装自己的训练目标
- GAN 训练中对抗损失怎么组织
- registry 和 balancer 这类基础设施放在哪里

## 设计原则

当前 `loss` 模块按下面几层组织：

1. `single/`
   放单个 loss term。
   这一层的模块只回答“给定 prediction 和 target，怎么算一个 loss”。

2. `multiple/`
   放 loss 组合器。
   这一层负责把多个 single loss 或多个 spectral/temporal loss 组合起来，并处理静态权重、uncertainty balancing、deviation balancing。

3. `task/`
   放任务级 loss。
   这一层回答“某个具体任务最终训练目标由哪些 loss 组成”，通常会把 `single/` 和 `multiple/` 里的模块按 preset 或任务语义组装起来。

4. `gan/`
   放 GAN 相关 loss 逻辑。
   包括判别器/生成器的对抗损失形式，以及 feature matching 等辅助 loss。

5. `utils/`
   放 registry、balancer 这类支撑 loss 系统的基础设施。

一句话说：

- `single` 负责“单项怎么计算”
- `multiple` 负责“多项怎么组合”
- `task` 负责“某个任务最终用什么组合”

## 目录说明

### `single/`

基础单项 loss。

典型内容包括：

- `common.py`
  放最通用、与具体模态无强绑定的基础 loss，例如 `L1Loss`、`L2Loss`

- `temporal.py`
  放时域 loss，例如 `SDRLoss`、`si_snr`

- `spectral.py`
  放谱域单项 loss，例如 `LogMagLoss`、`CompressedSpLoss`

- `info_nce.py`
  放对比学习相关单项 loss

- `asymmetric.py`
  放分类或多标签任务里的特殊单项 loss，例如 asymmetric loss

这一层的特点是：

- 通常只输出一个标量 loss
- 不关心“还有哪些 loss 一起训练”
- 不负责 task preset

适合放进 `single/` 的例子：

- L1 / L2
- SI-SNR / SDR
- log-magnitude spectral loss
- compressed spectral loss
- InfoNCE

### `multiple/`

多项 loss 的组合器。

核心文件：

- `abc.py`
  定义 `MultipleLoss`
  它是整个多项 loss 系统的基础容器，负责：
  - 保存 `loss_modules`
  - 保存 `loss_names`
  - 保存 `loss_weights`
  - 执行 weighted sum
  - 接入 `DeviationBalancer`
  - 接入 `UncertaintyBalancer`
  - 汇总 monitor / all_monitors

- `spectral.py`
  定义谱域组合 loss，例如：
  - `STFTLoss`
  - `MelLoss`
  - `MultiSTFTLoss`
  - `MultiMelLoss`

这里要注意：

- `STFTLoss` / `MelLoss` 虽然名字简洁，但它们已经属于 `multiple/` 语义
- 它们不是最底层 single loss，而是“先映射到某个表示空间，再对一个或多个 single spectral loss 求值”
- `MultiSTFTLoss` / `MultiMelLoss` 则进一步表示 multi-scale 的谱域组合

这一层适合放的内容：

- 多项加权和
- multi-scale spectral loss
- 多个 term 的组合器

不适合放的内容：

- task preset
- GAN discriminator / generator 训练逻辑
- 与某个单一任务强绑定的命名

### `task/`

任务级 loss 组装层。

这一层的模块一般不重新发明 loss，而是组合已有组件。

当前典型内容：

- `codec.py`
  定义 `CodecLoss`
  通过 preset 把时域和谱域 loss 组装成 codec 训练目标

- `music_source_separation.py`
  定义 `MSSLoss`
  通过 preset 组装 source separation 任务常用的时域/谱域 loss

这一层适合做的事情：

- 提供 `from_preset(...)`
- 绑定任务语义
- 定义任务里默认的权重、scale、preset 名字

这一层不适合做的事情：

- 重新实现基础 single loss
- 放纯 registry
- 放与任务无关的泛型组合器

### `gan/`

GAN 相关 loss 和训练辅助逻辑。

当前包括：

- `mixin.py`
  定义不同 GAN loss 形式和 `GANMixin`
  负责：
  - `fake_loss`
  - `real_loss`
  - `adv_loss`
  - `feature_loss`
  - `gradient_penalty`

- `dac.py`
  放某些具体实现里使用的 GAN loss 组合

- `types.py`
  放 GAN 类型枚举

这一层主要服务 adversarial training，不建议和普通 reconstruction / contrastive loss 混在一起。

### `utils/`

loss 基础设施层。

当前包括：

- `registry.py`
  提供：
  - `SingleLossRegistry`
  - `MultipleLossRegistry`

- `balancer/`
  提供：
  - `DeviationBalancer`
  - `UncertaintyBalancer`

这一层的职责是支撑 loss 系统，而不是直接定义任务损失。

## 当前术语约定

目前 `loss` 模块内部统一使用下面这组术语：

- `single`
  单项 loss

- `multiple`
  多项组合 loss

- `temporal`
  时域相关 loss

- `spectral`
  频谱/时频域相关 loss

- `loss_modules`
  被组合的 loss 模块列表

- `loss_names`
  每个 loss 模块的日志名 / 监控名

- `loss_weights`
  静态权重

- `single_loss_types`
  用来指定某个 spectral loss 内部采用哪些 single loss 类型

## 新增 loss 时怎么放

可以按下面的规则判断：

1. 如果它是一个最基础的 loss term：
   放 `single/`

2. 如果它把多个 loss 组合起来：
   放 `multiple/`

3. 如果它是某个任务的最终训练目标或 preset：
   放 `task/`

4. 如果它只服务 adversarial training：
   放 `gan/`

5. 如果它是 registry、balancer、helper：
   放 `utils/`

## 一个简单例子

以 source separation 为例，一条完整链路可能是：

1. `single/temporal.py`
   提供 `SDRLoss`

2. `single/spectral.py`
   提供 `LogMagLoss`

3. `multiple/spectral.py`
   用 `single_loss_types=[SingleLossType.LOG_MAG]` 组合成 `STFTLoss` 或 `MultiSTFTLoss`

4. `task/music_source_separation.py`
   把 `L1Loss`、`STFTLoss` 等进一步组装成 `MSSLoss.from_preset(...)`

这样每一层各自回答的问题都不同，职责也比较稳定。
