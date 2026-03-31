# lightning

`deepaudio.lightning` 负责定义基于 Lightning 的训练基础设施。

这一层的目标不是直接承载具体任务本身，而是提供一套可复用的训练壳：

- 基础 Lightning module 应该提供哪些默认行为
- 带模型实例化能力的 adapter 应该怎么组织
- GAN 训练需要的扩展逻辑放在哪里
- callback / log / optimizer / scheduler 这些运行时能力怎么组合

## 设计原则

当前 `lightning` 模块按下面几层组织：

1. `module.py`
   放最基础的 `LightningModule`
   这一层负责定义所有任务共享的训练运行时行为，例如：
   - callback 类型声明
   - optimizer / scheduler 类型声明
   - tiny overfit 逻辑
   - `configure_optimizers()` 的基础实现

2. `adapter.py`
   放 `LightningModuleAdapter`
   这一层回答“如果任务是 model-backed 的，那模型实例化、权重加载、compile 应该怎么接进 LightningModule”

3. `gan.py`
   放 `GANAdapter`
   这一层负责 adversarial training 的扩展，例如：
   - 挂接 GAN loss
   - 为生成器和判别器分别构造 optimizer / scheduler

4. `mixin/`
   放横切基础设施
   例如：
   - callback 配置与构造
   - logging helper
   - optimizer / scheduler 构造逻辑

5. `callback/`
   放 callback 的实现层基础设施
   例如：
   - callback config registry
   - summary / checkpoint / debug / learning-rate-monitor 的具体 config 和实例化逻辑

一句话说：

- `module` 负责“最基础的 Lightning 训练壳”
- `adapter` 负责“把模型接进训练壳”
- `gan` 负责“在训练壳上叠加 adversarial training”
- `mixin` 和 `callback` 负责“支撑这套训练壳的运行时能力”

## 目录说明

### `module.py`

基础 Lightning module。

当前核心类：

- `LightningModule`

这一层的职责是：

- 定义训练时默认使用哪些 callback
- 定义默认 optimizer 和 scheduler 类型
- 提供统一的 `configure_optimizers()`
- 提供 tiny overfit 的 batch 复用逻辑

这一层不应该关心：

- 具体任务的 train/val/test step
- 某个模型怎么实例化
- GAN 的判别器训练细节

### `adapter.py`

模型驱动的 Lightning adapter。

当前核心类：

- `LightningModuleAdapter`

这一层主要负责：

- 接收 `model_or_dict`
- 通过 registry 实例化模型
- 按需加载 checkpoint
- 按需 `torch.compile(...)`
- 让 optimizer 默认绑定到 `self.model.parameters()`

这层适合放的内容：

- model-backed 任务共享的装配逻辑
- checkpoint / compile 这类模型级运行时能力

不适合放的内容：

- 具体任务损失和 metric 逻辑
- callback registry

### `gan.py`

GAN 训练扩展层。

当前核心类：

- `GANAdapter`

这一层主要服务 adversarial training，负责：

- 管理 `gan_loss`
- 在需要时 compile 判别器相关模块
- 为生成器和判别器分别构建优化器配置

这一层不应该承载普通 reconstruction task 的默认逻辑。

### `mixin/`

训练基础设施的横切能力。

当前包括：

- `callback.py`
  负责：
  - 根据 `callback_types` 创建默认 callback config
  - 支持按 callback 类型更新参数
  - 在 `configure_callbacks()` 中实例化 callback

- `log.py`
  负责：
  - metric / figure logging 的公共 helper

- `optim.py`
  负责：
  - optimizer 默认参数
  - scheduler config 的获取和更新
  - scheduler pipeline 的构建
  - optimizer config dict 的统一格式

这些 mixin 的职责是支撑训练 module，而不是承载任务本身。

### `callback/`

callback 的实现层基础设施。

当前包括：

- `registry.py`
  提供 `CallbackConfigRegistry`

- `common.py`
  提供通用 callback config，例如：
  - checkpoint
  - summary
  - learning rate monitor

- `debug.py`
  提供 debug callback 和对应 config

这里要注意：

- callback 的 type 定义在 `protocol.lightning`
- callback 的 registry 和具体实现定义在 `lightning.callback`

也就是说：

- type 从 protocol 导出
- registry 从实现层导出

## 当前术语约定

目前 `lightning` 模块内部统一使用下面这组术语：

- `callback_types`
  需要启用的 callback 类型列表

- `optimizer_config`
  当前 module 使用的优化器配置对象

- `scheduler_config`
  当前 module 使用的调度器配置对象；如果需要顺序调度，则由组合 config 自己持有内部 scheduler 与 milestones

- `model_or_dict`
  已实例化模型，或用于实例化模型的配置字典

- `enable_compile`
  是否对模型执行 `torch.compile(...)`

## 新增训练基础设施时怎么放

可以按下面的规则判断：

1. 如果它是所有任务共享的基础训练壳：
   放 `module.py`

2. 如果它是 model-backed 训练壳的扩展：
   放 `adapter.py`

3. 如果它只服务 adversarial training：
   放 `gan.py`

4. 如果它是 callback / log / optim 这类横切能力：
   放 `mixin/`

5. 如果它是 callback 的配置对象、registry 或构造逻辑：
   放 `callback/`

## 一个简单例子

以一个普通的 model-backed 任务为例，一条完整链路可能是：

1. `module.py`
   提供基础 `LightningModule`

2. `adapter.py`
   通过 `LightningModuleAdapter` 把 `model_or_dict` 接进来

3. `mixin/optim.py`
   根据 `optimizer_config` 和 `scheduler_config` 创建优化器与调度器

4. `mixin/callback.py`
   根据 `callback_types` 创建 callback config，并在 `configure_callbacks()` 中实例化 callback

5. `task/.../module.py`
   具体任务在此基础上实现自己的 step 和 epoch-end 逻辑

这样每一层回答的问题都不同，职责也更稳定。
