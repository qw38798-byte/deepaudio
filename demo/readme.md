# 博士阶段研究内容

本文档主要展示尚未正式发表的研究进展，已发表工作的相关内容将在后续补充。

## 空间音频渲染

**研究背景**

传统空间音频渲染方法面临两个核心挑战：一是启发式优化目标导致的精度问题，二是用户难以个性化测量头部传输函数。端到端方法能有效解决第一个问题——通过客观优化目标提升精度。针对第二个问题，我们提出的方法仅需30分钟训练数据即可实现个性化渲染。该工作已发表于*自动化学报(英文版)*：[论文链接](https://ieeexplore.ieee.org/abstract/document/10415885/)。

**研究展望（2026年）**

当前渲染精度问题已基本解决，研究重点转向个性化挑战。现有方法存在两个关键瓶颈：

1. **数据获取门槛**：记录Ambisonics需专用麦克风
2. **现有方案局限**：主流方法（如QQ音乐）依赖头部照片，但照片的光照、角度等不确定性因素影响稳定性

**创新思路**

我们提出更直观的解决方案：类似于均衡器设置的方式实现个性化。核心想法是利用动态网络——专家权重本质上可视为一种均衡器配置。若能训练统一的渲染模型，仅通过调整专家权重即可适配任意用户，则个性化问题将迎刃而解。

**初步探索与挑战**

我们进行了初步尝试，但遇到关键问题：

- **专家数量爆炸**：为保持性能，需要在网络的多层设置专家（如8层网络 × 8专家/层 = 64个可调参数）
- **实用性下降**：64个参数远超均衡器的典型参数规模（约10个），用户调节过于繁琐
- **简化尝试受挫**：尝试全局专家共享（8层共享一组专家），但精度损失约50%，无法实用

**未来方向**

该方向仍有优化空间，后续可探索专家数量与性能的平衡点，或设计更高效的参数化方法。

---

## 音源分离

**研究背景**

传统音源分离方法受限于固定的音源定义——例如训练数据为人声的模型无法进一步区分男声与女声。然而在实际应用中，音源划分方式应随任务场景动态变化。

**现有方案对比**

- **多模态方法**：可利用视频中选定的说话人分离对应声音
- **纯音频方法**：我们提出的方案仅依赖音频数据，要求模型具备类似聚类的功能——关键在于区分不同音轨，无需生成具体类别标签

**创新方法**

我们提出一种**聚类与分离协同自举的学习方法**，相关工作已发表于*FCS*：[论文链接](https://journal.hep.com.cn/fcs/EN/10.1007/s11704-025-51043-2)。

---

## 音频编解码器

**问题观察**

理想的音频编解码器应为大语言模型提供优质特征表示。然而现实情况是：

- 主流大语言模型极少使用预训练编解码器
- 即便使用，也仅采用编码器部分，解码功能由支持梅尔谱的生成模型实现
- **梅尔谱的本质缺陷**：不包含相位信息，从根本上无法支持音源分离、声音编辑等回归任务

**核心症结**

我们认为问题根源在于**残差向量量化**：

- 量化破坏了隐空间的欧氏距离连续性（欧氏距离相近的特征量化后可能获得不同特征）
- 而主流生成方法（流匹配、扩散等）均基于欧氏距离假设
- 除非重新设计度量方式，否则残差向量量化仅适用于编码端

**解决方案：有限标量量化**

我们提出采用**有限标量量化**的编解码器：

- **优势**：无可学习码本，欧氏距离相近的特征量化后必然相同，天然兼容生成方法
- **挑战**：对模型表示能力要求更高
- **我们的应对**：采用动态卷积网络，在5倍参数量的情况下保持相近推理成本

*相关工作正在投稿中，以下为实验结果展示。*

### 实验结果对比

#### 环境声

| 模型 | mel ↓ | stft ↓ | si_snr ↑ |
|------|-------|--------|----------|
| DAC | 1.8269 | 0.6792 | 9.2646 |
| DynaCodec (Ours) | **1.4213** | **0.6540** | **14.4307** |

<audio controls>
  <source src="codec/assets/dac/environ/origin.mp3" type="audio/mpeg">
  Your browser does not support the audio element. (原始音频)
</audio>

<audio controls>
  <source src="codec/assets/dac/environ/recon.mp3" type="audio/mpeg">
  Your browser does not support the audio element. (DAC重建)
</audio>

<audio controls>
  <source src="codec/assets/dynacodec/environ/recon.mp3" type="audio/mpeg">
  Your browser does not support the audio element. (DynaCodec重建)
</audio>

#### 语音

| 模型 | mel ↓ | stft ↓ | si_snr ↑ |
|------|-------|--------|----------|
| DAC | 1.7756 | 0.6490 | 10.7192 |
| DynaCodec (Ours) | **1.3633** | **0.4935** | **19.9973** |

<audio controls>
  <source src="codec/assets/dac/speech/origin.mp3" type="audio/mpeg">
  Your browser does not support the audio element. (原始音频)
</audio>

<audio controls>
  <source src="codec/assets/dac/speech/recon.mp3" type="audio/mpeg">
  Your browser does not support the audio element. (DAC重建)
</audio>

<audio controls>
  <source src="codec/assets/dynacodec/speech/recon.mp3" type="audio/mpeg">
  Your browser does not support the audio element. (DynaCodec重建)
</audio>

#### 音乐

| 模型 | mel ↓ | stft ↓ | si_snr ↑ |
|------|-------|--------|----------|
| DAC | 1.9064 | 0.6183 | 10.8978 |
| DynaCodec (Ours) | **1.8996** | 0.8578 | **16.4122** |

<audio controls>
  <source src="codec/assets/dac/music/origin.mp3" type="audio/mpeg">
  Your browser does not support the audio element. (原始音频)
</audio>

<audio controls>
  <source src="codec/assets/dac/music/recon.mp3" type="audio/mpeg">
  Your browser does not support the audio element. (DAC重建)
</audio>

<audio controls>
  <source src="codec/assets/dynacodec/music/recon.mp3" type="audio/mpeg">
  Your browser does not support the audio element. (DynaCodec重建)
</audio>

---
*注：音频播放顺序均为从上到下：原始音频 → DAC重建 → DynaCodec重建*