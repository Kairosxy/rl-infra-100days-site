# ViT、VLM 与 Omni 的模态接口

ViT 解决图像的序列表示与特征提取问题；VLM 将视觉语义接入语言模型；Omni 的范围进一步涉及音频、视频及多模态输出。它们属于不同层级，不能仅按发布时间理解为替代关系。

## 图像如何成为序列

假设 RGB 图像 224×224，Patch=16×16。ViT 将图像划为 196 个 Patch，每块原始维度 16×16×3=768，再经投影形成 [196,D] 的序列（不计额外特殊 Token）。Self-attention 提取 Patch 之间的关系。如果边长变为 448，Patch 数增至 784；在标准全 Attention 中，位置对数约增至 16 倍。实际模型可能使用动态分辨率、下采样或局部 Attention。

CLIP 类图文对齐用匹配的图像、文本对学习表示空间。两对样本产生一个 2×2 的相似度矩阵，正确匹配对应对角线；对比学习提高正确匹配相对其他样本的分数。它不等于训练能够自回归生成文本的语言模型。

## VLM 的融合位置

![图像编码、投影及文本与视觉表示融合](../../assets/multimodal-models/mechanism-1.svg)

图中展示视觉 Token/向量接入 LLM 的一种常见方式。其他架构可以使用 Cross-attention 或共享模态 Token 空间。模型输入需保留图像位置、视觉特征数量和 Text Token 的对应；视觉 Embedding 不一定存在普通文本 vocab ID。SFT/RL 中不能将所有视觉输入都当作模型生成动作。

## 从多模态输入到多模态输出

仅能读图/音频并输出文字，与能实时输出语音的模型有不同的 Serving 链路。Qwen2.5-Omni 报告中的 Thinker 处理文本生成，Talker 使用相应隐藏表示产生音频 Token，并有音频解码过程；它还考虑音视频时间对齐。这是一个具体架构案例，并非所有 Omni 都采用两个子模型。

假设一个 10s 音频按每秒 25 个时间步表示，原始时间步数为 250；若每步使用多个 Codec codebook，实际 Token 组织和计算量还取决于并行方式。视频则需同时考虑帧率、每帧 Patch、时间压缩与跨帧建模。不能只用文本长度评估总上下文和显存。

系统需要分开统计媒体预处理/Encoder、主模型 Prefill、文本 Decode、音频/图像生成 Head 与输出解码的耗时。对于多模态 RL，明确哪些输出属于策略动作、哪些反馈来自环境，及各模态损失如何归一化。

## 视觉 Encoder 与训练边界

同一张图片在多轮 Rollout 中反复出现，Learner 还需要用相同输入重新计算训练概率。若视觉编码器冻结，为什么不能只编码一次？关键是缓存的切分位置：缓存必须位于所有待训练参数之前，且缓存值与重新计算的输入一致。

### 从 Patch 到策略输入

沿用上面的 224×224 图像，假设 Vision Encoder 产生 196 个宽度为 1024 的向量，视觉 Projector 将其映射到语言模型宽度 4096。忽略特殊 Token 和视觉下采样，单图张量依次为：

~~~text
image [3, 224, 224]
  -> patches [196, 768]
  -> frozen encoder E [196, 1024]  <-- 可复用边界
  -> trainable projector P [196, 4096]
  -> 与文本表示融合 -> LLM -> action logits
~~~

若 Projector 或 LLM 参与训练，缓存 E 的输出 z 不影响它们的梯度；每次更新仍需使用当前的 P 和 LLM 参数完成前向与反向。若 E 本身参与训练，缓存 z 并断开计算图会丢失 E 的梯度。即使 E 的参数被冻结，若其输入来自可训练的上游模块，仍需保留向上游传递梯度的路径；这里假设输入是固定的媒体预处理结果。

### 冻结 Encoder 不等于冻结整条模态链路

下面用线性映射模拟 Encoder 和 Projector，验证缓存 Encoder 输出与重新编码的损失、梯度是否一致。这里的平方损失只用于检验梯度边界，不是实际 RL 目标。示例已在 PyTorch 2.10.0+cpu、FP64 上运行。

~~~python
import torch

x = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float64)
encoder = torch.tensor([[1., 0.], [0., 2.]], dtype=torch.float64)
projector = torch.eye(2, dtype=torch.float64, requires_grad=True)
cached_z = (x @ encoder).detach().clone()

def run(z, p):
    loss = (z @ p).square().mean()
    return loss.item(), torch.autograd.grad(loss, p)[0]

fresh = run(x @ encoder, projector)
cached = run(cached_z, projector)
assert fresh[0] == cached[0] == 22.5
assert torch.equal(fresh[1], cached[1])

updated_projector = (projector.detach() * 2).requires_grad_()
updated = run(cached_z, updated_projector)
assert updated[0] == 90.0
~~~

初始 Projector 的梯度为 [[5,14],[14,40]]。将 Projector 权重翻倍，正确的下游输出也翻倍，平方损失从 22.5 变成 90。若直接复用旧 Projector 输出，损失仍是 22.5，而且断开的缓存无法给新 Projector 提供梯度。相同的视觉 Encoder 权重并不能证明任意深度的视觉特征都能复用。

### 缓存身份与资源代价

对 BF16 的 Encoder 输出，单图载荷为 196×1024×2 = 401,408 B（392 KiB）。若同样使用 16×16 Patch 处理 448×448 图像且不下采样，载荷增至 1,605,632 B（约 1.53 MiB）。这是张量容量，不含额外的位置、序列边界、对象存储开销与副本。图片文件的压缩大小与视觉特征的载荷没有固定倍数关系。

缓存键至少需要覆盖实际媒体输入与预处理版本、裁剪或缩放结果、Encoder 参数及执行精度、输出层或特征类型、对应的 grid/位置和序列元数据。训练时启用随机增强、Dropout 或不同的数值实现，都会使仅按图片 ID 命中的缓存不再足以证明等价。多轮 Agent 即使使用同一图片，也可能采用不同裁剪或图像排列。

设一个图像特征有四次消费，独立编码每次耗时 10 ms；共享方案一次编码、一次写入耗时 2 ms、每次读取耗时 3 ms。若这些耗时串行且不重叠，独立编码需 40 ms，共享路径需 10+2+4×3=24 ms。这里是教学假设，不能推导真实 RL Step 加速比。若通信拥塞、远程读取长尾、重复率低，或者原编码能被其他计算隐藏，共享池可能反而增加关键路径耗时。

Encoder 特征与 [KV Cache](../serving/kv-scheduling.md) 的生命周期不同。只更新 LLM 权重时，冻结 E 的特征仍可能有效；旧 LLM 计算的 KV 通常不能在新权重下直接使用。输入特征的版本应与视觉计算契约绑定，而不是简单随整条 Policy Version 一起失效。

### 公开系统案例与验收

2026-12-04 发布的 [MiniMax Forge V2.0](https://www.minimax.io/blog/forge-v2) 在 Shared Vision Encoder 小节描述了一个独立视觉编码资源池：在 ViT 冻结且预处理、ViT 执行逐位对齐的条件下，Rollout 计算的 embedding 可被多轮 Prefill 和 Trainer 消费。作者报告端到端多模态 RL 吞吐提升 5%–10%，随视觉工作负载而变化。该数字是报告中的生产实践结果，未独立复现，也不是通用 EPD 分离或缓存收益预测。报告未公开完整的资源和执行 Trace，不能从中推断所有框架实现都满足上述契约。

在真实模型上，先固定同一批媒体、文本、位置和参数快照，比较重新编码与缓存路径的视觉向量、对应 token logprob、有效 loss 和所有待训练参数的梯度。若目标要求 bitwise 一致，使用逐位比较；若采用数值容差，须根据 dtype 和实际算子登记门槛，再检查误差是否导致 [训练概率契约](../learner/logprob-contract.md) 失配。将 Encoder、预处理或 Projector 分别改变一次，验证缓存命中与拒绝规则是否符合切分边界。通过等价实验之后，才统计 Encoder GPU-time、特征载荷与命中率、读写 p95/p99、Trainer 高水位和每次成功更新的端到端耗时。

参考：[ViT](https://arxiv.org/abs/2010.11929)、[CLIP](https://arxiv.org/abs/2103.00020)、[Qwen2.5-Omni Technical Report](https://arxiv.org/abs/2503.20215)。
