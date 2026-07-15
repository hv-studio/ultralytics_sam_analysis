# SAM2/SAM3 官方实现 vs Ultralytics 实现：核心网络算子源码级比对

## 1. 研究目标

本附录只回答一个问题：

> 在**共享的底层 `nn.Module` / 核心算子图**层面，Ultralytics 是否对官方 SAM2 / SAM3 做了足以带来“纯网络推理更快”的深度重写？

本次比对**刻意排除**：

- 预处理 / 后处理
- 顶层 API 路由
- Tracker 调用姿势
- Prompt 组织方式
- Benchmark 脚本中的 host-device 拷贝

只聚焦于：

- Backbone / Image Encoder
- Transformer / Attention
- Memory Encoder / Memory Attention
- Mask Decoder / Segmentation Head
- Flash Attention / `torch.compile` / 导出友好性

---

## 2. 总结结论

### 最终判断

结论更接近：

**(A) Ultralytics 主要是“官方代码的搬运 + 结构重组 + 框架化改写 + 部分功能裁剪”**

而**不是**：

**(B) 对共享 SAM2/SAM3 核心网络做了能显著提升纯推理极限性能的深层算子级重写**

### 对“纯网络推理速度”的核心判断

1. 对于 **SAM2 共享主干图**，Ultralytics 大部分核心模块与官方实现**数学等价或近等价**，没有发现系统性的 kernel fusion、算子替换、张量布局重写。
2. Ultralytics 在 **SAM2 的 `TwoWayTransformer.Attention`** 上反而把官方的 `F.scaled_dot_product_attention` 改写成了显式 `q @ k^T -> softmax -> @ v`，这更像兼容性/可控性改写，**理论上不比官方更有利于触发最优 fused attention kernel**。
3. 对于 **SAM3**，官方实现保留了 `use_fa3` / `flash_attn_func` / `AttentionType` / 自定义 `MultiheadAttention` 等高性能路径，而 Ultralytics 在构图入口里改用 **PyTorch 原生 `nn.MultiheadAttention`**，同时其 `sam3/` 子目录只保留了 image-side 的 11 个模块，而官方 `sam3/model/` 有 37 个模块。  
   这说明 Ultralytics 做的是**功能子集化 + 框架简化**，不是“同任务下更快的底层算子图”。
4. 因此，若实测中出现“Ultralytics 更快”，**主要应优先怀疑任务图不同、精度/compile 配置不同、或根本没有走同一个 tracker/attention 路径**，而不是共享核心网络本身存在本质上的更优实现。

---

## 3. 模块映射与整体判断

### 3.1 SAM2：共享核心模块基本属于“移植+重组”

对应关系大致如下：

| 官方 | Ultralytics | 判断 |
|---|---|---|
| `sam2/sam2/modeling/backbones/hieradet.py` | `ultralytics/ultralytics/models/sam/modules/blocks.py` + `encoders.py` | 主干 Hiera 逻辑基本搬运，文件被拆散重组 |
| `sam2/sam2/modeling/backbones/image_encoder.py` | `ultralytics/ultralytics/models/sam/modules/encoders.py` | FPN neck / image encoder 结构近似 |
| `sam2/sam2/modeling/memory_encoder.py` | `ultralytics/ultralytics/models/sam/modules/blocks.py` + `encoders.py` | 基本同构，但 Ultralytics 增加了少量工程补丁 |
| `sam2/sam2/modeling/memory_attention.py` | `ultralytics/ultralytics/models/sam/modules/memory_attention.py` | 前向结构几乎一致 |
| `sam2/sam2/modeling/sam/transformer.py` | `ultralytics/ultralytics/models/sam/modules/transformer.py` | 整体结构接近，但注意力实现有关键算子差异 |
| `sam2/sam2/modeling/sam2_base.py` | `ultralytics/ultralytics/models/sam/modules/sam.py` | 视频记忆主图基本移植，附带少量 API/日志改写 |

### 3.2 SAM3：更像“官方 image-side 子集的再装配”

粗略文件数量就已经能说明问题：

- 官方 `sam3/sam3/model/`：**37** 个顶层 Python 模块
- Ultralytics `ultralytics/ultralytics/models/sam/sam3/`：**11** 个顶层 Python 模块

Ultralytics 保留的是：

- `vitdet.py`
- `encoder.py`
- `decoder.py`
- `maskformer_segmentation.py`
- `text_encoder_ve.py`
- `vl_combiner.py`
- `sam3_image.py`
- 少量 supporting modules

而官方的大量视频 / multiplex / predictor / tracker / inference / perflib 相关模块并未等价保留。

这说明 Ultralytics 的 SAM3 实现本质上是：

- **保留 image-side 核心骨架**
- **丢弃大量官方视频系统层复杂度**
- **用 Ultralytics 自己的 builder 和模块组织方式重装配**

这不等于“同一完整任务图更快”，只意味着“它实现了一个更窄、更容易接入框架的子集”。

---

## 4. 逐模块源码结论

## 4.1 Image Encoder / Backbone

### SAM2 Hiera Backbone：没有发现本质性提速重写

官方 `MultiScaleAttention` 在 `sam2/sam2/modeling/backbones/hieradet.py:39-81` 中：

- 线性生成 `qkv`
- 可选 `q_pool`
- 调用 `F.scaled_dot_product_attention`
- 线性投影输出

Ultralytics 对应实现位于 `ultralytics/ultralytics/models/sam/modules/blocks.py:471-547`：

- 同样线性生成 `qkv`
- 同样支持 `q_pool`
- 同样调用 `F.scaled_dot_product_attention`
- 同样投影输出

这说明在 **SAM2 backbone 的主 attention 算子** 上，两边没有看到“更底层、更 fused、更 TensorRT 友好”的本质改写。

### SAM2 FPN / ImageEncoder：结构等价，主要是参数硬编码与文件重组

官方 `ImageEncoder` / `FpnNeck` 位于：

- `sam2/sam2/modeling/backbones/image_encoder.py:8-42`
- `sam2/sam2/modeling/backbones/image_encoder.py:45-130`

Ultralytics 对应位于：

- `ultralytics/ultralytics/models/sam/modules/encoders.py:412-473`
- `ultralytics/ultralytics/models/sam/modules/encoders.py:475-607`

差异主要是：

- Ultralytics 在类内部直接构造 `PositionEmbeddingSine`，减少配置注入层
- 一些 dtype / interpolation 细节更显式
- 文件结构重排、文档字符串增多

但**并未改变主干计算图的本质拓扑**。

### SAM3 ViTDet：官方更保留高性能 attention 路径

官方 `sam3/sam3/model/vitdet.py`：

- 支持 `use_fa3`，在 `sam3/sam3/model/vitdet.py:609-617` 中可切 `flash_attn_func`
- 同时保留 `F.scaled_dot_product_attention`
- 相对位置项仍使用 `torch.einsum`，见 `sam3/sam3/model/vitdet.py:329-330`

Ultralytics `ultralytics/ultralytics/models/sam/sam3/vitdet.py`：

- 在 `:204` 直接使用 `F.scaled_dot_product_attention`
- 没有对应的 `flash_attn_func` 分支
- 保留相似的 ViT 主干结构

因此，**在 SAM3 backbone 这一层，官方反而拥有更强的 attention 后端选择权**。

---

## 4.2 Transformer / Attention

### SAM2：这里存在一个真正的算子级差异

官方 `sam2/sam2/modeling/sam/transformer.py:190-248` 的 `Attention.forward()`：

- `q_proj / k_proj / v_proj`
- 分头
- 调用 `F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)`

Ultralytics `ultralytics/ultralytics/models/sam/modules/transformer.py:240-344` 的 `Attention.forward()`：

- `q_proj / k_proj / v_proj`
- 分头
- 显式计算 `attn = q @ k.transpose(-1, -2)`
- 手动 `attn / sqrt(d)`、`softmax`
- 再 `attn @ v`

这是一处很重要的源码差异：

- **官方版本**更容易被 PyTorch 后端映射到 fused SDPA / Flash kernel
- **Ultralytics 版本**更显式、更可控，也可能更利于某些导出器理解
- 但从**理论推理性能**角度，它**不是更快的写法**；在现代 CUDA/PyTorch 栈上，它通常更不容易吃到最优 attention kernel

换句话说：

> 在 SAM2 的这一块，Ultralytics 的改动是“兼容/框架化改写”，而不是“极限性能优化”

### SAM2 RoPEAttention 与 MemoryAttention：主体逻辑仍接近官方

官方 `MemoryAttentionLayer` / `MemoryAttention` 位于：

- `sam2/sam2/modeling/memory_attention.py:17-99`
- `sam2/sam2/modeling/memory_attention.py:102-169`

Ultralytics 对应位于：

- `ultralytics/ultralytics/models/sam/modules/memory_attention.py:13-168`

结构上两边都保持了：

- `norm -> self_attn`
- `norm -> cross_attn`

- `FFN`
- residual / layer norm

Ultralytics 的改动主要是：

- 默认构造器里直接硬编码 `RoPEAttention(...)`
- 用 `nn.ReLU()` 替代官方字符串式 `get_activation_fn`
- 去掉部分“配置驱动”的抽象层

这些变化对**算子图本身**影响很小，更多是**实现风格**改变。

### SAM3：官方保留更复杂的 attention backend，Ultralytics 改成原生 `nn.MultiheadAttention`

官方构图入口 `sam3/sam3/model_builder.py:125-200`：

- 编码器和解码器使用的是官方 `MultiheadAttention(...)`
- 明确带 `use_fa3=use_fa3`

Ultralytics 构图入口 `ultralytics/ultralytics/models/sam/build_sam3.py:72-132`：

- 直接使用 PyTorch 原生 `nn.MultiheadAttention(...)`
- 不再暴露 `use_fa3`

而官方的自定义 attention 支撑逻辑位于 `sam3/sam3/model/model_misc.py`：

- `AttentionType` 定义在 `:73-87`
- `multi_head_attention_forward(..., use_fa3=False)` 在 `:89-119`
- `flash_attn_func` 分支在 `:384-399`
- 还保留 `Xformer` / `Sparse` 等分支

Ultralytics 的 `ultralytics/ultralytics/models/sam/sam3/model_misc.py:1-199` 只剩下：

- `DotProductScoring`
- `LayerScale`
- `TransformerWrapper`
- 正弦位置编码工具

也就是说，**官方 SAM3 的 attention backend 设计明显更完整、更偏高性能研究代码**；  
Ultralytics 则把这部分**简化成通用 PyTorch 组件**。

这同样不支持“Ultralytics 在底层 attention 上更快”的说法。

---

## 4.3 Tensor 操作：`einsum` / `einops` / 原生算子替换

### 没有证据表明 Ultralytics 系统性地把复杂张量算子改写成更快的基础算子

这条假设本次比对**不成立**。

#### SAM3 官方仍保留 `einsum`

- `sam3/sam3/model/vitdet.py:329-330`
- `sam3/sam3/model/maskformer_segmentation.py:34-50`

#### Ultralytics SAM3 同样保留 `einsum`

- `ultralytics/ultralytics/models/sam/sam3/maskformer_segmentation.py:43-52`

#### Ultralytics SAM 模块内部也保留 `einsum`

- `ultralytics/ultralytics/models/sam/modules/utils.py:379-380`
- `ultralytics/ultralytics/models/sam/modules/utils.py:500-501`

因此可以明确排除：

> “Ultralytics 通过把 `einsum` / `einops` 大面积改写为更基础的 PyTorch 张量操作，从而获得系统性图编译加速”

至少在本次检查到的关键共享模块里，这种现象**不存在**。

---

## 4.4 Flash Attention 兼容性

### 官方 SAM3 更积极、更完整地接入 FlashAttention

官方 SAM3 的几个关键证据：

- `sam3/sam3/model/model_misc.py:40-67`  
  会根据 GPU 能力和 PyTorch 版本判断 Flash SDP 可用性

- `sam3/sam3/model/model_misc.py:384-399`  
  `attn_mask is None and not is_causal and use_fa3` 时调用 `flash_attn_func`

- `sam3/sam3/model/vitdet.py:609-617`  
  ViT attention 显式分支到 `flash_attn_func`

- `sam3/sam3/model/decoder.py:1008-1015`  
  Decoder attention 支持 `flash_attn_func`，否则用 `sdpa_kernel(SDPBackend.FLASH_ATTENTION)`

### Ultralytics SAM3 明显简化了这层设计

Ultralytics 的证据：

- `ultralytics/ultralytics/models/sam/sam3/vitdet.py:204`  
  直接走 `F.scaled_dot_product_attention`

- `ultralytics/ultralytics/models/sam/build_sam3.py:72-132`  
  使用原生 `nn.MultiheadAttention`，没有 `use_fa3`

- `ultralytics/ultralytics/models/sam/sam3/model_misc.py` 中不存在官方那种 attention backend 分发器

因此在 Flash Attention 这件事上，结论不是“Ultralytics 更优”，而更像：

> 官方实现保留了更完整的高性能 backend 路径；Ultralytics 做了简化和统一

这类简化可能让代码：

- 更容易维护
- 更容易接到统一框架
- 更少受外部依赖影响

但它**不构成纯推理时的理论加速红利**。

---

## 4.5 “导出友好 / 工程友好”修改排查

## 4.5.1 发现的工程化改写

### 1. 用原生 `nn.MultiheadAttention` 替代官方自定义 `MultiheadAttention`

见：

- 官方：`sam3/sam3/model_builder.py:125-200`
- Ultralytics：`ultralytics/ultralytics/models/sam/build_sam3.py:72-132`

这是典型的“框架统一 / 依赖简化 / 导出友好”信号。

### 2. SAM2 PromptEncoder 把官方 `torch.where` 逻辑改成了布尔索引原地写入

官方：

- `sam2/sam2/modeling/sam/prompt_encoder.py:96-120`

Ultralytics：

- `ultralytics/ultralytics/models/sam/modules/encoders.py:245-251`

这类改写会让代码更直接，但只属于**细粒度实现风格变化**，很难解释宏观性能差距。

### 3. SAM2 MemoryEncoder 增加了可选插值分支

Ultralytics 在 `MaskDownSampler` 中增加了 `interpol_size` 和前置 `F.interpolate(...)`：

- `ultralytics/ultralytics/models/sam/modules/blocks.py:74-124`

官方对应 `MaskDownSampler` 没有这一前置插值分支：

- `sam2/sam2/modeling/memory_encoder.py:17-60`

这说明 Ultralytics 在做**输入尺寸适配补丁**，不是纯加速补丁。

### 4. SAM2 / SAM3 都保留了 `torch.compile` 入口，但不是 Ultralytics 独有

SAM2：

- 官方 `sam2/sam2/modeling/sam2_base.py:184-195`
- Ultralytics `ultralytics/ultralytics/models/sam/modules/sam.py:334-343`

这两段几乎同构，都是 `compile_image_encoder=True` 时编译 image encoder forward。

因此：

> `torch.compile` 并不是 Ultralytics 的独家优化，而是官方本来就支持的能力

## 4.5.2 没有找到的“刻意提速”证据

本次没有发现以下证据：

- 共享 SAM2/SAM3 核心模块中的 Conv-BN fusion
- 面向 TensorRT/ONNX 的显式算子融合
- 大面积移除动态控制流后得到更静态的同功能网络图
- 为 shared backbone / decoder 改写内存布局以获得更优 kernel 调度

补充说明：

- Ultralytics 的 `tiny_encoder.py` 中存在 `BatchNorm2d`，但它不属于本次关注的 SAM2 / SAM3 主路径
- SAM2 / SAM3 共享核心路径里本来就大量使用 `LayerNorm` / `LayerNorm2d`，可做的 Conv-BN fusion 空间非常有限

---

## 5. 相似度侧证：更像“移植”而非“重写”

为了得到一个粗粒度侧证，我对若干官方文件和 Ultralytics 对应文件做了文本相似度估计。  
这是**启发式指标，不是形式化证明**，但足以辅助判断“是重写还是搬运改造”。

| 官方文件 | Ultralytics 文件 | 粗略文本相似度 |
|---|---|---:|
| `sam2/sam2/modeling/memory_attention.py` | `ultralytics/ultralytics/models/sam/modules/memory_attention.py` | 0.3548 |
| `sam2/sam2/modeling/sam/transformer.py` | `ultralytics/ultralytics/models/sam/modules/transformer.py` | 0.2797 |
| `sam2/sam2/modeling/sam2_base.py` | `ultralytics/ultralytics/models/sam/modules/sam.py` | 0.6043 |
| `sam3/sam3/model/encoder.py` | `ultralytics/ultralytics/models/sam/sam3/encoder.py` | 0.8124 |
| `sam3/sam3/model/text_encoder_ve.py` | `ultralytics/ultralytics/models/sam/sam3/text_encoder_ve.py` | 0.8572 |
| `sam3/sam3/model/maskformer_segmentation.py` | `ultralytics/ultralytics/models/sam/sam3/maskformer_segmentation.py` | 0.7977 |
| `sam3/sam3/model/decoder.py` | `ultralytics/ultralytics/models/sam/sam3/decoder.py` | 0.4958 |
| `sam3/sam3/model/vitdet.py` | `ultralytics/ultralytics/models/sam/sam3/vitdet.py` | 0.4636 |

这组数值的解读是：

- **SAM3 image-side 模块**很多地方高度接近官方
- **SAM2 核心模块**也明显能看到官方代码迁移痕迹，只是被重新拆并到了更少的文件中
- 整体更符合“移植+改造”，不符合“从零设计出更快同功能图”

---

## 6. 对纯推理时间的理论影响分析

### 6.1 哪些差异可能带来理论影响？

真正可能影响纯推理极限性能的，主要只有两类：

1. 是否能触发更优 attention backend  
2. 是否删掉了完整任务图中的某些大模块

### 6.2 共享模块上的理论判断

#### SAM2

- Backbone attention 仍然是 SDPA
- MemoryAttention 主图仍然近似官方
- `compile_image_encoder` 官方和 Ultralytics 都支持
- 唯一显著差异的 `TwoWayTransformer.Attention`，Ultralytics 还是从 SDPA 改成了手工 matmul-softmax

所以对共享 SAM2 核心模块而言：

> 理论上看不到 Ultralytics 更快的充分理由；反而这处 attention 改写更像潜在减分项

#### SAM3

- 官方保留 `use_fa3` / `flash_attn_func` / backend 选择器
- Ultralytics 简化为原生 `nn.MultiheadAttention` + 更少的 backend 特化

所以对共享 SAM3 image-side 图而言：

> 若环境允许，官方实现理论上更容易吃到高性能 attention backend，而不是反过来

### 6.3 非共享任务图上的影响

Ultralytics 之所以可能“更快”，更合理的解释是：

- 跑的不是官方同等完整的视频图
- 省掉了某些 memory bank / video predictor / multiplex 逻辑
- 走了更轻的 image-only 路线
- 或者走了外部 tracker + 单帧分割的工程拼装方案

这属于**任务图变小**，不是**共享核心算子图更优**。

---

## 7. 最终回答：A 还是 B？

### 明确结论

**A. Ultralytics 的底层实现本质上是“官方代码搬运后进行框架化改造、少量算子替换、功能裁剪与重装配”**

而不是：

**B. 对共享 SAM2/SAM3 核心网络进行系统性的深度重写，从而在数学和图编译层面带来稳定的纯推理加速红利**

### 更具体地说

Ultralytics 的“改动价值”主要体现在：

- 更统一的工程接口
- 更容易纳入其预测/训练/导出框架
- 更少的外部依赖和 backend 分支
- 只保留自己需要的功能子集

但这些改动：

- **不能直接推出 shared core graph 更快**
- 在 attention backend 上甚至可能**比官方更保守**

---

## 8. 对原始争议的最终解释

如果观察到：

> “同样的 SAM2 / SAM3 权重，Ultralytics 比官方快很多”

那么基于本次源码级比对，更可信的解释顺序应该是：

1. **两边没有在跑同一个任务图**
2. **官方那边没有正确开启 BF16 / `inference_mode` / compile / 适配的 flash backend**
3. **Ultralytics 跑的是裁剪后的 image-side 图，或外部 tracker 拼装方案**
4. 最后才轮到“Ultralytics 共享核心模块本身更快”

而第 4 点，在本次源码检查下，**没有得到支持**。

---

## 9. 一句话结论

**Ultralytics 在 SAM2/SAM3 上的底层实现并非逐字复制，但它的改写方向主要是工程整合、模块裁剪和可部署性统一；在共享核心网络算子图上，没有证据表明它做了能稳定提高纯推理极限性能的深层优化，反而在部分 attention 路径上它比官方更少利用高性能 backend。**
