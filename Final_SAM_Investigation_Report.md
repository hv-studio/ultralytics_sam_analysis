# Final SAM Investigation Report

## Executive Summary

本次调查已经可以下最终结论：

> “Ultralytics 的 SAM2 视频追踪明显快于官方实现”是一个**伪命题**。  
> 它并不是来自底层网络的神奇加速，而是由三层工程错觉叠加造成的：

1. 官方路径若未正确开启 `torch.inference_mode()`、`torch.autocast("cuda", dtype=torch.bfloat16)`，会被严重低估。
2. 比较对象常被混淆为 **Ultralytics 顶层单帧 image predictor** 与 **官方 prompt-conditioned video tracker**，两者根本不是同一个任务。
3. Ultralytics 高层 `model.track(video)` 并没有切到 SAM2 或 SAM3 原生 video predictor，而是退化为 **逐帧 `segment_all` + BoT-SORT**；这条路径在真实 benchmark 下不仅不快，而且语义上也不等价。

本次调查的最终判断是：

- **底层算子图没有发生足以突破官方性能上限的质变。**
- **官方 SAM2 或 SAM3 被“工程配置不当”严重雪藏。**
- **Ultralytics 顶层 API 的“视频追踪感”主要是路由伪装，不是 SAM2 或 SAM3 原生视频记忆传播。**

换句话说，如果想做真正的 **Prompt-conditioned 视频实例分割**，应使用**官方视频 predictor**；如果只是想做 **检测框跟踪**，应直接上 detector + tracker，而不是误用高层 `SAM.track()`。

---

## 1. 实验环境与证据来源

本终极结论整合自以下三份已完成调查：

- [SAM_Official_vs_Ultralytics_Performance_Report.md](./SAM_Official_vs_Ultralytics_Performance_Report.md)
- [SAM_Ultralytics_Video_Routing_Analysis.md](./SAM_Ultralytics_Video_Routing_Analysis.md)
- [SAM_Core_Operator_Comparison.md](./SAM_Core_Operator_Comparison.md)

关键原始数据文件：

- [benchmark_sam2_results.json](./benchmark_sam2_results.json)
- [benchmark_sam3_results.json](./benchmark_sam3_results.json)
- [ultralytics_sam2_video_routing_analysis.json](./ultralytics_sam2_video_routing_analysis.json)

本次实际 benchmark 环境：

- Python：`3.12.12`
- PyTorch：`2.10.0+cu128`
- CUDA Runtime：`12.8`
- GPU：`NVIDIA GeForce RTX 4080 Laptop GPU`
- 显存：`11.57 GiB`

说明：

- 用户最初描述的是 RTX 4060，但当前实测设备并非 4060。  
- 因此，**绝对 FPS 不应直接外推到 4060**，但相对结论、API 路由结论、源码结论和工程规范结论依然成立。

---

## 2. 背景与最终裁决

待验证命题是：

> “在相同权重下，Ultralytics 的 SAM2/SAM3 视频追踪明显快于官方实现。”

经过完整的源码对比、分阶段 benchmark 和高层 API 路由逆向，本命题可以被正式否定：

### 最终裁决

- 若比较的是 **官方 video tracker** 与 **Ultralytics 顶层 image predictor**，这是**任务语义不对等**，结论无效。
- 若比较的是 **真正可随动的 Ultralytics 高层 `track(video)` 路线** 与 **官方 prompt video tracker**，则结果恰好相反：  
  **官方更快，且语义更正确。**
- 若仅看底层 `nn.Module` / 核心算子图，Ultralytics 也不存在能解释“纯网络推理极限更快”的深度重写。

因此，这个“Ultralytics 更快”的印象，本质上是一个由 **配置误用 + API 语义误读 + 错任务比较** 共同制造出来的工程幻觉。

---

## 3. 核心证据 1：算子同源性证明

这一部分回答最根本的问题：

> 如果 Ultralytics 真能对同一个 tracker 任务“快很多”，那底层网络算子图是否发生了质变？

答案是：**没有。**

### 3.1 SAM2：主体是移植与重组，不是深度提效重写

源码对比显示，Ultralytics 的 SAM2 共享核心模块总体属于：

- 官方代码移植
- 文件重组
- 少量工程化改写
- 局部实现风格调整

而不是“新拓扑、新算子、新融合”。

关键模块结论：

| 模块 | 结论 |
| --- | --- |
| Hiera Backbone | 官方与 Ultralytics 都使用 `F.scaled_dot_product_attention`，没有本质性提速重写 |
| FPN / ImageEncoder | 结构基本等价，主要差别是参数注入方式和文件组织 |
| MemoryEncoder / MemoryAttention | 主体前向结构几乎一致，改动主要是默认构造和代码风格 |
| SAM2Base / 视频记忆主图 | Ultralytics 基本沿袭官方视频记忆逻辑，不存在“轻量神改版” |

唯一真正显眼的算子差异，反而是 **Ultralytics 把 SAM2 `TwoWayTransformer.Attention` 从官方的 `scaled_dot_product_attention` 改写成了显式 `q @ k^T -> softmax -> @ v`**。

这说明两件事：

1. Ultralytics 确实不是逐字 copy-paste。
2. 但这个改写更像 **兼容性/可控性/导出友好** 改写，而不是更快的 fused attention 路线。

也就是说，在 SAM2 的共享核心图上，**没有发现 Ultralytics 具备“理论上更快”的底层理由**。

### 3.2 SAM3：官方反而保留了更多高性能 attention 后端

SAM3 的差异更能说明问题。

官方 SAM3：

- 保留 `use_fa3`
- 保留 `flash_attn_func`
- 保留 `AttentionType`
- 使用自定义 `MultiheadAttention`
- 保留更完整的 attention backend 选择器

Ultralytics SAM3：

- 在 `build_sam3.py` 里直接改用原生 `nn.MultiheadAttention`
- `sam3/` 子目录只保留 image-side 的 11 个模块
- 官方 `sam3/model/` 则有 37 个顶层模块

这意味着：

- Ultralytics SAM3 更像是**官方 image-side 子集的重装配版本**
- 它追求的是**框架统一、依赖简化、功能裁剪**
- 不是“完整同任务图下更快的底层实现”

### 3.3 没有发现“刻意提速”的系统证据

本次没有找到以下证据：

- 共享核心图里的 Conv-BN fusion
- 面向 TensorRT/ONNX 的显式算子融合
- 大规模把 `einsum` / 复杂张量逻辑改写成更快基础算子
- 通过重写 memory bank / video core 得到同语义更快图

相反，`einsum` 在多处仍被保留，`torch.compile` 也不是 Ultralytics 独有能力，官方原生已经支持。

### 小结

这条证据链直接排除了一个误解：

> Ultralytics 并没有在共享 SAM2/SAM3 核心网络上做出足以“突破官方物理上限”的深层算子级优化。

因此，任何“快很多”的现象，都必须优先从 **配置、任务图和路由语义** 去解释。

---

## 4. 核心证据 2：官方性能被雪藏的真相

第二条证据回答：

> 为什么很多工程师会觉得官方很慢？

答案非常直接：

> 因为官方若按错误姿势跑，确实会被严重低估。

### 4.1 SAM2 公平 benchmark

同一视频、同一权重、同一首帧框提示下，SAM2 的关键结果如下：

| Case | 语义 | Pre ms/frame | Infer ms/frame | Post ms/frame | E2E ms/frame | FPS | Peak VRAM MB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `official_fp32` | 官方 video tracker，未开 bf16 | 25.53 | 95.36 | 0.15 | 121.35 | 8.24 | 830.09 |
| `official_bf16` | 官方 video tracker，开启 `bf16 + inference_mode` | 25.91 | 25.22 | 0.07 | 51.47 | 19.50 | 770.46 |
| `official_vos_bf16` | 官方优化版 VOS tracker | 21.37 | 27.89 | 0.09 | 49.61 | 20.64 | 680.14 |
| `ultralytics_taskmap_fp16` | Ultralytics 顶层 image predictor，逐帧单图路线 | 5.72 | 18.19 | 0.54 | 24.58 | 41.16 | 2609.98 |

### 4.2 真相：官方不是慢，而是常被“错误配置”

从 `official_fp32` 到 `official_bf16`：

- 纯推理阶段从 `95.36 ms/frame` 降到 `25.22 ms/frame`
- 纯推理阶段提速约 **3.78x**
- 端到端 FPS 从 `8.24` 提升到 `19.50`

这说明：

> 只要不开 `bf16 + inference_mode`，官方 SAM2 就会被人为打残。

再看 `official_vos_bf16`：

- E2E 达到 `20.64 FPS`
- 峰值显存只有 `680.14 MB`

这已经足以说明，官方并不是“先天慢”，而是需要按官方推荐的工程姿势运行。

### 4.3 为什么 `ultralytics_taskmap_fp16` 看起来更快

`ultralytics_taskmap_fp16` 的 `41.16 FPS` 确实非常快，但必须强调：

> 这条路径不是视频 tracker。

它本质上是：

- 顶层 `task_map`
- 单帧 image predictor
- 逐帧 prompt/单图分割逻辑

也就是说，这个数值并不能拿来证明：

> “Ultralytics 的视频 tracker 比官方视频 tracker 快”

它只能证明：

> “Ultralytics 的单帧图像 predictor 很快”

这是完全不同的命题。

### 4.4 SAM3 的补充结论

SAM3 上更没有“Ultralytics 更快”的证据。

本次结果：

| Case | 结果 |
| --- | --- |
| `official_fp32` | `5.75 FPS` |
| `official_bf16` | `5.88 FPS` |
| `ultralytics_taskmap_fp32` | OOM |
| `ultralytics_taskmap_fp16` | OOM |

所以在本次环境下，SAM3 根本没有出现“Ultralytics 更快”的事实支撑。

### 小结

第二条证据说明：

> 官方性能被低估，并不是因为官方实现差，而是因为很多人根本没有按正确工程姿势去运行官方实现。

---

## 5. 核心证据 3：扒开 Ultralytics 的 API 伪装

这是整场调查里最“打脸”的部分。

问题的关键不是：

> “Ultralytics 是不是把官方 video predictor 包得更高效？”

而是：

> “用户以为自己在跑视频追踪时，Ultralytics 到底跑了什么？”

### 5.1 `model.predict(video)` 根本不是视频 tracker

逆向结果已经非常清楚：

- `SAM(...).predict(source=video)` 默认走的是 `SAM2Predictor`
- 它不会切到 `SAM2VideoPredictor`

而且当用户传 `bboxes=首帧框` 时：

- 只有第 0 帧真正用到了这个 box prompt
- 后续帧 prompt 被 `pop` 掉
- 之后退化为整帧 `segment_all`

这意味着：

> `predict(video, bboxes=...)` 不是 prompt-conditioned video tracking，  
> 而是“首帧有 prompt，后续逐帧全图自动分割”。

### 5.2 `model.track(video)` 也不是 SAM2 原生 tracker

高层 `track()` 的真实工作流是：

1. 第 0 帧用 `SAM2Predictor` 对首帧框做单帧分割
2. 从第 1 帧起，退化为逐帧 `segment_all`
3. 把每帧结果产生的 boxes 交给 **BoT-SORT**
4. 用外部 MOT tracker 维持 track id

也就是说：

> Ultralytics 高层 `track(video)` 的“追踪感”，不是来自 SAM2 的 memory bank，  
> 而是来自 **逐帧分割 + 外部 tracker**。

### 5.3 真实高层路线的性能：并不快，甚至非常慢

对“最符合小白直觉”的高层脚本：

```python
from ultralytics import SAM

model = SAM("weights/sam2.1_t.pt")
results = model.track(
    source="examples/demo_vehicle.mp4",
    bboxes=[870, 285, 1275, 719],
    half=True,
    stream=True,
    save=False,
    verbose=False,
)
```

实测结果如下：

| Case | 语义 | E2E ms/frame | FPS | Peak VRAM MB |
| --- | --- | ---: | ---: | ---: |
| `ultralytics_highlevel_track_fp32_default` | `SAM2Predictor + segment_all + BoT-SORT` | 1950.61 | 0.51 | 2709.81 |
| `ultralytics_highlevel_track_fp16` | `SAM2Predictor + segment_all + BoT-SORT + FP16` | 1022.25 | 0.98 | 1461.68 |
| `official_vos_bf16` | 官方 prompt-conditioned video tracker | 49.61 | 20.64 | 680.14 |

这意味着：

- 官方 `official_vos_bf16` 比 Ultralytics 高层 `track(..., half=True)` **快约 21.1x**
- Ultralytics 高层 `track(..., half=True)` 的延迟比官方 **慢约 20.6x**

所以一旦比较的真是“能跟着视频跑”的路线，结论会完全倒过来：

> **官方快很多，不是 Ultralytics 快很多。**

### 5.4 更致命的问题：它还没真正跟住同一个目标

这条高层 `track()` 路线不仅慢，而且语义上也没忠实复现官方 prompt tracker。

与官方目标 mask 对齐后的结果：

- 持久 track 的平均 IoU：`0.0848`
- 第 0 帧 IoU：`0.9193`
- 第 1 帧后基本快速掉到接近 `0`

这说明：

> 高层 `track(video, bboxes=...)` 只是在第一帧看起来像“跟住了”，  
> 后续很快就丢失了 prompt 语义。

也就是说，它既：

- **不快**
- **也不等价**

这已经是对“Ultralytics 高层视频追踪更强更快”最直接的反证。

### 小结

第三条证据把整个谜团彻底拆穿：

> Ultralytics 高层 API 的“视频追踪”外观，实际上是 `segment_all + BoT-SORT` 伪装出来的，不是 SAM2 原生视频 prompt tracker。

---

## 6. 三层工程错觉是如何叠加成“伪命题”的

到这里，整个错觉链条已经完整了：

### 错觉 1：官方没有开启正确推理配置

- 没开 `inference_mode`
- 没开 `bf16 autocast`
- 没开 `vos_optimized` / compile

后果：

- 官方 SAM2 被误打成“很慢”

### 错觉 2：把 image predictor 当成了 video tracker

- 拿 `Ultralytics task_map / predict(video)` 去对比官方视频 tracker

后果：

- 把“单帧逐图分割”当成了“视频追踪”

### 错觉 3：把 `track()` 的外部 tracker 伪装误认为 SAM2 视频记忆传播

- 高层 `track()` 只是 `segment_all + BoT-SORT`
- 既不快，也不保持 prompt 语义

后果：

- 用户以为自己跑的是“Ultralytics 视频 tracker”
- 实际上跑的是“逐帧分割 + 外部 MOT”

### 最终结果

这三层错觉叠加后，就很容易得出一个完全错误的结论：

> “Ultralytics 的 SAM2 视频追踪比官方快得多”

而事实是：

> 官方被错误配置拖慢了；Ultralytics 快的那条路不是 tracker；真正能随动的高层 `track()` 路线反而极慢且语义错误。

---

## 7. 团队工程规范建议

这一节直接给出可执行规范，避免团队以后再重复踩坑。

### 7.1 如果目标是“高质量 Prompt 视频分割 / 视频实例分割”

应使用：

- **官方 SAM2 `SAM2VideoPredictor` / `SAM2VideoPredictorVOS`**
- 对 SAM3，则使用其**官方视频 model / predictor**，而不是 image-only 顶层封装

推荐运行姿势：

- `torch.inference_mode()`
- `torch.autocast("cuda", dtype=torch.bfloat16)`
- 长生命周期服务可考虑 `vos_optimized=True` 或 compile 路线
- benchmark 时必须统一 warm-up、`torch.cuda.synchronize()`、提示语义和输入分辨率

原因：

- 只有官方视频 predictor 才真正维护 prompt-conditioned memory/state
- 只有它语义上等价于“视频追踪分割”

### 7.2 如果目标只是“检测框跟踪 / MOT”

不要使用：

- 高层 `SAM.track(video)` 作为通用 box tracker

应使用：

- **专用 detector + tracker**
- 例如 `YOLO + ByteTrack`
- 或 `YOLO + BoT-SORT`

原因：

- 这类任务本质是目标检测/关联，不需要用 SAM 做逐帧全图分割
- 直接用 detector + MOT 会更简单、更稳定、也更快

### 7.3 如果只是想做“逐帧图像分割”

可以使用：

- Ultralytics 顶层 `SAM(...).predict(video)`

但必须在团队内明确标注：

- 这是**逐帧单图分割**
- **不是视频 tracker**
- **不保证跨帧目标身份和 prompt 语义持续性**

### 7.4 团队 benchmark 规范

以后凡是讨论“谁更快”，必须先满足四个前提：

1. **比较的是同一个任务语义**
2. **使用同一权重、同一 prompt、同一输入分辨率**
3. **统一精度、推理上下文和 compile 配置**
4. **拆开前处理 / 纯推理 / 后处理 / 端到端时间**

否则 benchmark 结论一律不应进入技术决策。

---

## 8. 最终结论

本次工程排雷任务可以正式收尾。

最终、一锤定音的结论如下：

> Ultralytics 并没有在 SAM2/SAM3 的共享核心网络上做出足以解释“视频追踪大幅快于官方”的底层提效。  
> 所谓“更快”，本质上来自：
> 1. 官方路径未正确开启原生 PyTorch 推理优化；
> 2. 顶层 API 语义被误读，把 image predictor 当成了 video tracker；
> 3. Ultralytics 高层 `track()` 实际退化为极慢的 `segment_all + BoT-SORT`，既不快，也不保持正确的 prompt 语义。

因此，对团队的正式结论应当是：

- **如果要真正做 Prompt-conditioned 视频实例分割，请使用官方视频 predictor。**
- **如果只做目标检测框追踪，请使用 detector + MOT tracker。**
- **不要再把 Ultralytics 顶层 `SAM.predict()` 或 `SAM.track()` 误认为官方 SAM2/SAM3 视频 tracker 的高效替代品。**

这场争议到此可以定案：

> “Ultralytics SAM2 视频追踪比官方快得多”并非真实算法优势，而是一个由工程配置不当与 API 语义误用共同制造出来的错觉。
