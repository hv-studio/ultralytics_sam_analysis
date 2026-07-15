# SAM Official vs Ultralytics Performance Report

## TL;DR

这次实证结论可以先压缩成三句话：

1. “Ultralytics 明显快于官方 SAM2/SAM3 Tracker”这个说法，只有在把 **Ultralytics 顶层 `SAM(...)` 图像 predictor** 和 **官方视频 tracker** 混着比时才成立；这两个路径在源码层面并不是同一个任务。
2. 对 **SAM2** 而言，官方实现如果没按官方推荐打开 `torch.inference_mode()` 与 `torch.autocast("cuda", dtype=torch.bfloat16)`，确实会被拉开很大差距；仅把官方 SAM2 从 `fp32` 改成 `bf16`，纯推理阶段就提升了约 `3.78x`。
3. 对 **SAM3** 而言，在本次环境里并没有复现“Ultralytics 更快”；官方视频 tracker 可以稳定跑完，而 Ultralytics 顶层路径在原生 `1008` 分辨率上直接 OOM。

因此，这个现象的核心并不是“Ultralytics 对同一个视频 tracker 做了神奇加速”，而是：

- 一部分来自常见工程误用；
- 更大一部分来自 **比较对象不对等**。

## 1. 实验环境

- 工作目录：`study`
- Python：`3.12.12`
- PyTorch：`2.10.0+cu128`
- CUDA Runtime：`12.8`
- cuDNN：启用
- TF32：`matmul=True`, `cudnn=True`
- 实测 GPU：`NVIDIA GeForce RTX 4080 Laptop GPU`
- 显存：`11.57 GiB`

### 重要限制

用户描述里提到的是 RTX 4060，但当前实际 benchmark 运行设备不是 4060，而是 **RTX 4080 Laptop GPU 11.57 GiB**。  
因此，本文的 **绝对 FPS 数值不能直接外推到 4060**，但源码差异和相对结论依然有效。

## 2. Benchmark 方法论

基准脚本为 `benchmark_sam_trackers.py`，位于项目根目录。

### 2.1 统一设置

- 测试视频：`examples/demo_vehicle.mp4`
- 官方 SAM2/SAM3 使用同一批从该视频抽取出的 JPEG 帧：`examples/demo_vehicle_frames`
- SAM2 权重：`weights/sam2.1_hiera_tiny.pt`
- SAM3 权重：`weights/sam3.pt`
- 提示框：首帧上的同一目标框 `[(870, 285), (1275, 719)]`
- 每个 case 先做 `5` 帧 warm-up，再跑 `3` 次正式计时

### 2.2 计时拆分

脚本严格在关键位置调用 `torch.cuda.synchronize()`，并拆成以下阶段：

- `preprocess`
- `inference`
- `postprocess`
- `prompt`
- `e2e`
- `peak_vram_mb`

对应实现见：

- `benchmark_sam_trackers.py:68-85`
- `benchmark_sam_trackers.py:249-357`
- `benchmark_sam_trackers.py:374-478`
- `benchmark_sam_trackers.py:658-726`
- `benchmark_sam_trackers.py:803-840`

### 2.3 两类 Ultralytics 路径的区别

本次正式对比里，我刻意 benchmark 了一般最可能使用的 **Ultralytics 顶层默认路径**，也就是：

- `SAM2` 顶层 `task_map -> SAM2Predictor`
- `SAM3` 顶层 `task_map -> SAM3Predictor`

原因是源码明确表明顶层 `SAM(...).predict()` 并不会自动走 `SAM2VideoPredictor/SAM3VideoPredictor`：

- `ultralytics/ultralytics/models/sam/model.py:153-169`

这也是一般很容易“看起来更快”的根源之一。

## 3. 静态源码对比结论

## 3.1 官方 SAM2 视频 tracker 的关键工程路径

### 预处理和状态初始化

官方 `SAM2VideoPredictor.init_state()` 会：

- 一次性加载整段视频/整批帧；
- 建立 `inference_state`；
- 预热并缓存第 0 帧 backbone 特征。

代码位置：

- `sam2/sam2/sam2_video_predictor.py:41-99`

而 `load_video_frames_from_jpg_images()` 会：

- 先创建整段视频的 `float32` tensor；
- 逐帧 resize；
- 再整体搬到 GPU；
- 最后做均值方差归一化。

代码位置：

- `sam2/sam2/utils/misc.py:213-277`

这意味着官方 SAM2 的 `init_state()` 本身就是一笔比较重的 upfront 成本，尤其在本次只有 `11` 帧的短视频上会被明显放大。

### 推理优化开关

官方仓库自己就明确推荐：

- `torch.inference_mode()`
- `torch.autocast("cuda", dtype=torch.bfloat16)`

见：

- `sam2/README.md:141-157`

官方 benchmark 也默认开启 `bf16`，并且推荐 `vos_optimized=True`：

- `sam2/sam2/benchmark.py:20-33`
- `sam2/sam2/benchmark.py:72-81`

当 `vos_optimized=True` 时，官方会切到 `SAM2VideoPredictorVOS`，并打开 `compile_image_encoder=True`：

- `sam2/sam2/build_sam.py:100-141`

`SAM2VideoPredictorVOS` 进一步对多个核心模块执行 `torch.compile(mode="max-autotune")`：

- `sam2/sam2/sam2_video_predictor.py:976-1034`

### tracker 状态管理

官方 `propagate_in_video_preflight()` 会把用户交互产生的临时输出并入状态，并在必要时执行 memory encoder：

- `sam2/sam2/sam2_video_predictor.py:480-539`

这是完整视频 tracker 的合理开销，不是纯“逐帧图像分割”能等价覆盖的。

## 3.2 Ultralytics 顶层 SAM2 / SAM3 默认并不是视频 tracker

Ultralytics 顶层 `SAM.task_map` 的默认映射是：

- `SAM2 -> SAM2Predictor`
- `SAM3 -> SAM3Predictor`

而不是：

- `SAM2VideoPredictor`
- `SAM3VideoPredictor`

见：

- `ultralytics/ultralytics/models/sam/model.py:153-169`
- `ultralytics/ultralytics/models/sam/__init__.py:3-25`

这点非常关键，因为它直接决定了默认入口本质上是 **图像 predictor**。

### Ultralytics 的快路径来自什么

Ultralytics 基础 predictor 的预处理是逐帧做：

- `LetterBox / resize`
- CPU `ndarray -> torch.Tensor`
- 直接搬到 device
- 根据 `args.half` 决定 `half()` 还是 `float()`

见：

- `ultralytics/ultralytics/models/sam/predict.py:109-141`

模型初始化时，如果 `half=True`，会直接把整个模型 cast 到 FP16：

- `ultralytics/ultralytics/models/sam/predict.py:440-471`

对于顶层默认的 SAM2：

- `SAM2Predictor.get_model()` 构建的是图像 SAM 模型
- 不是官方视频 tracker

见：

- `ultralytics/ultralytics/models/sam/predict.py:686-725`

对于顶层默认的 SAM3：

- `SAM3Predictor.get_model()` 调用的是 `build_interactive_sam3(...)`
- 不是官方 `build_sam3_video_model(...)`

见：

- `ultralytics/ultralytics/models/sam/predict.py:2198-2209`
- `ultralytics/ultralytics/models/sam/build_sam3.py:258-320`

### Ultralytics 其实也有视频 predictor

Ultralytics 源码里确实存在：

- `SAM2VideoPredictor`
- `SAM3VideoPredictor`

并且 `SAM2VideoPredictor` 里还有主动裁剪历史 memory 的逻辑：

- `ultralytics/ultralytics/models/sam/predict.py:828-964`
- `ultralytics/ultralytics/models/sam/predict.py:1836-1853`

但这些类 **不会被顶层 `SAM.task_map` 默认选中**。

所以，如果说“我只是在 Ultralytics 里直接调 SAM 就快很多”，那么大概率比较到的是 **图像 predictor vs 官方视频 tracker**。

## 3.3 官方 SAM3 的视频路径比表面上更重

官方 SAM3 的视频推理不是一个轻量 wrapper，而是一个更完整的 video model：

- `build_tracker(...)` 构建 tracker
- `build_sam3_video_model(...)` 同时构建 detector + tracker

见：

- `sam3/sam3/model_builder.py:445-497`
- `sam3/sam3/model_builder.py:676-760`

`Sam3TrackerPredictor.init_state()` 也会显式加载整段视频并维护完整 `inference_state`：

- `sam3/sam3/model/sam3_tracking_predictor.py:56-136`

它的 box prompt 默认按相对坐标解释：

- `sam3/sam3/model/sam3_tracking_predictor.py:179-222`

本次 benchmark 已按这个接口要求把像素框换算成了相对坐标：

- `benchmark_sam_trackers.py:368-430`

另外，官方 SAM3 的视频帧缓存本身已经用 `float16` 存储：

- `sam3/sam3/model/io_utils.py:181-233`

这也解释了为什么本次实验里，给官方 SAM3 再包一层 `bf16 autocast` 后，并没有带来像 SAM2 那样显著的推理收益。

## 4. 实测结果

## 4.1 SAM2

说明：

- `official_*` 都是真正的视频 tracker
- `ultralytics_taskmap_*` 是 Ultralytics 顶层默认图像 predictor 路径
- 在 `ultralytics_taskmap_*` 中，为了让每帧都能分出同一个目标，脚本对每一帧都重新提供了同一个 box prompt；这再次说明它不是“首帧提示 + 时序传播”的 tracker 语义

相关实现：

- `benchmark_sam_trackers.py:296-357`
- `benchmark_sam_trackers.py:658-701`

| Case | 语义 | FPS | E2E ms/frame | Pre ms/frame | Infer ms/frame | Post ms/frame | Prompt ms/run | Peak VRAM MB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `official_fp32` | 官方视频 tracker，FP32 | 8.24 | 121.35 | 25.53 | 95.36 | 0.15 | 3.74 | 830 |
| `official_bf16` | 官方视频 tracker，`bf16 autocast` | 19.50 | 51.47 | 25.91 | 25.22 | 0.07 | 3.83 | 770 |
| `official_vos_bf16` | 官方视频 tracker，`bf16 + vos_optimized` | 20.64 | 49.61 | 21.37 | 27.89 | 0.09 | 5.23 | 680 |
| `ultralytics_taskmap_fp32` | Ultralytics 顶层图像 predictor，逐帧 box 提示 | 21.27 | 47.24 | 7.17 | 39.10 | 0.83 | 0.00 | 4799 |
| `ultralytics_taskmap_fp16` | Ultralytics 顶层图像 predictor，逐帧 box 提示 + FP16 | 41.16 | 24.58 | 5.72 | 18.19 | 0.54 | 0.00 | 2610 |

### SAM2 的关键观察

1. 官方 SAM2 从 `fp32` 切到 `bf16` 后，纯推理阶段从 `95.36 ms/frame` 降到 `25.22 ms/frame`，提升约 `3.78x`。  
   这说明如果在官方库里没有打开 `bf16 autocast`，那“官方明显更慢”几乎是必然的。

2. 在本次短视频场景下，`vos_optimized=True` 只把端到端从 `19.50 FPS` 提到 `20.64 FPS`，收益有限。  
   这不是因为源码没有优化，而更像是当前 tiny 模型 + 短视频 + 动态 shape 下，`torch.compile` 额外收益被摊薄了。  
   这里我把它视为 **基于运行日志的推断**：benchmark 期间 TorchInductor 明确提示动态 shape 触发了多次 CUDAGraph 录制。

3. Ultralytics 顶层默认路径在数值上确实更快，`41.16 FPS` 大约是官方 `official_vos_bf16` 的 `1.99x`。  
   但这不是同等语义对比。它的默认入口不是视频 tracker，而是逐帧图像 predictor。

4. 如果只看“纯网络阶段”，差距并没有端到端那么夸张：  
   `official_vos_bf16` 是 `27.89 ms/frame`，`ultralytics_taskmap_fp16` 是 `18.19 ms/frame`，差距约 `1.53x`。  
   端到端的 `~2x` 视觉冲击，被官方 `init_state()` 的整段视频加载/归一化 upfront 成本进一步放大了。

5. 显存上，Ultralytics 顶层 `fp16` 路径峰值约 `2.61 GB`，而官方 `official_vos_bf16` 约 `0.68 GB`。  
   换言之，它一边更快，一边却用了大约 `3.84x` 的显存，这再次说明两边的内部工作流并不对等。

## 4.2 SAM3

| Case | 语义 | 状态 | FPS | E2E ms/frame | Pre ms/frame | Infer ms/frame | Post ms/frame | Prompt ms/run | Peak VRAM MB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `official_fp32` | 官方视频 tracker | OK | 5.75 | 174.05 | 22.53 | 151.19 | 0.06 | 133.27 | 4688 |
| `official_bf16` | 官方视频 tracker + `bf16 autocast` | OK | 5.88 | 170.23 | 18.64 | 151.21 | 0.06 | 134.08 | 5318 |
| `ultralytics_taskmap_fp32` | Ultralytics 顶层图像 predictor | OOM | - | - | - | - | - | - | - |
| `ultralytics_taskmap_fp16` | Ultralytics 顶层图像 predictor + FP16 | OOM | - | - | - | - | - | - | - |

### SAM3 的关键观察

1. 本次环境中，官方 SAM3 视频 tracker 能稳定跑完，速度约 `5.8 FPS`。

2. 给官方 SAM3 外面包一层 `bf16 autocast` 后，端到端几乎没有改善，纯推理阶段基本不变。  
   结合源码看，这和官方 SAM3 的视频帧缓存已使用 `float16` 存储有关，但“为什么纯推理不提升”我没有足够证据进一步归因到单一算子层面，所以这里只下保守结论：  
   **在本机这套软件栈上，SAM3 不应默认假设 `bf16` 会像 SAM2 一样显著提速。**

3. Ultralytics 顶层 SAM3 路径在 `1008` 分辨率上，`fp32` 和 `fp16` 都在 warm-up 阶段 OOM。  
   因此，本次实验完全不能支持“Ultralytics SAM3 比官方 tracker 快很多”的说法。

## 5. 补充验证：Ultralytics 对等视频 predictor 并没有展现“更快”

为了避免“你只比了顶层默认入口，不够公平”这个质疑，我还额外做了一个探索性 probe：

- 直接实例化 Ultralytics 的 `SAM2VideoPredictor`
- 使用与主 benchmark 相同的视频和提示
- 开启 `half=True`

结果：在正式 run 中直接 OOM，错误落在

- `ultralytics/ultralytics/models/sam/modules/encoders.py:758`

也就是说，**Ultralytics 里真正更接近“视频 tracker 语义”的类，在这台 11.57 GiB GPU 上并没有表现出更好的工程可用性**。  
这进一步说明，一般观察到的“Ultralytics 远快于官方”，高度可疑地来自默认顶层图像 predictor 路径，而不是对等的视频 tracker 实现。

## 6. 最终结论：这是封装算法更高效，还是工程使用误区？

我的结论是：

### 6.1 对 SAM2

“Ultralytics 明显更快”这个现象 **可以复现**，但主要由两件事叠加造成：

1. **官方调用姿势不规范**  
   如果不用 `torch.inference_mode()` / `bf16 autocast`，官方 SAM2 会慢非常多。

2. **比较对象并不对等**  
   Ultralytics 顶层默认比较到的是图像 predictor，不是默认视频 tracker。  
   它没有和官方走相同的时序记忆传播语义。

所以，对于 SAM2，更准确的说法应是：

> Ultralytics 顶层默认入口在“逐帧图像分割”语义下会比官方视频 tracker 路径看起来更快；  
> 但如果把官方 SAM2 用对，性能差距会显著缩小，而这个差距并不能直接证明 Ultralytics 的视频 tracker 封装更高效。

### 6.2 对 SAM3

本次实验 **没有** 复现 “Ultralytics 比官方视频 tracker 更快”。  
相反，在当前环境中：

- 官方 SAM3 tracker 可以跑通；
- Ultralytics 顶层路径直接 OOM。

因此，至少在本机这套硬件/软件组合下，这个说法不成立。

## 7. 最佳实践建议

### 7.1 部署官方 SAM2 时

必须做：

- 使用 `torch.inference_mode()`
- 使用 `torch.autocast("cuda", dtype=torch.bfloat16)`
- 尽量复用 predictor 与 `inference_state`，不要每次交互都重新建模

建议做：

- 尝试 `vos_optimized=True`
- 但要单独 benchmark，因为 tiny 模型和短视频上未必有巨大收益
- 若 `torch.compile` 路径触发 CUDAGraph overwrite 错误，可在每次模型调用前显式调用 `torch.compiler.cudagraph_mark_step_begin()`

说明：

- 上一条是基于本次 PyTorch 2.10 实测得到的工程兼容建议，不是 SAM2 官方源码中的硬编码逻辑

### 7.2 部署官方 SAM3 时

- 不要想当然地把 SAM2 的经验平移到 SAM3
- 本次实验里 `bf16 autocast` 没带来显著推理加速
- 注意它的 box prompt 默认是相对坐标
- 预留更宽松的显存预算

### 7.3 评测 Ultralytics 时

要先问清楚你到底测的是哪条路径：

- 顶层 `SAM(...).predict()` / `task_map` 图像 predictor
- 还是 `SAM2VideoPredictor` / `SAM3VideoPredictor`

如果前者去对比官方视频 tracker，那么结论只能说明：

- “顶层图像接口更轻”

而不能说明：

- “Ultralytics 的视频 tracker 比官方实现更优”

## 8. 与本次结论最相关的源码证据

- 官方 SAM2 推荐 `bf16 + inference_mode`：`sam2/README.md:141-157`
- 官方 SAM2 benchmark 推荐 `vos_optimized=True`：`sam2/sam2/benchmark.py:20-33`, `sam2/sam2/benchmark.py:72-81`
- 官方 SAM2 `init_state()` 整段加载视频并缓存首帧特征：`sam2/sam2/sam2_video_predictor.py:41-99`
- 官方 SAM2 JPEG loader 使用 `float32` 存储和整体归一化：`sam2/sam2/utils/misc.py:213-277`
- 官方 SAM2 `vos_optimized=True` 切到编译版 predictor：`sam2/sam2/build_sam.py:100-141`
- 官方 SAM2 VOS 编译模块：`sam2/sam2/sam2_video_predictor.py:976-1034`
- Ultralytics 顶层默认 `task_map` 不是视频 predictor：`ultralytics/ultralytics/models/sam/model.py:153-169`
- Ultralytics 基础 predictor 预处理与 FP16 cast：`ultralytics/ultralytics/models/sam/predict.py:109-141`, `ultralytics/ultralytics/models/sam/predict.py:440-471`
- Ultralytics SAM2 默认是图像 predictor：`ultralytics/ultralytics/models/sam/predict.py:686-725`
- Ultralytics SAM2 视频 predictor 存在但不走默认入口：`ultralytics/ultralytics/models/sam/predict.py:828-964`
- Ultralytics SAM2 视频 predictor 有 memory pruning：`ultralytics/ultralytics/models/sam/predict.py:1836-1853`
- Ultralytics SAM3 默认构建的是 interactive image path：`ultralytics/ultralytics/models/sam/predict.py:2198-2209`, `ultralytics/ultralytics/models/sam/build_sam3.py:258-320`
- 官方 SAM3 视频模型是 detector + tracker 组合：`sam3/sam3/model_builder.py:445-497`, `sam3/sam3/model_builder.py:676-760`
- 官方 SAM3 tracker 的视频状态初始化与相对坐标 box 语义：`sam3/sam3/model/sam3_tracking_predictor.py:56-136`, `sam3/sam3/model/sam3_tracking_predictor.py:179-222`
- 官方 SAM3 视频帧缓存使用 `float16`：`sam3/sam3/model/io_utils.py:181-233`

## 9. 产出物

- 报告：`SAM_Official_vs_Ultralytics_Performance_Report.md`
- 基准脚本：`benchmark_sam_trackers.py`
- SAM2 结果：`benchmark_sam2_results.json`
- SAM3 结果：`benchmark_sam3_results.json`

