# SAM Ultralytics Video Routing Analysis

## TL;DR

这次追查把“最终谜团”基本钉死了：

1. `SAM('weights/sam2.1_hiera_tiny.pt')` 这句按字面其实就跑不起来。Ultralytics 顶层 `SAM` 只认 `sam2.1_t.pt / sam2.1_s.pt / ...` 这类固定后缀名，不认官方原始文件名。
2. `model.predict(source='video.mp4', ...)` 不会切到 `SAM2VideoPredictor`。它始终走的是 `SAM2Predictor` 的逐帧图像分割路径。
3. `model.track(source='video.mp4', ...)` 也不会切到 `SAM2VideoPredictor`。它走的是 `SAM2Predictor + BoT-SORT` 的外部 tracking 组合。
4. 当你给 `model.track(..., bboxes=首帧框)` 一个初始 box 时，只有第 0 帧真正使用了这个 prompt；后续帧因为 prompt 被 `pop` 掉，会退化成 `segment_all`，再把每帧分出来的 boxes 交给 BoT-SORT 关联 ID。
5. 这条“高层看起来会追踪”的真实路径并不快。实测 `fp16` 也只有 `0.98 FPS`，比上次官方 `official_vos_bf16` 的 `20.64 FPS` 慢了约 `21.1x`。
6. 更关键的是，它在本视频上并没有忠实复现官方 prompt tracker 的目标语义。以首帧同一 box 初始化后，高层 `track()` 的持久 track id 与官方目标 mask 的平均 IoU 只有 `0.0848`，第 1 帧后几乎迅速掉到 `0`。

结论非常明确：

> Ultralytics 的顶层 `SAM(...).track(video)` 之所以“能看起来像在追踪”，不是因为它偷偷启用了 SAM2 原生视频 tracker，  
> 而是因为它把逐帧 SAM 分割结果当检测框喂给了 BoT-SORT。  
> 这条路既不快，也不等价于官方 prompt-conditioned video tracker。

## 1. 本次新增产出

- 复现脚本：[analyze_ultralytics_sam2_video_api.py](./analyze_ultralytics_sam2_video_api.py)
- 结果 JSON：[ultralytics_sam2_video_routing_analysis.json](./ultralytics_sam2_video_routing_analysis.json)

## 2. 第 1 步：逆向工程高层 API 的真实路由

## 2.1 `SAM('weights/sam2.1_hiera_tiny.pt')` 实际会报错

Ultralytics 顶层 `SAM` 最终调用的是 `build_sam()`，它只根据 checkpoint 文件名后缀做匹配：

- `sam2_t.pt`
- `sam2_s.pt`
- `sam2_b.pt`
- `sam2_l.pt`
- `sam2.1_t.pt`
- `sam2.1_s.pt`
- `sam2.1_b.pt`
- `sam2.1_l.pt`

源码：

- `ultralytics/ultralytics/models/sam/build.py:335-363`

所以你问题里假设的：

```python
model = SAM("weights/sam2.1_hiera_tiny.pt")
```

按源码和实测都不会成功。  
本次分析脚本里的 loading probe 已经证实这一点：

- `weights/sam2.1_hiera_tiny.pt` -> `FileNotFoundError`
- `weights/sam2.1_t.pt` -> 正常加载

这意味着如果真走顶层 `SAM(...)`，使用的权重路径名大概率是 Ultralytics 支持的 alias，而不是官方原始权重名。

## 2.2 `model.predict(video)` 走的是 `SAM2Predictor`，不是 `SAM2VideoPredictor`

顶层 `SAM.task_map` 对 `sam2` 的默认映射仍然是：

- `segment -> SAM2Predictor`

源码：

- `ultralytics/ultralytics/models/sam/model.py:153-169`

`SAM.predict()` 只是把 prompts 打包后转发给通用 `Model.predict()`：

- `ultralytics/ultralytics/models/sam/model.py:85-109`
- `ultralytics/ultralytics/engine/model.py:479-537`

而 `Model.predict()` 创建 predictor 时会用 `task_map["segment"]["predictor"]`，也就是 `SAM2Predictor`。

因此：

```python
model = SAM("weights/sam2.1_t.pt")
model.predict(source="examples/demo_vehicle.mp4", ...)
```

不会切到 `SAM2VideoPredictor`。

## 2.3 `model.track(video)` 也不是 `SAM2VideoPredictor`

`Model.track()` 没有 SAM 特判。它做的事情只有三步：

1. 注册 tracker callback
2. 把 `mode` 改成 `track`
3. 仍然调用 `self.predict(...)`

源码：

- `ultralytics/ultralytics/engine/model.py:539-580`

tracker 注册逻辑来自：

- `ultralytics/ultralytics/trackers/track.py:18-116`

默认 tracker 是：

- `botsort.yaml`

配置位置：

- `ultralytics/ultralytics/cfg/default.yaml:133-134`
- `ultralytics/ultralytics/cfg/trackers/botsort.yaml`

而且默认：

- `tracker_type: botsort`
- `with_reid: False`

也就是说，高层 `track()` 用的是 **BoT-SORT，但不启用 ReID**。

## 2.4 真正“视频 prompt tracking”在 Ultralytics 里是另一套 API

Ultralytics 文档自己把两条路分得很清楚：

- 顶层 `SAM(...)` 用于普通 image/video inference
- 真正“Segment Video and Track objects”用的是 `SAM2VideoPredictor`

文档位置：

- `ultralytics/docs/en/models/sam-2.md:175-225`

这和源码结论完全一致：  
**如果用户只写 `model = SAM(...); model.predict(...) / model.track(...)`，他没有走到原生 `SAM2VideoPredictor`。**

## 3. `predict(video, bboxes=...)` 为什么看起来还能“处理视频”

## 3.1 prompt 只在第一帧生效

`SAM2Predictor.inference()` 的第一步就是从 `self.prompts` 里 `pop` 掉：

- `bboxes`
- `points`
- `masks`
- `labels`

源码：

- `ultralytics/ultralytics/models/sam/predict.py:196-205`

如果当前帧没有 prompt，它就直接调用：

- `self.generate(im, ...)`

也就是整帧 `segment_all`。

而 `generate()` 本身就是一整套自动 mask generation 流程：

- 点网格采样
- 多 mask 提案
- 稳定性筛选
- NMS

源码：

- `ultralytics/ultralytics/models/sam/predict.py:329-438`

本次 route probe 的实测结果也和源码完全一致：

`model.predict(source=video, bboxes=首帧框, half=True)` 前 11 帧输出数量是：

`[1, 4, 4, 5, 4, 8, 6, 4, 11, 9, 6]`

这说明：

- 第 0 帧只有 1 个目标，确实用了 prompt
- 从第 1 帧开始已经退化成 `segment_all`

所以：

> `predict(video, bboxes=首帧框)` 不是“带记忆的视频 tracking”，而是“首帧 prompt + 后续逐帧全图自动分割”。

## 4. `track(video, bboxes=...)` 为什么看起来像在追踪

## 4.1 真实机制

高层 `track()` 在本项目中的真实工作流是：

1. 第 0 帧，`SAM2Predictor` 用 box prompt 做单帧分割
2. 从第 1 帧开始，prompt 已被消费完，predictor 退化成 `segment_all`
3. 每帧 postprocess 后都会生成 `Results(boxes, masks, ...)`
4. `on_predict_postprocess_end()` 把这些 boxes 交给 BoT-SORT
5. BoT-SORT 返回 track ids，并按关联结果重排 `result[idx]`
6. 新 boxes 回写到结果里，masks 顺序跟着重排

关键源码：

- prompt 被消费：`ultralytics/ultralytics/models/sam/predict.py:196-205`
- tracker 回调更新结果：`ultralytics/ultralytics/trackers/track.py:71-100`

这就是“单帧 predictor 为什么能完成视频 tracking”的答案：

> 它不是靠 SAM2 的 memory bank 在追踪，  
> 而是靠每帧重新分割，再用外部 MOT tracker 去维持 boxes 的时序身份。

## 4.2 本视频上的运行证据

`model.track(source=video, bboxes=首帧框, half=True)` 前 11 帧得到的检测数和 ids 为：

- counts: `[1, 1, 2, 2, 2, 4, 6, 4, 4, 6, 5]`
- ids:
  - frame 0: `[1]`
  - frame 1: `[1]`
  - frame 2: `[1, 2]`
  - frame 5: `[1, 2, 10, 11]`
  - frame 10: `[1, 2, 16, 17, 12]`

这和“外部 tracker 逐步引入更多 track id”的行为完全一致。

## 5. 第 2 步：真实场景的性能再验证

## 5.1 真实高层脚本

本次最符合“小白工程师直觉”，同时又确实能输出带 track id 的高层脚本是：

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

for r in results:
    ...
```

这里的“tracking 机制”不是 SAM2 原生 tracker，而是：

- `SAM2Predictor`
- `segment_all`
- `BoT-SORT`

## 5.2 实测性能

对同一条高层 `track(video, bboxes=...)` 路线，我分别测了默认 `fp32` 和 `half=True`：

| Case | 语义 | FPS | E2E ms/frame | Pre ms/frame | Infer ms/frame | Post ms/frame | Tracker Overhead ms/frame | Peak VRAM MB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ultralytics_highlevel_track_fp32_default` | `SAM2Predictor + segment_all + BoT-SORT` | 0.51 | 1950.61 | 3.29 | 1929.08 | 0.35 | 17.88 | 2709.81 |
| `ultralytics_highlevel_track_fp16` | `SAM2Predictor + segment_all + BoT-SORT + FP16` | 0.98 | 1022.25 | 3.06 | 1000.88 | 0.33 | 17.98 | 1461.68 |
| `official_vos_bf16` | 官方 SAM2 prompt video tracker | 20.64 | 49.61 | 21.37 | 27.89 | 0.09 | N/A | 680.14 |

对比结论：

- 官方 `official_vos_bf16` 的 FPS 是高层 `track(..., half=True)` 的约 `21.1x`
- 高层 `track(..., half=True)` 的端到端延迟是官方的约 `20.6x`

也就是说：

> 一旦真的用上能“随视频跑”的 Ultralytics 高层 API，结论会完全反过来。  
> 不是 Ultralytics 更快，而是官方优化版快得多。

## 5.3 慢在哪里

最关键的不是 tracker 开销，而是 `segment_all` 本身。

在 `fp16` 版本里：

- `inference_ms_per_frame`: `1000.88 ms`
- `tracker_overhead_ms_per_frame`: `17.98 ms`

tracker 只占总时延的一小部分，真正的瓶颈是：

- 每一帧都在跑 `generate()`

所以这条路的代价不是“多了一点 ByteTrack 开销”，而是：

> 你为了得到看起来像 tracking 的输出，实际上把问题退化成了“每帧做一次全图自动分割”。

## 6. 语义验证：它真的在追踪同一个目标吗？

为了避免只看速度不看语义，我额外做了一个对齐验证：

- 参考目标：官方 SAM2 `bf16` tracker，用同一个首帧 box 传播得到的目标 mask
- 对比对象：Ultralytics 高层 `track(..., bboxes=首帧框, half=True)` 里第一个 track id

结果：

- frame 0: IoU = `0.9193`
- frame 1: IoU = `0.0059`
- frame 2: IoU = `0.0034`
- frame 3: IoU = `0.00025`
- frame 5-10: IoU = `0.0`
- mean IoU = `0.0848`

更强的一点是：

- 每一帧里“与官方目标最接近”的 mask 也是同一个 `track_id=1`
- 但这个最佳 IoU 在第 1 帧后也几乎迅速降到 `0`

这说明在这个视频上：

> 高层 `track(..., bboxes=...)` 不只是“ID 漂移了”，  
> 而是从第 1 帧开始，它输出的 masks 就已经不再对应官方 tracker 的那个目标。

## 7. 对反常现象的最终解释

现在可以把所有可能性分开说清楚：

### 情况 A：用的是 `model.predict(video)` 或 `model(video)`

那么它没有 tracking，只是在逐帧分割：

- 如果没给 prompt，就是每帧 `segment_all`
- 如果只给了首帧 prompt，那么只有第一帧用 prompt，后面还是 `segment_all`

这种情况不应被解释为“视频 tracker 更快”。

### 情况 B：用的是 `model.track(video)`

那么它的 tracking 来自：

- `SAM2Predictor`
- 每帧分割
- `BoT-SORT`

这条路的确能产出带 id 的结果，但它：

- 不是 SAM2 原生视频 tracker
- 性能远慢于官方优化版
- 在本视频上也没有忠实保持首帧 prompt 所定义的目标语义

### 情况 C：用的是 `SAM2VideoPredictor`

这才是 Ultralytics 里真正和官方视频 tracker 最接近的路径。  
但它不是你在问题里描述的“极简顶层 `SAM(...).predict/track` 调用”。

## 8. 最终结论

这轮追加研究后的最终结论是：

1. Ultralytics 顶层 `SAM(...).predict/track` 不会偷偷路由到 `SAM2VideoPredictor`。
2. 顶层 `track()` 的“视频追踪”能力来自 `SAM2Predictor + BoT-SORT`，不是来自 SAM2 memory-based video propagation。
3. 这条高层真实可用路线在本机上并不快，反而比官方 `official_vos_bf16` 慢约 `21x`。
4. 它在本视频上也没有正确延续首帧 prompt 所定义的目标语义。
5. 因此，如果真的观察到“Ultralytics 比官方 SAM2 tracker 快很多，而且还能正确随动分割”，那么最值得优先怀疑的不是“Ultralytics 高层 API 有神秘加速”，而是：

- 使用的不是顶层 `SAM(...).track` 这条真实路由
- 或者比较对象、权重命名、输入提示方式并不等价
- 或者当时看的只是可视化观感，而不是严格按同一目标语义做逐帧核验

## 9. 最推荐的后续工程建议

- 如果目标是 **严格的 prompt-conditioned 视频实例分割**，请直接用官方 SAM2 tracker，或 Ultralytics 明确暴露的 `SAM2VideoPredictor`，不要把顶层 `SAM(...).track` 误当成等价替代。
- 如果目标只是 **无 prompt 的视频对象分割 + MOT 风格 ID 维持**，那 `SAM(...).track` 可以作为工程捷径，但它的本质是“分割 + 外部 tracker”，不是 SAM2 原生 tracker。
- 如果后续还要做更严谨的对比，建议把对比对象拆成三类：
  - 官方 `SAM2VideoPredictor`
  - Ultralytics `SAM2VideoPredictor`
  - Ultralytics 顶层 `SAM(...).track`

这三者语义和成本都不一样，不能再混在一起比较。

