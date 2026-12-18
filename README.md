# VisionPilot-R1: Multi-Tool "Thinking with Images" via Cold-Start SFT and Multi-Turn DAPO

<p align="center">
  <img src="https://img.shields.io/badge/Base_Model-Qwen2.5--VL--7B--Instruct-blue" alt="Base Model"/>
  <img src="https://img.shields.io/badge/Task-High--Res_%26_Degraded_Visual_Reasoning-purple" alt="Task"/>
  <img src="https://img.shields.io/badge/Method-Multi--Tool_Visual_Agent_%2B_SFT_%2B_Composite_Reward_%2B_DAPO-teal" alt="Method"/>
  <img src="https://img.shields.io/badge/Framework-ms--swift_%2B_vLLM-orange" alt="Framework"/>
  <img src="https://img.shields.io/badge/License-Apache_2.0-lightgrey" alt="License"/>
</p>

**VisionPilot-R1** 是一个面向**高分辨率图像细粒度理解与复杂退化视觉推理**的多模态 Agentic Reinforcement Learning（强化学习）开源项目。

当人类看一张 4K/8K 超高清街景图、密密麻麻的论文图表、倒置的路牌或光线昏暗的监控画面时，不会只扫一眼就盲猜，而是会**把倒着的图先转正、把暗处调亮、再凑近放大关键细节**。本项目基于 `Qwen2.5-VL-7B-Instruct` 与 [DeepEyes](https://arxiv.org/abs/2505.14362)（ICLR 2026）“Thinking with Images（以图思考）”范式，通过**多视觉工具扩展、难例提纯与零泄漏多阶段数据工程、连续复合过程奖励以及 Multi-Turn DAPO 优化**，教会多模态大模型像人类一样按需调用多种视觉工具、在多轮“思考 → 调工具看新图 → 推理作答”的闭环中精准定位视觉证据并抑制幻觉。

---

## 一、任务背景与评测基准（What Task & Benchmarks）

### 1. 我们解决什么问题？

传统多模态大模型（MLLM）在面对真实高分辨率或退化图像时存在两大瓶颈：
1. **全局缩放丢失关键细节**：将 4K / 8K 图像直接压缩进有限视觉 Token 后，远处路牌文字、图表图例数字或微小目标往往被压缩到仅剩几个像素，模型只能依赖语言先验“硬猜”，产生视觉幻觉。
2. **单一裁剪工具无法应对真实干扰**：现有视觉工具 Agent（如原版 DeepEyes）仅支持单一局部裁剪（`zoom_in`），遇到**图像旋转/倒置**、**暗光过暗**、**低对比度起雾**或**画面模糊**时，单纯放大并不能让目标变得可读。

### 2. 评测基准一览（Evaluated Benchmarks）

为了全面检验模型在**超高分辨率细节搜索、跨目标空间推理、图像方向校正与画质退化恢复**四大维度的真实能力，我们在以下 5 个公开与专项视觉基准上采用完全统一的评测协议（`max_pixels = 16384×28×28`、`temperature = 0`、`max_turns = 5`）进行测试：

| 评测基准 | 题目数 | 来源与任务内容 | 核心考察能力 |
| :--- | :---: | :--- | :--- |
| **[V\* Bench](https://huggingface.co/datasets/craigwu/vstar_bench)** | 191 | 公开高分细粒度视觉搜索基准，包含 `direct_attributes`（细小物体属性）与 `relative_position`（目标相对空间位置），附带 COCO 真值目标框 | 极小目标的精准视觉检索与定位精度（额外统计首轮/最大裁剪框 `IoU` 与多轮定位漂移率） |
| **[HR-Bench 4K](https://huggingface.co/datasets/DreamMr/HR-Bench)** | 800 | 公开 4K 超高分辨率视觉问答基准，涵盖 `single`（单目标细节识别，400 题）与 `cross`（跨目标关系推理，400 题） | 4K 分辨率下的局部细节放大与多目标综合判断 |
| **[HR-Bench 8K](https://huggingface.co/datasets/DreamMr/HR-Bench)** | 800 | 公开 8K 极限分辨率视觉问答基准（`single` 400 题 + `cross` 400 题） | 8K 极限画面下的坐标回映射精度与长距离视觉搜索 |
| **`HR-OCR-Rot`**（自建专项） | 300 | 旋转文字与科研图表问答基准，顺时针旋转 `90° / 180° / 270°` 严格各 100 题（150 题留出 ArxivQA 图表 + 150 题方向无歧义 `HR-Bench 4K` 文本/属性题） | 精确判断图像朝向、调用 `rotate_image` 摆正，并衔接 `zoom_in` 完成二跳细读 |
| **`LowLight-Blur`**（自建专项） | 240 | 光度与清晰度退化视觉问答基准，`dark`（暗光）/ `low_contrast`（低对比起雾）/ `blur`（模糊）各 80 题，无损 PNG 保存（115 题 `V*` 保留真值框 + 125 题互斥 `HR-Bench 4K`） | 自动诊断画质退化类型，精准路由 `enhance_crop`（`brighten / clahe / sharpen`）恢复细节 |

---

## 二、核心贡献（Core Contributions）

1. **多视觉工具扩展与多工具协同（Multi-Tool Visual Suite）**：在原版 DeepEyes 仅支持单一局部裁剪（`image_zoom_in_tool`）的基础上，新增 **图像旋转校正（`rotate_image`）** 与 **多模式画质增强（`enhance_crop`，支持暗光提亮 `brighten`、低对比度去雾 `clahe` 与模糊锐化 `sharpen`）** 两类工具（纯 PIL/OpenCV，CPU 毫秒级执行、零显存占用），并支持“先旋转/增强 → 再局部放大”的多工具自由串联。
2. **难例提纯与零泄漏多阶段数据构造流水线（Data Curation & Multi-Stage Synthesis）**：围绕 47k 母池设计了三层 UID 防泄漏隔离机制、基座 `pass@4` 难例提纯、拒绝采样构造 7 类多工具+自纠错 Cold-Start SFT 轨迹，以及含 15% 均衡旋转/无损退化分片的多工具 RL 语料，同时构建严格与训练集互斥的 `HR-OCR-Rot` 与 `LowLight-Blur` 专项基准。
3. **连续复合过程奖励与分级验证器（Composite Process Reward + Hybrid Verifier）**：针对原版二值工具奖励诱发的“疯狂刷轮数、重复裁剪同一区域、正立图乱旋转”等 Reward Hacking 现象，提出带等效步数 $k_{\text{eff}}$ 衰减、裁剪几何与工具匹配过程分、以及滥用硬惩罚 $P_{\text{invalid}}$ 的连续复合奖励；配合本地 CPU 规则/`math_verify` + 远端纯文本 Judge 兜底的分级验证器，摆脱对 8 卡本地 72B 裁判模型的依赖。
4. **Multi-Turn DAPO 多轮强化学习优化**：针对多轮视觉 RL 中 Vanilla GRPO 暴露的后期 `55.0%` 零方差无效组浪费与策略熵坍塌问题，引入 **Clip-Higher + Dynamic Sampling + Token-Level Policy Gradient Loss + Overlong Filtering**，将无效组浪费压降至 **`1.10%`（`-97.5%`）**、组内梯度信号翻倍、策略熵稳控在 `0.1630`，在轻量化 LoRA（`r=32`，冻结 ViT/Aligner）条件下即可在 `HR-Bench 4K`、`HR-Bench 8K`、`HR-OCR-Rot`、`LowLight-Blur` 等基准上追平乃至超越 32×H100 全参官方 `DeepEyes-7B`。

---

## 三、方法与系统设计（Method）

### 3.1 整体实验演进路线

所有实验严格从同一原始基座 **`Qwen2.5-VL-7B-Instruct`** 出发，以单变量递进消融的方式逐层验证每个模块的有效性（SFT 与 RL 两阶段衔接严格执行“先 Merge SFT LoRA → 再挂载新 LoRA”规范，避免梯度干扰）：

```mermaid
flowchart TD
    Base["统一原始基座: Qwen2.5-VL-7B-Instruct"]

    Base --> Exp1["对照线 A · Exp-1<br/>零冷启动 GRPO (单工具 + 原版二值奖)<br/>暴露小批零冷启动工具调用坍塌与格式学习缓慢"]

    Base --> Exp2["主线 Step 1 · Exp-2<br/>4,680 条多工具+自纠错 LoRA SFT → Merge LoRA<br/>打通三工具调用、多工具串联与 99.7% 格式合规"]

    Exp2 --> Exp3["消融 1 · Exp-3<br/>+ 原版二值条件奖励 Vanilla GRPO<br/>暴露刷轮膨胀 (2.20轮)、4K重复裁剪 (49.4%) 与误旋转"]

    Exp2 --> Exp4["消融 2 · Exp-4<br/>+ 连续复合过程奖励 Vanilla GRPO<br/>彻底根治 Hacking，暴露后期 55% zero_std 与熵坍塌"]

    Exp2 --> Exp5["最终模型 · Exp-5 (VisionPilot-R1)<br/>+ 同复合奖励 + Multi-Turn DAPO<br/>zero_std 压至 1.1%，全部 5 个基准相对 Exp-4 全面提升"]
```

### 3.2 多视觉工具扩展与使用方式（[visual_tools.py](src/tools/visual_tools.py)）

原版 DeepEyes 只提供单一的局部裁剪放大工具 `image_zoom_in_tool`，无法应对图像倒置、侧躺、暗光或模糊等真实干扰。我们在其基础上扩展了 **`rotate_image`** 与 **`enhance_crop`** 两类新工具，组成三类正交的轻量视觉工具集（全部基于纯 PIL / OpenCV 在 CPU 毫秒级执行，不占用额外 GPU 显存）：

| 工具名称 | 来源 | 调用参数 | 适用场景与底层实现 |
| :--- | :---: | :--- | :--- |
| **`image_zoom_in_tool`** | 继承自 DeepEyes<br>（修复高分坐标回映射） | `bbox_2d: [x1, y1, x2, y2]`<br>`label: str`（可选） | **高分辨率小目标放大**：将模型在缩放视角下输出的坐标像素级回映射到原生 4K/8K 高清图上裁剪放大，看清远处路牌、微小物体与图表细字 |
| **`rotate_image`** | **新增工具** | `angle ∈ {90, 180, 270}` | **旋转/倒置图像校正**：按顺时针旋转整图（90° / 180° / 270°），摆正侧躺或倒置的街景、文档与科研图表，支持多轮旋转累加纠偏 |
| **`enhance_crop`** | **新增工具** | `mode ∈ {"brighten", "clahe", "sharpen"}`<br>`bbox_2d: [x1, y1, x2, y2]`（可选） | **退化画质恢复（支持局部/全图双模式）**：<br>• `brighten`：分位归一化 + Gamma 提亮，恢复暗光/逆光细节<br>• `clahe`：LAB 空间 L 通道自适应对比度拉伸 + CLAHE 与色度恢复，去除起雾/泛白<br>• `sharpen`：高斯反锐化掩模 + 对比度增强，强化模糊文字与边缘<br>传入 `bbox_2d` 时一步完成“局部裁剪 + 增强”；省略 `bbox_2d` 时对整图增强 |

#### 工具如何调用？（交互协议与典型使用示例）

模型通过统一的结构化标签 `<think>...</think>` 与 `<tool_call>{JSON}</tool_call>` 发起调用，环境执行图像处理后通过 `<tool_response><image></tool_response>` 将新图回传给模型继续观察，直至输出最终 `<answer>...</answer>`：

**示例 1：退化图像一步局部增强（裁剪 + 去雾/提亮/锐化）**
```xml
<think>远处招牌区域灰暗且对比度很低，文字难以辨认。我先裁剪该区域并用 CLAHE 模式增强局部对比度。</think>
<tool_call>
{"name": "enhance_crop", "arguments": {"bbox_2d": [1280, 640, 1520, 790], "mode": "clahe"}}
</tool_call>
```

**示例 2：多工具串联使用（先旋转摆正 → 再局部放大读小字）**
```xml
<!-- 第 1 轮：先调用 rotate_image 把倒置 180° 的图像转正 -->
<think>图像上下倒置导致图表与路牌文字难以准确读取，先顺时针旋转 180 度将其摆正。</think>
<tool_call>
{"name": "rotate_image", "arguments": {"angle": 180}}
</tool_call>

<!-- 第 2 轮：直接基于摆正后的新图坐标调用 image_zoom_in_tool 放大细节 -->
<think>图像已经摆正，但远处的限速标志依然较小，进一步放大标志区域确认具体数字。</think>
<tool_call>
{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [520, 302, 544, 326], "label": "speed limit sign"}}
</tool_call>
```

> *工程细节：工具执行器在单题多轮对话中会自动跟踪最新画布与坐标系——执行 `rotate_image` 或全图 `enhance_crop` 后，后续 `image_zoom_in_tool` 的 `bbox_2d` 会自动精准映射在摆正/增强后的高清原图上，避免跨轮串联时的坐标错位。*

---

### 3.3 数据工程与零泄漏多阶段构造流水线（[scripts/data/](scripts/data/)）

高质量、无泄漏、难易度匹配的数据工程是本项目的核心基石之一。全部训练数据均源自 [DeepEyes-Datasets-47k](https://huggingface.co/datasets/ChenShawn/DeepEyes-Datasets-47k)（共 `47,052` 条，含三源互补数据：**`vstar` 自然细节感知 `22,362` 条** + **`chart` ArxivQA 科研图表 `13,659` 条** + **`thinklite_eureka` 多模态数学逻辑推理 `11,031` 条**，后者禁用视觉工具以防止推理退化），经过严格的**四步流水线**构建：

```text
DeepEyes-Datasets-47k (47,052 条三源母池)
 ├──► [隔离层 1] 留出 150 条 ArxivQA 锁入 eval_reserved_uids.json ──► 构建 HR-OCR-Rot / LowLight-Blur 专项基准
 ├──► [隔离层 2] 清洗去重 (21.5k) → 基座离线 pass@4 难例提纯 ──► 10,000 条 RL 语料 + 300/360 验证集 (锁入 RL 黑名单)
 └──► [隔离层 3] 仅从完全剩余干净池拒绝采样 + 多工具合成 ──► 4,680 条 Cold-Start SFT (校验 overlap == 0)
```

#### ① Phase 1：两阶段 `pass@4` 难例提纯（[prepare_rl_data.py](scripts/data/prepare_rl_data.py)）
直接用全量 47k 做中等算力 RL 会把大量算力浪费在基座裸考就能 100% 答对的简单题上（导致组内奖励方差为 0）。我们设计两阶段过滤：
- **Stage 1（规则清洗与分层限频）**：去除重复样本、过小无效图，并对同题/同图出现频次封顶，分层初筛 `21,500` 条候选；
- **Stage 2（基座离线 `pass@4` 难度重分布）**：使用原始 `Qwen2.5-VL-7B-Instruct` 对候选集做 4 次采样评判，**剔除 83% 裸考 `4/4` 全对的水题**，将最具 RL 梯度价值的中等难度边界题（`pass 1~3`）占比从 **`26.2%` 提纯至 `55.7%`**、`pass 4` 压低至 `7.9%`，按原论文 `47% : 30% : 23%` 配比导出 **`10,000` 条高信息密度 RL 语料**（`vstar 4,700` / `chart 3,000` / `thinklite_eureka 2,300`）与 `300` 条独立验证集。

#### ② Phase 2：拒绝采样与 7 类多工具+自纠错 Cold-Start SFT（[generate_phase2_sft_data.py](scripts/data/generate_phase2_sft_data.py)）
仅从**剔除 RL 10k、Val 与 Eval 预留 UID 后**的完全互斥干净池中，通过教师采样 + **拒绝采样（仅保留标签格式严格闭合且最终答对的轨迹）** 构造 **`4,680` 条** SFT 轨迹（`4,479` 训练 + `201` 验证），覆盖 7 种互补交互模式，并通过 `assistant-only loss mask` 质检确保环境返回的图像 token 不参与交叉熵计算：

| SFT 轨迹类别 | 样本量 | 占比 | 构造方式与核心作用 |
| :--- | :---: | :---: | :--- |
| **`zoom_in` 单步精准放大** | 1,650 | 35.3% | 常规高分细节题的 1-Shot 精准裁剪与读取 |
| **`self_correction` 两轮自纠错** | 720 | 15.4% | 显式注入“第 1 轮框偏 → 观察子图反思无目标 → 第 2 轮调整重框答对”轨迹，前置注入纠错与抗定位漂移先验 |
| **`no_tool_direct` 免调用直答** | 670 | 14.3% | 清晰宏观题直接输出 `<answer>`，防止冷启动染上盲目调工具习惯 |
| **`enhance_crop` 画质退化增强** | 580 | 12.4% | 无损 PNG 合成 `dark / low_contrast / blur` 退化图，教会精准路由 `brighten / clahe / sharpen` |
| **`rotate_1hop` 旋转校正一跳** | 400 | 8.5% | `90° / 180° / 270°` 严格 `1:1:1` 均衡旋转样本，激活方向识别与摆正能力 |
| **`rotate_zoom_2hop` 旋转+放大串联** | 380 | 8.1% | 示范“先 `rotate_image` 摆正图像 → 再基于新图 `image_zoom_in_tool` 放大文字”的多工具串联 |
| **`thinklite_math` 数学逻辑推理** | 280 | 6.0% | 保持纯图文逻辑推理格式与能力不退化 |

#### ③ Phase 3：多工具混合 RL 语料（[prepare_phase3_multitool_rl_data.py](scripts/data/prepare_phase3_multitool_rl_data.py)）
在提纯 10k 基础上统一对齐三工具 System Prompt，保持 `vstar 4,700 / chart 3,000 / thinklite_eureka 2,300` 三源结构，并按 **`85% 原图 clean (8,500 条) + 15% 多工具专项分片 (1,500 条)`** 混合构建：
- **`rotated` 均衡旋转分片（`840` 条）**：`90° / 180° / 270°` 各 `280` 条，解决纯 SFT 推理时向 `270°` 模式坍塌的问题；
- **`degraded` 无损退化分片（`660` 条）**：`dark / low_contrast / blur` 各 `220` 条，以无损 PNG 编码保留暗部动态范围；
- **独立多工具验证集（`360` 条）**：含 `clean 300 + rotated 30 + degraded 30`，自动校验 `train / val / sft / eval` 两两交集严格为 `0`。

#### ④ 严格零泄漏自建专项评测基准（[build_multitool_eval_suites.py](scripts/data/build_multitool_eval_suites.py)）
- **`HR-OCR-Rot`（300 题）**：由 `150` 条锁入黑名单的留出 ArxivQA 图表 + `150` 条经正则过滤掉左右/上下方向歧义问法的 `HR-Bench 4K single` 组成，三种旋转角度各 `100` 题；
- **`LowLight-Blur`（240 题）**：由 `115` 条保留 COCO 真值目标框的 `V* direct_attributes` + `125` 条与 `HR-OCR-Rot` 严格互斥的 `HR-Bench 4K single` 组成，全部无损 PNG 存储。

---

### 3.4 连续复合过程奖励与分级验证器（[deepeyes_multitool_plugin.py](src/plugins/deepeyes_multitool_plugin.py)）

原版 DeepEyes 采用二值条件奖励（只要调过工具且答对即一刀切给满分 `2.0`，不管调 1 次还是 3 次、不管是否重复裁剪或旋错角度），在多工具多轮 RL 中极易诱发刷轮作弊。我们将其升级为连续复合过程奖励：

$$R(\tau) = R_{\text{acc}}(\tau) + R_{\text{format}}(\tau) + \mathbb{I}[R_{\text{acc}}(\tau) > 0.5] \cdot \bigl(R_{\text{eff}}(k_{\text{eff}}) + R_{\text{proc}}(\tau)\bigr) - P_{\text{invalid}}(\tau)$$

- **$R_{\text{acc}}$（分级 Hybrid Verifier，[hybrid_verifier.py](src/verifiers/hybrid_verifier.py)）**：第 1 层在本地 CPU 用归一化正则匹配、多选解析与 `math_verify` 符号等价校验处理大部分确定性题目（零显存、毫秒级）；仅对规则无法判定的开放式语义短语异步调用纯文本 Judge API，彻底省去 8 卡本地 72B 裁判模型。
- **$R_{\text{eff}}(k_{\text{eff}})$（步数效率衰减 + 等效步数豁免）**：
  $$R_{\text{eff}}(k_{\text{eff}}) = 0.50 \cdot \exp\bigl(-0.45\,(k_{\text{eff}} - 1)\bigr)$$
  鼓励 1 步精准命中（`0.50` > 2 步 `0.32` > 3 步 `0.20`）。对于旋转图/暗图上合理的“先全图 `rotate`/`enhance` 预处理 + 再 `zoom_in` 放大”二跳，设等效步数 $k_{\text{eff}} = \max(1, k-1)$ 豁免 1 次必要预处理步数，避免惩罚正当多工具串联。
- **$R_{\text{proc}}(\tau)$（轻量过程质量验证）**：无需重型 PRM，直接基于工具轨迹几何与元信息计算连续过程分——裁剪框面积合理性与相邻去重分（相邻两框 $\text{IoU} \le 0.50$ 拿满分）、旋转图累计角度精确摆正分、退化图增强模式精准匹配分。
- **$P_{\text{invalid}}(\tau)$（无论对错一律照扣的滥用硬惩罚，封顶 `-0.80`）**：对相邻重复裁剪（`IoU > 0.75`, `-0.35`）、正立清晰图误旋转（`-0.40`）、旋转图最终角度未摆正（`-0.35`）、JSON 解析失败/越界框（`-0.25`）、极小噪点框/正立图误增强/撞满最大轮次无答案（`-0.15`）直接扣分，彻底封堵 Reward Hacking。

### 3.5 Multi-Turn DAPO 优化策略（[train_exp5_dapo.sh](scripts/train/train_exp5_dapo.sh)）

在保持上述复合奖励函数与数据 100% 不变的前提下，将 Vanilla GRPO 升级为面向多轮视觉 Agent 的 **Multi-Turn DAPO**：
1. **Clip-Higher（`ε_low = 0.20, ε_high = 0.28`，配 `--num_iterations 2`）**：上下限解耦放宽低概率探索 token（精准坐标、正确旋转角、反思词）的上升空间，并通过多轮内迭代确保 $\pi_\theta \ne \pi_{\text{old}}$ 真正触发非对称裁剪，有效遏制策略熵坍塌；
2. **Dynamic Sampling（`--dynamic_sample true --max_resample_times 3`）**：动态丢弃并重采组内全对或全错（$\text{std}(R)=0$）的零梯度样本组，大幅提高每步更新的有效梯度信噪比；
3. **Token-Level Policy Gradient Loss + Observation Mask（`--loss_type dapo`）**：屏蔽环境返回图像 observation tokens 后按 batch 总生成 token 平权聚合，消除单轮短轨迹与多轮长轨迹间的长度偏置；
4. **Overlong Filtering（`--overlong_filter true`）**：将因撞长度上限被硬截断的轨迹从策略梯度 Loss 中屏蔽，避免误伤正常推理过程。

---

## 四、实验结果与可视化分析（Results & Analysis）

### 4.1 统一评测主表与完整消融

- **实验设置**：全部自主训练实验均从同一原始基座 `Qwen2.5-VL-7B-Instruct` 起步，在 4 × RTX A6000 上采用统一 LoRA（`r=32, α=64`, `all-linear`, 冻结 ViT 与 Aligner）训练；其中 `Exp-1` / `Exp-3` / `Exp-4` / `Exp-5` 严格对齐 **`250-step` 终点权重**，`Exp-2` 取验证集最低 `eval_loss` 节点（`ckpt-240`）。官方 `DeepEyes-7B`（32×H100 全参开源权重）在同一本地评测框架下作为全参上限参考。

| 模型 / 实验组 | V\* Bench<br>(191 题) | HR-Bench 4K<br>(800 题) | HR-Bench 8K<br>(800 题) | HR-OCR-Rot<br>(300 题) | LowLight-Blur<br>(240 题) | 平均调用<br>(轮 ↓) | 4K 重复裁剪<br>(% ↓) | 正立图误旋<br>(次 ↓) | V\* 首轮 IoU<br>(↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-VL-7B` (直接作答) | 76.96% | 73.00% | 70.75% | 73.67% | 65.83% | 0.00 | 0.00% | 0 | — |
| `DeepEyes-7B` (官方全参参考) | **85.86%** | 73.25% | 71.25% | 77.33% | **76.25%** | 1.00 | 0.38% | 0 | **0.4669** |
| `Exp-1`: 零冷启动 Baseline GRPO | 71.73% | 69.12% | 65.00% | 75.33% | 61.25% | 0.42 | 0.25% | 0 | 0.3595 |
| `Exp-2`: 多工具+自纠错 Cold-Start SFT | 83.25% | **75.00%** | 71.88% | 76.00% | 75.83% | 1.32 | 6.38% | 8 | 0.0799 |
| `Exp-3`: SFT + 原版二值奖励 GRPO | **85.86%** | 72.25% | 70.62% | 75.33% | 75.83% | 2.20 | 49.38% | 30 | 0.0895 |
| `Exp-4`: SFT + 连续复合过程奖励 GRPO | 84.82% | 74.12% | 71.50% | 77.00% | 75.42% | 1.15 | 1.38% | 0 | 0.4237 |
| **`VisionPilot-R1` (`Exp-5`: + Multi-Turn DAPO)** | 85.34% | 74.75% | **72.00%** | **77.67%** | **76.25%** | **1.07** | **0.50%** | **0** | 0.4528 |

**关键结论解读**：
- **Cold-Start SFT 跨过零冷启动低谷（`Exp-1 → Exp-2`）**：小批零冷启动（`Exp-1`）在全部高分基准上大幅落后于直接作答；引入 4,680 条多工具+自纠错 SFT 后，`V* Bench` 跃升 `+11.52%`、`LowLight-Blur` 跃升 `+14.58%`，一举打通三工具能力与 `99.7%` 格式合规率。
- **连续复合过程奖励彻底治理 Reward Hacking（`Exp-3 → Exp-4`）**：原版二值奖励（`Exp-3`）诱发平均调用膨胀至 `2.20` 轮、`HR-Bench 4K` 重复裁剪飙升至 `49.38%`、正立图误旋转 `30` 次并拖垮 `HR-Bench 4K/8K`；替换为复合过程奖励后，调用减半至 `1.15` 轮、重复裁剪骤降至 `1.38%`、正立图误旋转清零、`V*` 首轮定位 `IoU` 跃升 **`4.7×`**（`0.0895 → 0.4237`），`HR-Bench 4K` / `8K` / `HR-OCR-Rot` 全面反弹。
- **Multi-Turn DAPO 纯算法实现 5/5 全面增益（`Exp-4 → Exp-5`）**：在不改动奖励函数的前提下，仅切换 DAPO 即在 `V* Bench`（`+0.52%`）、`HR-Bench 4K`（`+0.63%`）、`HR-Bench 8K`（`+0.50%`）、`HR-OCR-Rot`（`+0.67%`）与 `LowLight-Blur`（`+0.83%`）全部基准上实现无一退化正增益，同时将平均调用压至 `1.07` 轮、重复裁剪压至 `0.50%`、`V*` 多轮定位漂移率归零（`0.0%`），在 `HR-Bench 4K`（`+1.50%`）、`HR-Bench 8K`（`+0.75%`）、`HR-OCR-Rot`（`+0.34%`）上超越官方全参 `DeepEyes-7B` 并在 `LowLight-Blur` 上追平最优。

### 4.2 各基准对比与全流程消融全景

<p align="center">
  <img src="assets/fig3_full_ablation_progression_and_pareto.png" width="98%" alt="Per-Benchmark Accuracy and Ablation Matrix"/>
</p>

### 4.3 多轮强化学习训练动态与优化诊断

- **核心训练动态 4 联图（Reward / Policy Entropy / `frac_reward_zero_std` / 视觉工具调用次数）**：直观展示 `Exp-1` 调用坍塌、`Exp-3` 刷轮失控、`Exp-4` 后期 `55.0%` 零方差浪费与熵滑落，以及 `Exp-5` 凭借 DAPO 将 `zero_std` 压至 `1.10%`、稳控策略熵 `0.1630` 并提前 50 步在验证集达峰（`0.8733@200`）的完整过程。

<p align="center">
  <img src="assets/fig1_rl_training_dynamics_4panel.png" width="98%" alt="RL Training Dynamics 4-Panel"/>
</p>

- **机制深度诊断 4 联图（格式合规率 / 组内 `reward_std` 信噪比 / 惩罚项 $P_{\text{invalid}}$ 压灭速度 / 评测期 Hacking 根治）**：

<p align="center">
  <img src="assets/fig2_reward_hacking_and_optimization_diagnostics.png" width="98%" alt="Optimization Diagnostics and Hacking Eradication"/>
</p>

### 4.4 真实推理轨迹对比（Cold-Start SFT vs VisionPilot-R1）

以下真实推理像素回放直观展示了模型如何通过调用放大、旋转与增强工具定位肉眼难辨的细节，以及强化学习如何打破纯 SFT 的机械试探、根治定位漂移与旋转坍塌：

- **高分辨率细节定位、定位漂移修复与重复裁剪消除（`V* Bench` / `HR-Bench 4K & 8K`）**：

<p align="center">
  <img src="assets/fig5_cases_zoom_grounding.jpg" width="98%" alt="Zoom and Grounding Case Studies"/>
</p>

- **旋转文字精确校正与暗光/低对比度局部增强（`HR-OCR-Rot` / `LowLight-Blur`）**：

<p align="center">
  <img src="assets/fig6_cases_multitool_and_boundary.jpg" width="98%" alt="Multi-Tool Case Studies"/>
</p>

---

## 五、仓库目录结构

```text
VisionPilot-R1/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── constraints.txt
├── env.example.sh                         # 环境变量模板（可自定义 MODEL_ROOT / DATA_ROOT / OUTPUT_ROOT）
├── patches/
│   ├── README.md                          # ms-swift 兼容补丁说明（Qwen2.5-VL + transformers 4.56 + vLLM 0.8.5）
│   └── ms_swift_qwen25vl_vllm085.patch
├── assets/                                # 训练动态曲线、基准消融图与真实 Case Study 像素回放图
├── src/
│   ├── tools/visual_tools.py              # 多视觉工具执行器（zoom_in / rotate_image / enhance_crop）
│   ├── verifiers/hybrid_verifier.py       # 分级 Hybrid Verifier（CPU 规则 + math_verify / 远端 Judge 兜底）
│   ├── plugins/
│   │   ├── deepeyes_baseline_plugin.py    # Exp-1 单工具 Baseline ms-swift 插件
│   │   └── deepeyes_multitool_plugin.py   # Exp-3/4/5 有状态多工具 Scheduler + Binary & Composite Reward
│   └── eval/                              # 5 大基准并发评测引擎、IoU/Drift/误改率指标计算与汇总工具
├── scripts/
│   ├── data/                              # 资产下载、pass@4 难例提纯、SFT/RL 数据与专项评测集构建
│   ├── train/                             # Exp-1 ~ Exp-5 全部异步 Rollout 与训练启动脚本
│   ├── eval/                              # 单卡 vLLM 评测服务与 3-GPU 并发一键评测脚本
│   └── analysis/                          # 训练日志提取与高清图表复现脚本
└── tests/                                 # 插件、工具、评测框架与环境校验单元测试
```

---

## 六、快速开始与端到端复现（Quick Start）

### 1. 环境安装与 `ms-swift` 补丁

参考运行环境：4 × NVIDIA RTX A6000 (48GB)、CUDA `12.4`、Python `3.11`。

```bash
# 1. 创建虚拟环境并安装 PyTorch CUDA 12.4 + FlashAttention-2
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install flash-attn==2.7.4.post1 --no-build-isolation
pip install -r requirements.txt -c constraints.txt

# 2. 安装 ms-swift 并应用 Qwen2.5-VL + vLLM 0.8.5 权重同步兼容补丁（详见 patches/README.md）
git clone https://github.com/modelscope/ms-swift.git ../ms-swift
cd ../ms-swift && git checkout 9e4d40c
git apply ../VisionPilot-R1/patches/ms_swift_qwen25vl_vllm085.patch
pip install -e . -c ../VisionPilot-R1/constraints.txt
cd ../VisionPilot-R1

# 3. 安装本项目并配置本地目录环境变量
pip install -e . --no-deps
cp env.example.sh env.sh   # 按需修改 MODEL_ROOT / DATA_ROOT / LLM_AS_A_JUDGE_BASE
source env.sh
```

运行离线单元测试，验证工具执行器（含 2-hop 像素对齐）、多轮 Scheduler 与 14 场景复合奖励函数正常工作（无需 GPU）：

```bash
pytest tests/test_baseline_plugin.py tests/test_multitool_plugin.py tests/test_eval_framework.py
```

### 2. 数据下载与三阶段流水线构建

```bash
# 1. 下载基座 Qwen2.5-VL-7B-Instruct、DeepEyes-Datasets-47k 与 V* / HR-Bench 评测集
python3 scripts/data/download_assets.py
python3 scripts/data/verify_all_assets.py

# 2. Phase 1: 两阶段 pass@4 难例提纯 -> 10k 单工具 RL + 300 验证集
python3 scripts/data/prepare_rl_data.py

# 3. Phase 2: 构建零泄漏多工具专项评测集 (HR-OCR-Rot / LowLight-Blur) 与 4,680 条 SFT 数据
python3 scripts/data/build_multitool_eval_suites.py
python3 scripts/data/generate_phase2_sft_data.py
python3 scripts/data/verify_sft_dataset.py

# 4. Phase 3: 构建多工具 RL 训练集 (10k, 含 15% 均衡旋转/无损退化) 与 360 验证集
python3 scripts/data/prepare_phase3_multitool_rl_data.py
```

### 3. 两阶段训练复现（Cold-Start SFT → Multi-Turn DAPO）

#### Stage 1：Cold-Start SFT（`Exp-2`）并合并 LoRA

```bash
bash scripts/train/train_exp2_coldstart_sft.sh "0,1,2,3" 2

# RL 阶段前必须先 Merge SFT LoRA 得到独立冷启动权重，再挂载新 LoRA
CUDA_VISIBLE_DEVICES=0 swift export \
    --model "${MODEL_ROOT}/Qwen2.5-VL-7B-Instruct" \
    --adapters "${OUTPUT_ROOT}/train/exp2_sft_coldstart_7b_lora/<run_dir>/checkpoint-240" \
    --merge_lora true --torch_dtype bfloat16 --safe_serialization true \
    --output_dir "${OUTPUT_ROOT}/merged/exp2_sft_coldstart_7b"
```

#### Stage 2：Multi-Turn DAPO（`Exp-5`，1 卡异步 Rollout + 3 卡训练）

```bash
# 终端 1：启动异步 vLLM Rollout 服务
bash scripts/train/start_exp5_rollout.sh 3 8005

# 终端 2：启动 Multi-Turn DAPO 训练（250 steps）
bash scripts/train/train_exp5_dapo.sh "0,1,2" 8005 250

# 训练完成后合并 LoRA 权重用于统一评测
CUDA_VISIBLE_DEVICES=0 swift export \
    --model "${OUTPUT_ROOT}/merged/exp2_sft_coldstart_7b" \
    --adapters "${OUTPUT_ROOT}/train/exp5_dapo_7b_lora/<run_dir>/checkpoint-250" \
    --merge_lora true --torch_dtype bfloat16 --safe_serialization true \
    --output_dir "${OUTPUT_ROOT}/merged/exp5_dapo_7b_ckpt250"
```

> 对照与消融实验（`Exp-1` 零冷启动 GRPO、`Exp-3` 二值奖励 GRPO、`Exp-4` 复合奖励 GRPO）均可通过 `scripts/train/start_exp{1,3,4}_rollout.sh` 与 `scripts/train/train_exp{1,3,4}_*.sh` 一键复现。

### 4. 一键并发评测

```bash
bash scripts/eval/eval_model_all5_3gpu.sh \
    "${OUTPUT_ROOT}/merged/exp5_dapo_7b_ckpt250" \
    exp5_dapo_7b_ckpt250_multi \
    0 1 2 8120
```

评测完成后将在 `${OUTPUT_ROOT}/eval/<run_name>/` 下自动输出 `V* Bench`、`HR-Bench 4K`、`HR-Bench 8K`、`HR-OCR-Rot`、`LowLight-Blur` 的逐题轨迹 `predictions.jsonl` 与详细统计 `summary.json`（含准确率、调用轮次、工具误改率、Grounding IoU 与多轮定位漂移率）。

---

## 七、致谢（Acknowledgements）

本项目构建于以下优秀开源研究与基础设施之上，特此致谢：
- [DeepEyes](https://arxiv.org/abs/2505.14362)（ICLR 2026）提出多模态“Thinking with Images”范式与开源 47k 训练数据；
- [DAPO](https://arxiv.org/abs/2503.14476) 提出 Clip-Higher、Dynamic Sampling、Token-Level Loss 与 Overlong Filtering；
- [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL)、[ms-swift](https://github.com/modelscope/ms-swift) 与 [vLLM](https://github.com/vllm-project/vllm) 提供高质量基座与多轮强化学习框架支持。
