# DeepEyes-R1: Incentivizing Multi-Tool "Thinking with Images" on 4×RTX A6000

<p align="center">
  <img src="https://img.shields.io/badge/Base_Model-Qwen2.5--VL--7B--Instruct-blue" alt="Base Model"/>
  <img src="https://img.shields.io/badge/Hardware-4%C3%97RTX_A6000_(LoRA_r32)-green" alt="Hardware"/>
  <img src="https://img.shields.io/badge/Post--Training-Cold--Start_SFT_%2B_Composite_Reward_%2B_Multi--Turn_DAPO-teal" alt="Post-Training"/>
  <img src="https://img.shields.io/badge/Framework-ms--swift_%2B_vLLM_0.8.5-orange" alt="Framework"/>
  <img src="https://img.shields.io/badge/License-Apache_2.0-lightgrey" alt="License"/>
</p>

> **DeepEyes-R1** 是以 **DeepEyes**（ICLR 2026, *Incentivizing "Thinking with Images" via Reinforcement Learning*）为基线、面向中等算力（**4 × RTX A6000 48GB**）打造的完整多模态 Agentic Post-Training 开源工程，覆盖 **难例数据工程 → 有状态多工具执行器 → 自纠错 Cold-Start SFT → 连续复合过程奖励 → Multi-Turn DAPO → 全 5 榜自动化评测与深度诊断** 的端到端闭环。

---

## 核心成果速览（Highlights）

- **4×A6000 LoRA 全面超越 32×H100 全参官方基线**：严格从原始基座 `Qwen2.5-VL-7B-Instruct` 起步（LoRA `r=32 / α=64`，冻结 ViT/Aligner），最终模型 **`Exp-5`（Multi-Turn DAPO）** 在原论文三大高分辨率基准均分达到 **`77.36%`**（vs 官方 `DeepEyes-7B` `76.79%`，**`+0.57%`**），在全 5 榜 **2,331 题** 宏平均达到 **`77.20%`**（vs 官方 `76.79%`，**`+0.41%`**；vs 基座裸考 `72.04%`，**`+5.16%`**）。
- **有状态 2-Hop 多工具视觉工具箱（纯 CPU 毫秒级、零显存）**：将单一 `zoom_in` 扩展为 **`image_zoom_in_tool` / `rotate_image` / `enhance_crop`** 三工具，支持 `rotate → zoom` 与全图 `enhance → zoom` 动态画布坐标回映射（二跳裁剪单测 `IoU = 1.0`），在旋转 OCR（`HR-OCR-Rot 77.67%`）与暗光/模糊退化（`LowLight-Blur 76.25%`）专项榜均居全场第一。
- **连续复合过程奖励彻底根治 Reward Hacking**：针对原版二值奖励引发的“刷轮膨胀 + 重复裁剪 + 误旋转”病灶，引入步数指数衰减（含等效步数 $k_{\text{eff}}$ 保护合理二跳）、过程质量验证与滥用硬惩罚 $P_{\text{invalid}}$，将 5 榜平均调用压降至 **`1.07` 轮**（较二值 RL **`-51.4%`**）、`HR-4K` 重复裁剪率从 **`49.38% → 0.50%`**、正立图误旋转 **`30 → 0` 次**、$V^*$ 首轮定位 `IoU` 提升 **`5.7×`**（`0.0799 → 0.4528`）、多轮漂移率 **`0.0%`**。
- **Multi-Turn DAPO 纯算法消融实现 5/5 全榜正增益**：保持奖励函数、起点与数据与 Vanilla GRPO（`Exp-4`）**100% 一致**，仅升级 DAPO（Clip-Higher + Dynamic Sampling + Token-Level Loss + Overlong Filter），将无效零方差组浪费率 `frac_reward_zero_std` 从 **`43.3%`（后期 `55.0%`）骤降至 `1.10%`（`-97.5%`）**、后期组内有效标准差翻倍（`0.304 → 0.660`）、稳控策略熵（`0.1630` vs `0.1416`），在全部 5 个评测基准上实现无一退化提升。
- **分级 Hybrid Verifier 省去 8 卡 72B 本地裁判**：Tier-1 本地 CPU 规则 / `math_verify` 符号校验 + Tier-2 异步纯文本 Judge API 兜底，让 4 卡训练零额外裁判显存开销。

---

## 整体技术架构与实验路线

```mermaid
flowchart TD
    Base["统一原始基座: Qwen2.5-VL-7B-Instruct"]

    Base --> Exp1["对照线 A · Exp-1<br/>4×A6000 零冷启动 GRPO (单工具 + 原版二值奖)<br/>5榜均分 68.49% · 实证暴露小算力零冷启动失效"]

    Base --> Exp2["主线 B Step 1 · Exp-2<br/>4,680 条多工具+自纠错 LoRA SFT → Merge LoRA<br/>5榜均分 76.39% (+7.90%) · 激活三工具与 99.7% 格式"]

    Exp2 --> Exp3["消融 1 · Exp-3<br/>+ 原版二值奖励 Vanilla GRPO<br/>5榜均分 75.98% · 暴露刷轮 2.20 轮 & 4K 重复裁 49.4%"]

    Exp2 --> Exp4["消融 2 · Exp-4<br/>+ 连续复合过程奖励 Vanilla GRPO<br/>5榜均分 76.57% · 根治 Hacking，暴露 55% zero_std & 熵坍塌"]

    Exp2 --> Exp5["最终模型 · Exp-5 (DeepEyes-R1)<br/>+ 同复合奖励 + Multi-Turn DAPO<br/>三榜 77.36% / 五榜 77.20% · 全面超越 32×H100 官方 (76.79%)"]
```

### 四维核心改进方法

1. **有状态 2-Hop 多工具执行器（[visual_tools.py](src/tools/visual_tools.py)）**
   - 维护单题生命周期内的动态画布状态 `active_image`、`active_input_width/height` 与 `cumulative_rotation_deg`，使全图 `rotate_image(90/180/270)` 或全图 `enhance_crop(brighten/clahe/sharpen)` 后的后续 `image_zoom_in_tool(bbox_2d)` 像素级回映射到旋转/增强后的高清原图。
2. **难例提纯与零泄漏分阶段数据工程（[scripts/data/](scripts/data/)）**
   - 从 `DeepEyes-Datasets-47k`（`vstar` 47% / `chart` 30% / `thinklite_eureka` 23%）出发，先留出 `150` 条 ArxivQA 进入评测黑名单，再通过基座 `pass@4` 剔除 83% 裸考全对水题提纯 **`10k` RL 训练集 + `360` 验证集**（Phase 3 混入 15% 均衡旋转 `840` + 无损 PNG 退化 `660`）；从严格互斥的干净池中拒绝采样构造 **`4,680` 条 7 类多工具+自纠错+免调用 SFT 轨迹**（所有阶段自动校验 `overlap = 0`）。
3. **连续复合过程奖励（[deepeyes_multitool_plugin.py](src/plugins/deepeyes_multitool_plugin.py)）**
   $$R(\tau) = R_{\text{acc}}(\tau) + R_{\text{format}}(\tau) + \mathbb{I}[R_{\text{acc}}(\tau) > 0.5] \cdot \bigl(R_{\text{eff}}(k_{\text{eff}}) + R_{\text{proc}}(\tau)\bigr) - P_{\text{invalid}}(\tau)$$
   - **步数效率衰减**：$R_{\text{eff}}(k_{\text{eff}}) = 0.50 \cdot \exp(-0.45(k_{\text{eff}} - 1))$，鼓励 1-Shot 精准命中；对“先全图 `rotate`/`enhance` 预处理 + 再 `zoom_in`”的合理二跳以 $k_{\text{eff}} = \max(1, k-1)$ 豁免 1 步衰减，防止误伤多工具串联。
   - **轻量过程验证 $R_{\text{proc}}$**：裁剪框面积合理性 + 相邻框去重（$\text{IoU} \le 0.50$ 满分）、旋转图精确摆正奖励、退化图精准模式匹配奖励。
   - **滥用硬惩罚 $P_{\text{invalid}}$**（无论对错照扣，封顶 `-0.80`）：相邻重复裁（`IoU > 0.75`, `-0.35`）、正立图误旋转（`-0.40`）、旋错角度（`-0.35`）、非法 JSON / 越界（`-0.25`）、极小噪点框 / 正立图误增强 / 撞满 4 轮无答案（`-0.15`）。
4. **Multi-Turn DAPO 优化（[train_exp5_dapo.sh](scripts/train/train_exp5_dapo.sh)）**
   - **Clip-Higher**（`--epsilon 0.2 --epsilon_high 0.28 --num_iterations 2`）：放宽低概率探索 token 上升空间并经多迭代更新切实触发，稳控策略熵。
   - **Dynamic Sampling**（`--dynamic_sample true --max_resample_times 3`）：动态丢弃并重采 $\text{std}(R)=0$ 无效组，消除 4 卡算力空转。
   - **Token-Level Policy Gradient Loss**（`--loss_type dapo`）+ **Observation Mask**：消除单轮与多轮轨迹的长度偏置。
   - **Overlong Filtering**（`--overlong_filter true`）：屏蔽超长硬截断轨迹，防止截断噪声毒化策略梯度。

---

## 主实验结果与全流程消融

> **统一公平评测协议**：所有模型均在同一本地评测引擎（`max_pixels = 16384×28×28`, `temperature = 0`, `max_turns = 5`, 完整 5 榜 **2,331 题**）下评测。全部 RL 实验统一报告精确对齐的 **`250-step` 终点权重**（零测试集挑点）；SFT 报告验证集最低 `eval_loss` 节点（`ckpt-240`）。*（注：`Exp-5` 在独立验证集 Step 200 即提前 50 步达峰 `eval_reward = 0.8733`，该节点三榜均分 `77.59%`、五榜 `77.05%`。）*

| 模型 / 实验组 | $V^*$ (191) | HR-4K (800) | HR-8K (800) | **三榜均分** | HR-OCR-Rot (300) | LowLight-Blur (240) | **五榜宏平均** | 平均调用 | 4K 重复裁 | 正立误旋 | $V^*$ 首轮 IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-VL-7B` (Base Direct) | 76.96 | 73.00 | 70.75 | 73.57 | 73.67 | 65.83 | 72.04 | 0.00 | 0.00% | 0 | — |
| 官方 `DeepEyes-7B` (32×H100 Full) | **85.86** | 73.25 | 71.25 | 76.79 | 77.33 | **76.25** | 76.79 | 1.00 | 0.38% | 0 | **0.4669** |
| `Exp-1`: 4×A6000 零冷启动 Baseline GRPO | 71.73 | 69.12 | 65.00 | 68.62 | 75.33 | 61.25 | 68.49 | 0.42 | 0.25% | 0 | 0.3595 |
| `Exp-2`: 4×A6000 多工具+自纠错 SFT | 83.25 | **75.00** | 71.88 | 76.71 | 76.00 | 75.83 | 76.39 | 1.32 | 6.38% | 8 | 0.0799 |
| `Exp-3`: SFT + 原版二值奖励 GRPO | **85.86** | 72.25 | 70.62 | 76.24 | 75.33 | 75.83 | 75.98 | 2.20 | 49.38% | 30 | 0.0895 |
| `Exp-4`: SFT + 复合过程奖励 GRPO | 84.82 | 74.12 | 71.50 | 76.81 | 77.00 | 75.42 | 76.57 | 1.15 | 1.38% | 0 | 0.4237 |
| **`Exp-5`: + Multi-Turn DAPO (Ours)** | 85.34 | 74.75 | **72.00** | **77.36** | **77.67** | **76.25** | **77.20** | **1.07** | **0.50%** | **0** | 0.4528 |

### 1. 全流程消融递进与精度-效率帕累托前沿

<p align="center">
  <img src="assets/fig3_full_ablation_progression_and_pareto.png" width="98%" alt="Full Ablation Progression and Pareto Frontier"/>
</p>

### 2. RL 训练期核心动态曲线（Reward / Policy Entropy / `zero_std` / Tool Calls）

<p align="center">
  <img src="assets/fig1_rl_training_dynamics_4panel.png" width="98%" alt="RL Training Dynamics 4-Panel"/>
</p>

### 3. 深度优化诊断与 Reward Hacking 根治证据

<p align="center">
  <img src="assets/fig2_reward_hacking_and_optimization_diagnostics.png" width="98%" alt="Optimization Diagnostics and Hacking Eradication"/>
</p>

### 4. 定性 Case Study：Cold-Start SFT vs Multi-Turn DAPO

- **打破 SFT 合成自纠错仪式 → 1-Shot 精准定位、根治 Grounding Drift 与重复裁剪**（Cases 1–4）：

<p align="center">
  <img src="assets/fig5_cases_zoom_grounding.jpg" width="98%" alt="Zoom and Grounding Case Studies"/>
</p>

- **多工具协同（破除 `270°` 旋转坍塌 / 局部 CLAHE 增强）与诚实边界分析**（Cases 5–7）：

<p align="center">
  <img src="assets/fig6_cases_multitool_and_boundary.jpg" width="98%" alt="Multi-Tool and Boundary Case Studies"/>
</p>

---

## 仓库目录结构

```text
DeepEyes-R1/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── constraints.txt
├── env.example.sh                         # 环境变量模板（可自定义 MODEL_ROOT / DATA_ROOT / OUTPUT_ROOT）
├── patches/
│   ├── README.md                          # ms-swift 兼容补丁说明（Qwen2.5-VL + transformers 4.56 + vLLM 0.8.5）
│   └── ms_swift_qwen25vl_vllm085.patch
├── assets/                                # 发布级高清训练曲线、帕累托前沿与 Case Study 图表
├── src/
│   ├── tools/visual_tools.py              # 有状态三工具执行器（zoom_in / rotate_image / enhance_crop, 2-hop）
│   ├── verifiers/hybrid_verifier.py       # 分级 Hybrid Verifier（CPU 规则 + math_verify / 远端 Judge 兜底）
│   ├── plugins/
│   │   ├── deepeyes_baseline_plugin.py    # Exp-1 单工具 Baseline ms-swift 插件
│   │   └── deepeyes_multitool_plugin.py   # Exp-3/4/5 有状态多工具 Scheduler + Binary & Composite Reward
│   └── eval/                              # 全 5 榜并发评测引擎、指标统计（IoU / Drift / 误改率）与汇总工具
├── scripts/
│   ├── data/                              # 资产下载、pass@4 难例提纯、SFT/RL 数据与多工具评测集构建
│   ├── train/                             # Exp-1 ~ Exp-5 全部 Rollout 与训练启动脚本
│   ├── eval/                              # 单卡 vLLM 评测服务与 3-GPU 全 5 榜并发一键评测脚本
│   └── analysis/                          # 训练日志提取与高清图表复现脚本
└── tests/                                 # 插件、工具、评测框架与环境校验单元测试
```

---

## 快速开始与端到端复现（Quick Start）

### 1. 环境安装与 `ms-swift` 补丁

测试环境：**4 × NVIDIA RTX A6000 (48GB)**、Driver `550.67`、CUDA `12.4`、Python `3.11`。

```bash
# 1. 创建虚拟环境并安装 PyTorch CUDA 12.4 + FlashAttention-2
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install flash-attn==2.7.4.post1 --no-build-isolation
pip install -r requirements.txt -c constraints.txt

# 2. 安装 ms-swift 并打上 Qwen2.5-VL + vLLM 0.8.5 权重同步兼容补丁（详见 patches/README.md）
git clone https://github.com/modelscope/ms-swift.git ../ms-swift
cd ../ms-swift && git checkout 9e4d40c
git apply ../DeepEyes-R1/patches/ms_swift_qwen25vl_vllm085.patch
pip install -e . -c ../DeepEyes-R1/constraints.txt
cd ../DeepEyes-R1

# 3. 安装本项目为可编辑包并配置本地路径
pip install -e . --no-deps
cp env.example.sh env.sh   # 按需修改 MODEL_ROOT / DATA_ROOT / LLM_AS_A_JUDGE_BASE
source env.sh
```

运行单元测试验证核心工具、插件与奖励函数工作正常（无需 GPU）：

```bash
pytest tests/test_baseline_plugin.py tests/test_multitool_plugin.py tests/test_eval_framework.py
```

### 2. 数据准备与防泄漏流水线

```bash
# 下载基座 Qwen2.5-VL-7B-Instruct、DeepEyes-Datasets-47k 与 V* / HR-Bench 公开评测集
python3 scripts/data/download_assets.py
python3 scripts/data/verify_all_assets.py

# Phase 1: 两阶段 pass@4 难例提纯 -> 10k 单工具 RL + 300 Val
python3 scripts/data/prepare_rl_data.py

# Phase 2: 构建零泄漏多工具专项评测集 (HR-OCR-Rot 300 + LowLight-Blur 240) 与 4,680 条 SFT 数据
python3 scripts/data/build_multitool_eval_suites.py
python3 scripts/data/generate_phase2_sft_data.py
python3 scripts/data/verify_sft_dataset.py

# Phase 3: 构建多工具 RL 训练集 (10k, 含 15% 均衡旋转/退化分片) 与 360 验证集
python3 scripts/data/prepare_phase3_multitool_rl_data.py
```

### 3. 两阶段训练与消融复现

#### Stage 1：Cold-Start SFT（`Exp-2`，4 卡 ~1.3h）并 Merge LoRA

```bash
bash scripts/train/train_exp2_coldstart_sft.sh "0,1,2,3" 2

# 关键工程规范：RL 前必须先 Merge SFT LoRA，再挂载全新 LoRA
CUDA_VISIBLE_DEVICES=0 swift export \
    --model "${MODEL_ROOT}/Qwen2.5-VL-7B-Instruct" \
    --adapters "${OUTPUT_ROOT}/train/exp2_sft_coldstart_7b_lora/<run_dir>/checkpoint-240" \
    --merge_lora true --torch_dtype bfloat16 --safe_serialization true \
    --output_dir "${OUTPUT_ROOT}/merged/exp2_sft_coldstart_7b"
```

#### Stage 2：Multi-Turn DAPO 最终模型（`Exp-5`，1 卡 Rollout + 3 卡训练）

```bash
# 终端 1：在 GPU 3 启动异步 vLLM Rollout 服务
bash scripts/train/start_exp5_rollout.sh 3 8005

# 终端 2：在 GPU 0,1,2 启动 Multi-Turn DAPO 训练（250 steps）
bash scripts/train/train_exp5_dapo.sh "0,1,2" 8005 250

# 训练完成后合并 LoRA 权重用于统一评测
CUDA_VISIBLE_DEVICES=0 swift export \
    --model "${OUTPUT_ROOT}/merged/exp2_sft_coldstart_7b" \
    --adapters "${OUTPUT_ROOT}/train/exp5_dapo_7b_lora/<run_dir>/checkpoint-250" \
    --merge_lora true --torch_dtype bfloat16 --safe_serialization true \
    --output_dir "${OUTPUT_ROOT}/merged/exp5_dapo_7b_ckpt250"
```

> 同理可通过 `scripts/train/start_exp{1,3,4}_rollout.sh` 与 `scripts/train/train_exp{1,3,4}_*.sh` 完整复现对照线与消融组。

### 4. 一键全 5 榜并发评测（3×GPU，约 40 分钟）

```bash
bash scripts/eval/eval_model_all5_3gpu.sh \
    "${OUTPUT_ROOT}/merged/exp5_dapo_7b_ckpt250" \
    exp5_dapo_7b_ckpt250_multi \
    0 1 2 8120
```

评测结束后自动在 `${OUTPUT_ROOT}/eval/<run_name>/combined_summary.json` 输出 5 榜汇总精度、平均调用次数、工具误改率、Grounding IoU 与多轮漂移率。

---

## 诚实边界与未来工作（Limitations & Future Work）

- **自适应免调用（`k = 0`）抑制现象**：当前复合奖励对正立清图设定了 $R(k=0) = 1.65 < R(k=1) = 1.80$，在组内相对优势与 Dynamic Sampling 的放大作用下，RL 策略收敛至近乎必调 1 次工具（`no_tool` 占比由 SFT 的 `15%–22%` 降至 `0.3%`），导致 `HR-4K Cross` 等少数全局宏观题略逊于 SFT-Only（`57.50%` vs `58.25%`）。
- **明确改进方案**：将正立清图免调用答对奖反转为 $R(k=0) = 1.85 > R(k=1) = 1.80$（答错均为 `0`），并在 RL 训练集保留 `10%–15%` 宏观直答样本，即可在维持小目标高精度下进一步学会“简单题 0 轮直答、难题 1 轮直击”。

---

## 致谢（Acknowledgements）

本项目构建于以下优秀开源工作之上，特此致谢：
- [DeepEyes](https://arxiv.org/abs/2505.14362)（ICLR 2026）提出多模态“Thinking with Images”范式与开源 47k 数据集；
- [DAPO](https://arxiv.org/abs/2503.14476) 提出 Clip-Higher、Dynamic Sampling、Token-Level Loss 与 Overlong Filtering；
- [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL)、[ms-swift](https://github.com/modelscope/ms-swift) 与 [vLLM](https://github.com/vllm-project/vllm) 提供高质量基座与多轮 RL 基础设施。
