# Day 1 — Hugging Face Basics

## 学习

了解 Hugging Face 四个核心库：

- `transformers`：模型结构、预训练权重、Tokenizer、生成与训练接口
- `datasets`：数据加载与预处理
- `peft`：参数高效微调，LoRA 是典型方法
- `accelerate`：GPU、多 GPU、混合精度和分布式训练支持

重点理解：

- `AutoTokenizer`：根据模型自动加载对应 Tokenizer
- `AutoModel`：加载模型主体
- `AutoModelForCausalLM`：在模型主体上加入 LM Head，用于预测 vocabulary logits
- `GenerationConfig`：统一管理 `max_new_tokens`、`temperature`、`top_k`、`top_p` 等生成参数
- `pipeline`：封装 `Tokenizer → Model → Generate → Decode` 的完整推理流程

核心关系：

```text
Tokenizer
Text ↔ Token IDs

PretrainedConfig
→ 描述模型结构与超参数

PreTrainedModel
→ 实际神经网络模型

Weights
→ 模型训练得到的参数
```

Qwen2.5 实际加载关系：

```text
AutoTokenizer → Qwen2Tokenizer
AutoModelForCausalLM → Qwen2ForCausalLM
model.config → Qwen2Config
```

## Coding

创建项目：

```text
hf-llm-playground/
├── notebooks/
├── src/
├── README.md
├── requirements.txt
└── .gitignore
```

成功跑通：

```python
tokenizer = AutoTokenizer.from_pretrained(...)
model = AutoModelForCausalLM.from_pretrained(...)
```

并完成：

```text
Prompt → Tokenizer → Model → Generate → Decode → Text
```

# Day 2 — Tokenizer Deep Dive

## 学习

深入理解 Tokenizer 的几个关键概念：

- `attention_mask`：区分真实 token 和 padding 位置
- `PAD / EOS / BOS`：不同模型使用的特殊 token
- Tokenizer 的切分粒度并不等于“一个汉字”或“一个单词”
- Vocabulary 负责 `token → token ID`
- Embedding Table 负责 `token ID → hidden vector`
- Tokenizer 必须与模型训练时使用的 vocabulary 和 ID 映射保持一致

Batch 输入中，不同长度序列会先通过 `PAD token` 补齐，再通过：

```text
attention_mask

1 → 有效 token
0 → padding
```

告诉模型哪些位置需要参与计算。

Qwen 本次实验中的特殊 Token：

```text
PAD: <|endoftext|>
EOS: <|im_end|>
BOS: None
```

Qwen 没有传统 BOS，而是在聊天格式中使用：

```text
<|im_start|>
<|im_end|>
```

标记消息边界。

## Tokenization 实验

Tokenizer 的切分取决于：

```text
训练语料
+
Tokenizer 算法
+
Vocabulary
```

因此 Token 的颗粒度并不固定。

例如：

```text
"hello"
→ ['hello']
→ [14990]

" hello"
→ ['Ġhello']
→ [23811]
```

仅增加一个空格就可能产生完全不同的 Token ID。

中文实验：

```text
"你好"
→ 1 token

"你 好"
→ 4 tokens
```

说明：

> 一个字符、汉字或单词都不一定对应一个 Token。

中文在 `tokenizer.tokenize()` 中出现类似：

```text
['ä½łå¥½']
```

并不代表乱码，而是 Byte-level Tokenizer 的内部可打印表示，经过 `decode()` 后仍可恢复原始文本。

## Vocabulary 与 Embedding

核心输入链路：

```text
Text
↓
Tokenizer
↓
Tokens
↓
Vocabulary
↓
Token IDs
↓
Embedding Table
↓
Hidden Vectors
↓
Transformer
```

可以理解为：

```text
Vocabulary
= Token 的编号表

Embedding Table
= 每个编号对应的向量表
```

因此 Tokenizer 和 Model 必须匹配。

如果换用错误的 Tokenizer：

```text
Text
↓
错误的 Token IDs
↓
查询错误的 Embedding Row
↓
模型语义理解被破坏
```

## Coding / 实验

测试了不同类型文本：

```text
Chinese
English
Code
Emoji
Numbers
```

发现 Token 数量并不能简单通过字符数或单词数预测。

例如数字：

```text
123456
→ ['1', '2', '3', '4', '5', '6']
```

说明 Transformer 实际处理的是 Token Embedding，而不是传统程序中的整数或浮点数。

## 今日收获

建立了完整的 Tokenizer 心智模型：

```text
Raw Text
↓
Tokenizer
↓
Tokens
↓
Vocabulary
↓
Token IDs
↓
Embedding Table
↓
Hidden Vectors
↓
Transformer
```

同时理解：

```text
Batch
→ Padding + attention_mask

Chat LLM
→ Chat Template + Tokenizer

Tokenizer 和 Model
→ 必须保持同一套 Token-ID 映射
```

核心结论：

> Tokenizer 并不是简单的文本切分工具，而是自然语言与模型内部向量表示之间的重要接口。
# Day 3 — Chat Template

## 学习

理解 Chat Template 的作用：

- `system`、`user`、`assistant` 不是 Transformer 内部结构，而是模型训练时人为定义的角色
- Chat Template 负责把结构化 `messages` 转换成模型训练时使用的对话格式
- `tokenizer.chat_template` 可以查看模型实际使用的模板
- `apply_chat_template()` 负责按照模板组织消息
- `add_generation_prompt=True` 会在结尾加入 assistant 开始生成的标记

核心流程：

```text
messages
↓
Chat Template
↓
格式化后的文本
↓
Tokenizer
↓
Token IDs
↓
Transformer
↓
自回归生成
```

Qwen 示例：

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.
<|im_end|>

<|im_start|>user
Hello
<|im_end|>

<|im_start|>assistant
```

其中：

```text
<|im_start|>
<|im_end|>
```

属于 Qwen 自己的对话协议。

不同模型可能使用不同的 Chat Template，因此不能随意把 Qwen、Llama、Mistral 的模板互换，否则可能造成训练格式与推理格式不一致。

## Coding

查看 Qwen 的 Chat Template：

```python
print(tokenizer.chat_template)
```

观察最终 Prompt：

```python
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)
```

手写简化版 Qwen Chat Template：

```python
def build_chat_template(messages, add_generation_prompt=True):
    prompt = ""

    if not messages or messages[0]["role"] != "system":
        prompt += (
            "<|im_start|>system\n"
            "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
            "<|im_end|>\n"
        )

    for message in messages:
        prompt += f"<|im_start|>{message['role']}\n"
        prompt += f"{message['content']}<|im_end|>\n"

    if add_generation_prompt:
        prompt += "<|im_start|>assistant\n"

    return prompt
```

并比较：

```text
自己构造的 Prompt
VS
apply_chat_template() 生成的 Prompt
```

调试时使用：

```python
print(repr(prompt))
```

可以发现多余换行、空格或字符。

## 今日收获

理解 Chat Template 本质上是模型自己的**聊天序列化协议**。

它不会改变 LLM 自回归“预测下一个 Token”的原理，只是把 `messages` 转换成模型训练时熟悉的输入格式。

最终关系：

```text
Chat Template
→ 负责组织聊天格式

Tokenizer
→ 负责转换 Token IDs

Transformer
→ 负责自回归预测下一个 Token
```
# Day 5 — model.generate()

## 学习

理解 `model.generate()` 的自回归生成流程：

```text
Prompt
→ Tokenizer
→ input_ids
→ model()
→ logits
→ next token
→ append
→ repeat
→ Text
```

三种 decoding strategy 的核心区别：

| Method | Next Token 选择方式 | Randomness | Repetition | Speed | 特点 |
|---|---|---:|---:|---:|---|
| Greedy Decoding | 每一步选择 logits 最大的 token | 无 | 中等偏高 | 较快 | 稳定、确定，但容易模板化 |
| Sampling | 根据概率分布随机采样 token | 高 | 较低 | 较快 | 多样性高，但结果可能波动 |
| Beam Search | 同时维护多条候选 sequence，根据累计 score 选择路径 | 无 | 中等 | 最慢 | 搜索范围更大，结果较稳定 |

核心关系：

```text
logits
  │
  ├── Greedy
  │     → argmax
  │
  ├── Sampling
  │     → probability distribution
  │     → random sample
  │
  └── Beam Search
        → multiple candidate sequences
        → sequence score
```

Greedy：

\[
x_{t+1}=\arg\max_i z_i
\]

由于 Softmax 不改变 logits 的大小顺序：

\[
\arg\max(\text{softmax}(z))
=
\arg\max(z)
\]

因此 Greedy 不需要显式执行 Softmax。

Sampling：

\[
x_{t+1}\sim P(x|x_{\le t})
\]

相同 Prompt 多次运行可能产生不同输出，前面 token 的随机变化还会进一步影响后续生成路径。

Beam Search 使用 `num_beams > 1` 同时维护多条候选路径，因此计算量更高，通常生成速度最慢。

## Coding

分别完成：

```python
# Greedy
model.generate(
    **inputs,
    max_new_tokens=50,
    do_sample=False
)
```

```python
# Sampling
model.generate(
    **inputs,
    max_new_tokens=50,
    do_sample=True,
    temperature=0.8
)
```

```python
# Beam Search
model.generate(
    **inputs,
    max_new_tokens=50,
    do_sample=False,
    num_beams=7
)
```

实验结果：

| Method | Input | Output 特征 | Time | Repetition | Randomness |
|---|---|---|---:|---|---|
| Greedy | `Large language models are` | 百科式、稳定、偏模板化 | 19.67 s | 中等偏高 | 无 |
| Sampling | Same Prompt | 三次结果明显不同，语义方向变化较大 | 13.10 s | 较低 | 高 |
| Beam Search | Same Prompt | 稳定、偏高概率路径，搜索范围更大 | 29.26 s | 中等 | 无 |

最终理解：

```text
model()
→ 单次 forward
→ 输出 logits

model.generate()
→ autoregressive decoding loop
→ 根据 decoding strategy 选择 next token
→ append
→ repeat
```

Greedy、Sampling 和 Beam Search 并没有改变模型本身，真正改变的是：

```text
logits → next token 的选择策略
```
## Week 1 — From My Transformer Implementation to Hugging Face Transformers

本周主要完成了从手写 Transformer / Generation 逻辑到 Hugging Face Transformers 工业实现的映射。

### 学习与实验

- 使用 `AutoTokenizer`、`AutoModelForCausalLM` 完成基础推理流程
- 理解 `model()` 与 `model.generate()` 的区别
- 分析 `outputs.logits`，理解：
  - `[batch, seq_len, vocab_size]`
  - `logits[:, -1, :]` 用于 next-token prediction
- 手写 Greedy Decoding，并验证：
  - `argmax(logits)` 可以直接选择下一 token
  - `generate(do_sample=False)` 与手写 greedy 结果一致
- 手写无 KV Cache 的 autoregressive generation
- 分析 Hugging Face `DynamicCache`
  - 每层分别保存 K/V
  - `past_key_values` 对应手写的 KV Cache
- 手写带 KV Cache 的增量生成：
  - 第一次输入完整 Prompt
  - 后续每一步只输入 1 个新 token
- 理解 RoPE 与 KV Cache 在增量 decoding 中的配合
- 手写 Sampling Pipeline：
  - Temperature
  - Top-K
  - Top-P
  - Softmax
  - `torch.multinomial`
- 将 Sampling 与 KV Cache 结合，实现完整的 sampling generation loop
- 阅读 `GenerationMixin.generate()`、`prepare_inputs_for_generation()`，理解 Hugging Face 对 generation 流程的工程化封装

### 核心对应关系

```text
My Implementation              Hugging Face

Transformer Forward        →   model()
LM Head                    →   lm_head
Next-token logits          →   outputs.logits[:, -1, :]
Greedy                     →   argmax
Sampling                   →   multinomial
Temperature / Top-K / P    →   Logits Processing
K_cache / V_cache          →   DynamicCache
Generation Loop            →   model.generate()
Next-step Input Prepare    →   prepare_inputs_for_generation()
EOS / max tokens           →   Stopping Criteria
Generation Parameters      →   GenerationConfig
```

### 本周总结

本周最大的收获是：

> `model.generate()` 不再是一个黑盒。

现在已经能够从底层角度解释 Hugging Face 的 autoregressive generation：

```text
Prompt
→ Tokenizer
→ Model Forward
→ Logits
→ Temperature / Top-K / Top-P
→ Greedy / Sampling
→ KV Cache
→ Next Token
→ Repeat
```

也完成了从“自己实现 Transformer 核心机制”到“理解工业级 Transformers 框架”的第一步。

## Day 8 — LoRA Basics

今天学习并手写实现了 LoRA（Low-Rank Adaptation）。

核心思想：

```text
W' = W + ΔW

ΔW = B @ A
```

LoRA 冻结原始权重 `W`，只训练两个低秩矩阵 `A` 和 `B`。

例如：

```text
W shape = [4096, 4096]
r = 8
```

LoRA 可训练参数量：

```text
4096 × 8 + 8 × 4096 = 65536
```

实际验证结果：

```text
Trainable params: 65536
Trainable ratio: 0.389%
```

结构：

```text
x
├── Linear(W) ─────────────→ base_output
│
└── Dropout → A → B ───────→ lora_output
```

最终输出：

```text
output = W(x) + (alpha / r) * B(A(x))
```

重点理解：

- `r`：低秩空间维度
- `alpha`：LoRA 分支的缩放系数
- `dropout`：LoRA 分支的正则化
- `target_modules`：决定在哪些 Linear 层插入 LoRA
- 原始权重 `W` 被冻结，只训练 `A` 和 `B`
- `B` 初始化为 0，使 LoRA 刚插入时不会改变原模型输出
- `nn.Linear(in_features, out_features)` 的权重 shape 为 `[out_features, in_features]`

完成了 `LoRALinear` 的 PyTorch 手写实现，并验证了输出 shape、可训练参数量和初始化行为。
# Day 9 — PEFT

## 学习

使用 PEFT 对 `Qwen/Qwen2.5-0.5B-Instruct` 注入 LoRA：

- `LoraConfig`：配置 `r`、`lora_alpha`、`target_modules`、`dropout`
- `get_peft_model()`：自动将 LoRA 注入目标 Linear
- `print_trainable_parameters()`：统计可训练参数量

本次仅对：

```text
q_proj
v_proj
```

加入 LoRA。

## Rank 实验

| r | Trainable Parameters | Total Parameters | Trainable % |
|---:|---:|---:|---:|
| 4 | 270,336 | 494,303,104 | 0.0547% |
| 8 | 540,672 | 494,573,440 | 0.1093% |
| 16 | 1,081,344 | 495,114,112 | 0.2184% |

可以看到：

```text
r = 4 → 8 → 16
Trainable Params ≈ 1 → 2 → 4
```

因为单个 LoRA Linear 的参数量为：

```text
N_LoRA = r × (d_in + d_out)
```

所以当模型结构和 `target_modules` 不变时，可训练参数量与 `r` 近似线性增长。

## 参数检查

`r=8` 时：

```text
q_proj:
lora_A [8, 896]
lora_B [896, 8]

v_proj:
lora_A [8, 896]
lora_B [128, 8]
```

每层 LoRA 参数：

```text
q_proj = 8×896 + 896×8 = 14,336
v_proj = 8×896 + 128×8 = 8,192
```

模型共有 24 层：

```text
(14,336 + 8,192) × 24
= 540,672
```

与 PEFT 输出完全一致。

## 总结

PEFT 本质上是对手写 LoRA 的工程化封装：

```text
手写 LoRA
→ 自己创建 A / B
→ 自己冻结原权重

PEFT
→ LoraConfig
→ get_peft_model()
→ 自动完成 LoRA 注入与参数冻结
```

LoRA 不会把模型变小，而是冻结 Base Model，只训练少量低秩参数，从而显著降低微调成本。
## Day 10 — Quantization & QLoRA

### 学习内容

了解常见数值精度：

- `FP32`：1 sign + 8 exponent + 23 mantissa，精度高但显存占用大
- `FP16`：显存占用减半，但数值范围较小
- `BF16`：保留 8-bit exponent，数值范围接近 FP32，更适合大模型训练
- `INT8 / INT4`：通过量化进一步降低模型权重显存占用

### BitsAndBytesConfig

使用 `BitsAndBytesConfig` 将预训练模型以 4-bit 方式加载：

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
```

重点理解：

- `NF4`：适合神经网络预训练权重分布的 4-bit 量化格式
- `compute_dtype`：4-bit 主要用于权重存储，实际计算可使用 BF16
- `double_quant`：进一步量化部分量化参数，降低显存占用

### QLoRA

QLoRA 可以理解为：

```text
4-bit Quantized Base Model
            +
       LoRA Adapter
            =
          QLoRA
```

Base Model 权重被冻结，只训练额外添加的 LoRA 低秩矩阵。

本次实验：

```text
trainable params: 540,672
all params: 494,573,440
trainable%: 0.1093%
```

说明只有约 `0.1%` 的参数参与训练。

### 核心理解

模型已经 4-bit 量化仍然可以训练，是因为 QLoRA 并不会更新 4-bit Base Model 权重，而是训练浮点形式的 LoRA Adapter。

因此：

```text
LoRA → 减少需要训练的参数量
Quantization → 减少 Base Model 显存占用
QLoRA → 同时实现低显存 + 参数高效微调
```
## Day 11 — Dataset Processing

### 学习

使用 Hugging Face `datasets` 完成 SFT 数据预处理：

- `load_dataset()`：加载数据集
- `Dataset.map()`：批量转换样本格式
- `train_test_split()`：划分训练集和测试集
- `apply_chat_template()`：生成模型需要的训练文本

将 Alpaca 数据：

```text
instruction / input / output
```

转换为：

```text
system / user / assistant
```

再通过 Qwen Chat Template：

```text
messages
→ apply_chat_template()
→ formatted_text
```

训练阶段使用：

```python
add_generation_prompt=False
```

因为 assistant 的完整回答已经存在于训练样本中。

最终数据流程：

```text
Instruction Dataset
→ messages
→ Chat Template
→ formatted_text
→ train / test
```

重点理解：

`messages` 是统一的对话语义格式，而 `apply_chat_template()` 负责将其转换成不同模型各自的输入协议。

Day 11 完成了从原始 instruction dataset 到 SFT 训练文本的完整数据处理流程。
# Day 12 — SFT

## 学习

今天学习了 Supervised Fine-Tuning（SFT）的核心机制，并手动验证了 instruction-response 数据中的 label masking。

重点理解：

- SFT 本质仍然是 Causal Language Modeling
- 模型通过前文预测下一个 token
- `labels = input_ids.clone()` 后，可使用 `-100` 屏蔽不需要参与 loss 的 token
- Prompt token 虽然不参与 loss，但仍然会进入 Transformer，并参与 attention
- Assistant response token 才作为主要监督信号参与 Cross Entropy Loss
- Causal LM 内部会进行 shift，例如：
  - 前文上下文 → 预测第一个 response token
  - 前文 + 第一个 response token → 预测第二个 response token
- `attention_mask` 与 label masking 作用不同：
  - `attention_mask` 控制 padding / attention
  - `labels == -100` 控制哪些位置参与 loss
- `<|im_end|>` 通常可以参与 loss，使模型学习何时结束回答

## 实验

使用 Qwen2.5 Chat Template 构造：

```text
System
↓
User
↓
Assistant
```

并手动找到 assistant response 的起始位置：

```text
assistant    → -100
\n           → -100
KV           → 82707
cache        → 6500
stores       → 10533
...
<|im_end|>   → 151645
```

因此训练目标可以理解为：

```text
Prompt
↓
Transformer
↓
预测 Assistant Response
↓
只对 Response Token 计算 Loss
```

核心公式：

```text
Loss = - Σ log P(response_t | prompt, response_<t)
```

## 今日总结

SFT 并不是新的语言模型训练目标，而是在 Causal LM 的基础上，通过 instruction-response 数据和 label masking，让模型主要学习：

```text
P(Response | Instruction)
```

Prompt 提供条件上下文，Response 提供监督信号。
# Day 13 — QLoRA Fine-tuning

## 学习

完成第一次完整 QLoRA 微调流程：

- 模型：`Qwen2.5-0.5B-Instruct`
- 数据：Alpaca 1000 条，900 train / 100 eval
- 量化：4-bit NF4 + Double Quantization
- LoRA：`r=8`，`alpha=16`，target=`q_proj,v_proj`
- 可训练参数：540,672，占 0.1093%

训练配置：

- Epoch：2
- Batch Size：2
- Gradient Accumulation：4
- Effective Batch Size：8
- Learning Rate：`2e-4`
- Scheduler：Cosine
- Precision：BF16

结果：

- Global Step：226
- Peak GPU Memory：1.61 GB
- Training Time：约 200 s
- Train Loss：约 2.7 → 1.4
- Eval Loss：约 1.426 → 1.419

使用 `SFTTrainer` 自动完成训练循环、日志、评估和 TensorBoard 记录，并最终保存 LoRA Adapter。

重点理解：

`BitsAndBytesConfig` 控制量化，`LoraConfig` 控制可训练参数，`SFTConfig` 控制训练过程。
# Day 14 — Fine-tuning Evaluation

## 学习

完成 LoRA 微调模型与 Base Model 的对比评估。

建立独立测试集：

- `fine_tune_train_v1.json`：训练集
- `fine_tune_val_v1.json`：验证集
- `fine_tune_eval_Q1_v1.json`：20 条未参与训练的测试题

统一使用相同的：

- Chat Template
- Tokenizer
- `GenerationConfig`
- Evaluation Prompt

确保对比实验中主要变量只有：

```text
Base Model
VS
Base Model + LoRA Adapter
```

## Evaluation Pipeline

```text
Eval Questions
      ↓
Chat Template
      ↓
Tokenizer
      ↓
Same GenerationConfig
      ↓
Base Model ────────┐
                   ├── Compare
Fine-tuned Model ──┘
```

测试覆盖：

- Factual QA
- Classification
- Rewrite
- Grammar
- Summarization
- Math / Reasoning
- Coding
- Generation
- Constraint Following
- Creative Writing

## 实验结果

20 个测试问题中：

```text
Fine-tuned Win : 10
Base Win       : 4
Tie            : 6
```

排除 Tie 后，Fine-tuned Model 在有明显胜负的问题中约取得：

```text
10 / 14 ≈ 71.4%
```

主要观察：

**Fine-tuned Model**

- 回答更加简洁直接
- Classification / QA / Math 表现较稳定
- 减少部分无关扩展和 hallucination
- 更接近 instruction → response 的训练数据风格

同时也发现部分 regression：

- 开放生成能力可能下降
- 个别列表任务出现重复
- 严格格式约束不一定得到改善

## 核心理解

```text
Training Loss ↓
≠
Model Quality 一定 ↑
```

Fine-tuning 本质上并不是简单让模型“变聪明”，而是在改变模型的行为分布。

因此完整微调流程应该包含：

```text
Training
→ Validation
→ Held-out Evaluation
→ Base vs Fine-tuned
→ Improvement / Regression Analysis
```

评估本身也是模型开发流程的重要组成部分。
# Day 15 — Embedding & Semantic Search

## 学习

理解 Embedding Model、Sentence Embedding 与 Cosine Similarity，并手写完成一个最小版 Semantic Search。

重点理解：

- Sentence Embedding：将变长文本映射为固定维度向量
- Cosine Similarity：衡量两个向量方向的相似程度
- L2 Normalization 后，Cosine Similarity 等价于 Dot Product
- Semantic Similarity 不等于真正的 relevance
- Document / Chunk 的表达质量会直接影响 retrieval ranking
- 修改文本后必须重新计算 embedding，避免 stale embedding

## 实现

完成：

```text
Text Corpus
↓
Embedding Model
↓
Document Embeddings

Query
↓
Query Embedding
↓
Cosine Similarity
↓
Top K
```

从手写单向量计算逐步升级到矩阵计算：

```text
Vector · Vector
→ scalar

[N, hidden_dim] @ [hidden_dim]
→ [N]

[B, hidden_dim] @ [hidden_dim, N]
→ [B, N]
```

并使用：

```python
torch.topk()
```

完成 Batch Semantic Retrieval。

## 实验

通过修改 KV Cache、LoRA、RoPE 文本描述发现：

```text
chunk wording
↓
embedding representation
↓
cosine similarity
↓
retrieval ranking
```

高质量、上下文完整的文本更容易被正确检索。

同时使用 100,000 个随机 384 维向量测试 brute-force search，在 GPU 上完成 Exact Top-K 检索。

## 理解

当前实现属于：

```text
Exact / Brute-force Vector Search
```

随着数据规模增大，需要进一步使用：

```text
ANN
↓
FAISS
↓
Vector DB
```

它们主要解决大规模向量搜索的效率、索引、存储、过滤和工程化问题，而不会改变 Embedding + Similarity + Top K 的核心思想。
# Day 16 — Chunking

## 学习

理解 RAG 中 Chunking 的作用：将长文档切分为适合 Embedding 和 Retrieval 的语义单元。

重点理解：

- `Fixed-size Chunking`：按固定长度切分，简单但容易破坏语义
- `Token-aware Chunking`：按 Token 数切分，可以控制模型输入长度
- `Recursive Chunking`：优先按照段落、句子等自然边界切分
- `overlap`：让相邻 Chunk 保留部分重复上下文，减少边界信息丢失
- `metadata`：保存 `chunk_id`、`source`、`chunk_size`、`token_count` 等信息，方便 Retrieval、Citation 和 Debug
- Token-aware Chunking 应与实际 Embedding Model 的 Tokenizer 和 `max_seq_length` 对齐

实验比较 `64 / 128 / 192 / 240` 不同 Chunk Size，并使用 Embedding + Cosine Similarity 观察 Retrieval 结果。

实验发现：

- Chunk 太小：语义更聚焦，Similarity 较高，但容易出现 Context Fragmentation
- Chunk 太大：上下文更完整，但会引入更多 Noise，产生 Semantic Dilution
- 不同 Query 需要的信息跨度不同，因此最佳 `chunk_size` 并不是固定值
- Cosine Similarity 高不代表最终 Context 一定最好，还需要考虑语义完整性和噪声

最终理解：

`Chunking → Embedding → Retrieval` 是连续的数据处理链路，Chunking 本质上是在决定“什么粒度的信息对应一个 Embedding Vector”。
# Day 17 — FAISS Retriever

## 学习

今天将 Day15 的 brute-force exact search 升级为 FAISS Retriever，并完成索引持久化。

核心流程：

```text
TinyStories
↓
Fixed-size Chunking
↓
SentenceTransformer Embedding
↓
FAISS IndexFlatIP
↓
Top-K Retrieval
↓
Save / Load
```

使用 TinyStories 构建约 100 万 token 的真实语料，采用：

- `chunk_size = 128`
- `overlap = 32`

最终得到：

```text
10417 chunks
```

使用 SentenceTransformer 生成：

```text
torch.Size([10417, 384])
```

的文档向量，并进行 L2 normalization。

重点理解：

- `IndexFlatIP` 使用 Inner Product 进行精确检索
- 当 embedding 已做 L2 normalization 时：

```text
Inner Product = Cosine Similarity
```

- `IndexFlatIP` 本质仍然是 Exact Search，并不是近似搜索
- FAISS 的核心接口：

```python
index.add(vectors)
scores, indices = index.search(query, k)
```

## FAISS vs Brute-force

使用相同 query 对比 PyTorch brute-force 与 FAISS：

```text
FAISS Top-K:
[2732, 0, 8982, 896, 5606]

PyTorch Top-K:
[2732, 0, 8982, 896, 5606]
```

两种方法的 scores 和 indices 完全一致。

性能测试：

| Method | Avg Latency | Median Latency |
|---|---:|---:|
| FAISS IndexFlatIP | 0.635 ms | 0.449 ms |
| PyTorch Brute-force | 0.161 ms | 0.148 ms |

在约 10k vectors 的小规模 Exact Search 中，PyTorch 矩阵乘法反而更快。

因此：

```text
FAISS ≠ 一定更快
```

FAISS 当前更重要的价值是提供标准化的 Vector Index 接口，并方便后续升级到 IVF、HNSW、PQ 等索引结构。

## Persistence

使用：

```python
faiss.write_index()
faiss.read_index()
```

完成 FAISS index 的保存和加载。

同时保存：

```text
tinystories.faiss
tinystories_chunks.json
```

分别保存：

```text
Vector Index
Document Store
```

重新加载后验证：

```text
Loaded chunks: 10417
Same indices: True
Same scores: True
```

说明 Retriever 可以在程序重启后恢复，不需要重新计算全部 embedding。

最终理解：

```text
Retriever
=
Vector Index
+
Document Store
+
ID Mapping
```

FAISS 负责：

```text
Query Vector
↓
Top-K IDs
```

Document Store 负责：

```text
Top-K IDs
↓
Original Chunks
```

Day17 完成了从 Day15 手写 Exact Search 到可持久化 FAISS Retriever 的升级。