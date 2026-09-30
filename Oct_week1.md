# Week 1 — 从手写 Transformer 到 Hugging Face Transformers

## 1. 本周目标

本周的重点，是把之前自己手写过的 Transformer、KV Cache、Autoregressive Generation 和 Hugging Face Transformers 进行对应。

目标不是只学会调用：

```python
model.generate()
```

而是理解：

> Hugging Face 里的每个抽象，到底对应我之前手写实现中的哪一个模块。

本周主要完成了：

- `AutoTokenizer`
- `AutoModelForCausalLM`
- `model.forward()`
- `model.generate()`
- `GenerationMixin`
- `prepare_inputs_for_generation()`
- `past_key_values`
- `DynamicCache`
- Greedy Decoding
- Temperature
- Top-K
- Top-P
- Sampling
- KV Cache 增量生成

实验模型：

```python
Qwen/Qwen2.5-0.5B-Instruct
```

---

## 2. Tokenizer

文本首先经过 Tokenizer：

```python
inputs = tokenizer(
    prompt,
    return_tensors="pt"
)
```

例如实验中：

```text
input_ids.shape = [1, 5]
```

表示：

```text
batch_size = 1
sequence_length = 5
```

同时得到：

```python
attention_mask
```

例如：

```text
[1, 1, 1, 1, 1]
```

表示这 5 个位置都是真实 token。

本周还观察到：

> 一个 token 不一定等于一个完整单词，也不一定等于一个完整中文字符。

因此逐 token decode 时，偶尔可能出现：

```text
�
```

但把完整 token 序列一起 decode 后，文本仍然可以正常恢复。

---

## 3. AutoModelForCausalLM

通过：

```python
outputs = model(
    input_ids=inputs["input_ids"],
    attention_mask=inputs["attention_mask"],
    use_cache=True
)
```

模型返回：

```text
CausalLMOutputWithPast
```

其中最重要的是：

```python
outputs.logits
outputs.past_key_values
```

实验中：

```text
outputs.logits.shape
=
[1, 5, 151936]
```

对应：

```text
[batch_size, sequence_length, vocab_size]
```

也就是每一个 token 位置，都会输出一个完整 vocabulary 大小的 logits 向量。

---

## 4. LM Head 与 Next Token Prediction

Autoregressive generation 真正需要的是最后一个位置：

```python
next_token_logits = outputs.logits[:, -1, :]
```

shape 从：

```text
[B, Seq_Len, Vocab_Size]
```

变成：

```text
[B, Vocab_Size]
```

原因是：

```text
token 1 → 预测 token 2
token 2 → 预测 token 3
token 3 → 预测 token 4
...
最后一个 token → 预测 next token
```

因此生成阶段只需要最后一个位置的 logits。

---

## 5. Logits 与 Probability

模型输出的是 logits，而不是概率。

通过：

```python
probs = torch.softmax(
    next_token_logits,
    dim=-1
)
```

把 logits 转成 probability distribution。

实验中：

```text
Probability sum = 1
```

说明 softmax 后形成了合法的概率分布。

我还通过：

```python
torch.topk()
```

查看了概率最高的候选 token，例如：

```text
'通常'
'一般'
'如何'
'与'
'主要'
...
```



---

## 6. Greedy Decoding

Greedy Decoding 每一步直接选择概率最大的 token：

```python
next_token_id = torch.argmax(
    next_token_logits,
    dim=-1,
    keepdim=True
)
```

这里其实不需要先 softmax，因为：

```text
argmax(logits)
=
argmax(softmax(logits))
```

实验中得到：

```text
next token id = 102119
next token = "通常"
```



---

## 7. 手写 Greedy Generation：不使用 KV Cache

我首先手写了：

```python
greedy_generate_no_cache()
```

核心流程：

```text
input_ids
↓
model()
↓
logits[:, -1, :]
↓
argmax
↓
next_token
↓
拼接到 input_ids
↓
repeat
```

因为：

```python
use_cache=False
```

所以每一步都要重新计算全部历史 token。

假设最开始有 5 个 token：

```text
Step 1: 输入 5 个 token
Step 2: 输入 6 个 token
Step 3: 输入 7 个 token
Step 4: 输入 8 个 token
...
```

最终实验：

```text
初始 token 数 = 5
新生成 token 数 = 50
最终长度 = 55
```

 

---

## 8. KV Cache

当：

```python
use_cache=True
```

模型返回：

```python
outputs.past_key_values
```

当前 Transformers 版本中，它是：

```text
DynamicCache
```

模型一共有 24 层缓存：

```text
DynamicLayer × 24
```

每一层内部包含：

```python
layer.keys
layer.values
```

实验得到：

```text
K shape = (1, 2, 5, 64)
V shape = (1, 2, 5, 64)
```

对应：

```text
[batch_size,
 num_key_value_heads,
 cached_sequence_length,
 head_dim]
```

也就是：

```text
[1, 2, 5, 64]
```

 

和之前手写实现可以对应为：

| 手写实现 | Hugging Face |
|---|---|
| `K_cache` | `DynamicLayer.keys` |
| `V_cache` | `DynamicLayer.values` |
| 多层 KV Cache | `DynamicCache` |
| Cache 长度 | `get_seq_length()` |
| 历史状态 | `past_key_values` |

---

## 9. 使用 KV Cache 的 Greedy Generation

我又实现了：

```python
greedy_generation_with_cache()
```

第一步：

```text
完整 prompt
↓
model
↓
保存全部 prompt 的 K/V
↓
预测 next token
```

之后：

```text
新 token
+
past_key_values
↓
model
↓
更新 cache
↓
预测下一个 token
```

实验结果：

```text
Step 1:
KV Cache length = 5

Step 2:
KV Cache length = 6

Step 3:
KV Cache length = 7
...
```

同时从第二步开始，真正传入模型的 `input_ids` 只需要一个新 token。

因此：

```text
No Cache:

5 → 6 → 7 → 8 → 9 → ...

With KV Cache:

5 → 1 → 1 → 1 → 1 → ...
```

这就是 KV Cache 能加速 autoregressive inference 的核心原因。 

---

## 10. RoPE 与 KV Cache

在 generation loop 中，我没有显式写：

```python
apply_rope()
```

但 Qwen 模型内部的 Attention 已经自动完成 RoPE。

逻辑可以理解为：

```text
Q / K
↓
RoPE(position)
↓
Attention
```

在 KV Cache 增量生成时，即使每轮只输入一个 token，这个 token 依然必须使用完整序列中的真实位置。

例如：

```text
prompt 位置：

0 1 2 3 4
```

下一 token 应该使用：

```text
position = 5
```

因此：

```text
KV Cache
→ 保存历史 K/V

RoPE
→ 给 Q/K 注入正确的位置信息
```

两者共同支持高效的增量 decoding。

---

## 11. Temperature

Temperature 的核心：

```python
logits = logits / T
```

它不是简单的“创造力按钮”。

真正改变的是 probability distribution 的尖锐程度。

当：

```text
T < 1
```

分布更尖锐，模型更偏向高概率 token。

当：

```text
T > 1
```

分布更平坦，低概率 token 获得更高的相对概率。

因此：

```text
Temperature
→ 修改 logits
→ 改变 softmax 后的概率分布
```

---

## 12. Top-K

我手写了：

```python
top_k_filter()
```

核心逻辑：

```python
values, _ = torch.topk(
    logits,
    top_k
)
```

取最大的 K 个 logits。

然后：

```python
threshold = values[..., -1, None]
```

第 K 大 logit 作为 threshold。

小于 threshold 的：

```python
logits < threshold
```

全部设置为：

```text
-inf
```

因为：

```text
softmax(-inf) = 0
```

因此这些 token 不再参与 sampling。

Top-K 本身不是 sampling。

它只是：

> 限制候选 token 集合。

---

## 13. Top-P / Nucleus Sampling

Top-P 的逻辑是：

```text
logits
↓
按从大到小排序
↓
softmax
↓
计算 cumulative probability
↓
找到累计概率达到 p 的最小 token 集合
```

代码中：

```python
cumulative_probs = torch.cumsum(
    sorted_probs,
    dim=-1
)
```

然后：

```python
remove_mask = cumulative_probs > top_p
```

接着：

```python
remove_mask[..., 1:] = (
    remove_mask[..., :-1].clone()
)
```

把 mask 右移一位。

目的是：

> 保留第一个让累计概率跨过 `top_p` 阈值的 token。

之后把 nucleus 之外的 logits 设成：

```text
-inf
```

再利用：

```python
scatter()
```

把排序后的 logits 恢复到原始 vocabulary token ID 顺序。

---

## 14. Sampling

最终真正发生 sampling 的地方是：

```python
next_token = torch.multinomial(
    probs,
    num_samples=1
)
```

完整流程：

```text
raw logits
↓
Temperature
↓
Top-K
↓
Top-P
↓
Softmax
↓
Probability Distribution
↓
torch.multinomial
↓
next_token_id
```

因此要区分：

```text
Temperature
Top-K
Top-P

= 调整分布 / 筛选候选
```

而：

```text
torch.multinomial
```

才是真正的 sampling。

---

## 15. Sampling + KV Cache

我把 sampling pipeline 和 KV Cache 合并，手写了完整的：

```python
sample_generate_with_cache()
```

完整流程：

```text
Prompt
↓
Model Forward
↓
KV Cache
↓
Last-position logits
↓
Temperature
↓
Top-K
↓
Top-P
↓
Softmax
↓
Multinomial Sampling
↓
next_token_id
↓
append
↓
update attention_mask
↓
update past_key_values
↓
下一轮只输入一个新 token
↓
repeat
```

实验结果：

```text
Step 1:
input_len = 5
cache_len = 5

Step 2:
input_len = 1
cache_len = 6

Step 3:
input_len = 1
cache_len = 7

...
```

最终：

```text
generated_ids.shape = [1, 55]
```

而最后：

```text
cache_len = 54
```

 

之所以少 1，是因为：

> 最后一个 token 刚刚被 sampling 出来，还没有进入下一轮 forward，因此它还没有被写入 KV Cache。

---

## 16. GenerationMixin

Hugging Face 的生成能力主要来自：

```python
GenerationMixin
```

核心入口：

```python
model.generate()
```

源码中可以看到：

```python
@torch.no_grad()
def generate(...)
```

说明 generation 默认就是 inference 模式。

`generate()` 负责处理：

```text
GenerationConfig
Input Preparation
Logits Processor
Stopping Criteria
Cache
Generation Strategy
Output
```

源码里还明确包含：

```text
generation_config
logits_processor
stopping_criteria
```

这些都和自己手写 generation loop 中的功能一一对应。 

---

## 17. GenerationConfig

Hugging Face 把生成参数统一放进：

```text
GenerationConfig
```

例如：

```text
max_new_tokens
temperature
top_k
top_p
do_sample
```

这对应我手写 generation 时传入的：

```text
max_new_tokens
T
top_k
top_p
```

Hugging Face 的区别是：

> 把这些参数统一管理起来。

---

## 18. Logits Processor

源码中：

```text
LogitsProcessorList
```

负责 generation 过程中对 logits 进行加工。

这与我手写的：

```python
apply_temperature()
top_k_filter()
top_p_filter()
```

概念上对应。

也就是说：

```text
raw logits
↓
logits processors
↓
processed scores
↓
token selection
```

---

## 19. Stopping Criteria

我手写的停止条件包括：

```python
for step in range(max_new_tokens):
```

以及：

```python
if next_token_id == eos_token_id:
    break
```

Hugging Face 则抽象为：

```text
StoppingCriteriaList
```

因此可以把它理解为：

```text
我自己手写：
EOS / max_new_tokens

Hugging Face：
Stopping Criteria
```

---

## 20. prepare_inputs_for_generation()

我实验了：

```python
model.prepare_inputs_for_generation()
```

第一次调用得到：

```text
input_ids      [1, 5]
attention_mask [1, 5]
use_cache      bool
```



可以把它理解为：

> 为下一次 `model.forward()` 准备所需要的输入。

对应自己手写的：

```python
current_ids = next_token_id
past_key_values = outputs.past_key_values
```

Hugging Face 会把这些 generation 输入准备逻辑进一步封装。

---

## 21. generate() 的返回结果

使用：

```python
generation_output = model.generate(
    **inputs,
    max_new_tokens=5,
    do_sample=False,
    return_dict_in_generate=True,
    output_scores=True,
    use_cache=True
)
```

返回：

```text
GenerateDecoderOnlyOutput
```

其中包括：

```text
sequences
scores
past_key_values
```



可以对应为：

| 手写版本 | Hugging Face |
|---|---|
| `generated_ids` | `sequences` |
| 每一步 logits / scores | `scores` |
| `past_key_values` | `past_key_values` |

---

## 22. 验证 Hugging Face Greedy Decoding

我将 Hugging Face 每一步生成的 token 和：

```python
torch.argmax(scores, dim=-1)
```

进行比较。

实验结果：

```text
Step 1: same = True
Step 2: same = True
Step 3: same = True
Step 4: same = True
Step 5: same = True
```



这说明：

```text
model.generate(
    do_sample=False
)
```

其核心 token selection 和自己手写的：

```python
torch.argmax()
```

是一致的。

---

## 23. 从手写实现到 Hugging Face 的映射

| 手写实现 | Hugging Face |
|---|---|
| Tokenizer | `AutoTokenizer` |
| Transformer Forward | `model()` |
| Causal LM | `AutoModelForCausalLM` |
| LM Head | `lm_head` |
| logits | `outputs.logits` |
| 最后位置预测 | `logits[:, -1, :]` |
| Softmax | Probability Conversion |
| `argmax()` | Greedy Decoding |
| `multinomial()` | Sampling |
| Temperature | Logits Processing |
| Top-K | Logits Processing |
| Top-P | Logits Processing |
| `K_cache` | `DynamicLayer.keys` |
| `V_cache` | `DynamicLayer.values` |
| 多层 Cache | `DynamicCache` |
| 历史缓存 | `past_key_values` |
| 手写 generation loop | `model.generate()` |
| 准备下一轮输入 | `prepare_inputs_for_generation()` |
| EOS / max length | Stopping Criteria |
| Generation 参数 | `GenerationConfig` |

---

## 24. 最终 Generation 心智模型

```text
Prompt
↓
Tokenizer
↓
input_ids + attention_mask
↓
prepare_inputs_for_generation()
↓
model.forward()
↓
Transformer
├── RoPE
├── Self-Attention
└── KV Cache
↓
LM Head
↓
logits
[B, Seq, Vocab]
↓
logits[:, -1, :]
↓
Generation Logits Processing
├── Temperature
├── Top-K
└── Top-P
↓
Softmax
↓
Probability Distribution
↓
Greedy / Sampling
├── argmax
└── multinomial
↓
next_token_id
↓
append
↓
update attention_mask
↓
update KV Cache
↓
Stopping Criteria
↓
Repeat
```

---

## 25. 本周总结

这一周最重要的收获不是“学会 Hugging Face API”，而是完成了：

```text
手写 Transformer / Generation
↓
理解 Hugging Face 抽象
↓
建立两者之间的映射
```

Hugging Face 并没有改变 Transformer generation 的核心机制。

底层依然是：

```text
Transformer
+
LM Head
+
Autoregressive Generation
+
KV Cache
+
Decoding Strategy
```

Hugging Face 做的，是在这些机制之上加入：

```text
统一 API
GenerationConfig
Cache 抽象
Logits Processor
Stopping Criteria
Batch 支持
多种 Decoding Strategy
工程级边界处理
```

经过这一周的实验后：

> `model.generate()` 已经不再是黑盒。

现在我不仅知道如何调用它，也能够解释它内部为什么能够完成 Greedy Decoding、Sampling、KV Cache 增量推理以及完整的 Autoregressive Generation。

