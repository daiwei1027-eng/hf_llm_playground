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

## Day 2 — Tokenizer Deep Dive

### 1. `attention_mask` 的作用

在 batch 推理或训练中，不同文本经过 tokenizer 后得到的 token 数量通常不同。为了组成统一形状的 Tensor，需要使用 `PAD token` 将较短序列补齐到相同长度。

例如：

```text
Sentence A: [10, 20, 30, 40]
Sentence B: [50, 60]
```

Padding 后：

```text
Sentence A: [10, 20, 30, 40]
Sentence B: [50, 60, PAD, PAD]
```

对应的 `attention_mask`：

```text
Sentence A: [1, 1, 1, 1]
Sentence B: [1, 1, 0, 0]
```

其中：

- `1`：真实输入 token
- `0`：padding 位置

因此，`attention_mask` 的核心作用是告诉模型哪些位置属于有效输入，哪些位置只是为了对齐 batch 长度而补进去的 token。

需要注意：

> PAD 本身仍然是一个合法的 token，并且具有自己的 token ID 和 embedding。真正告诉模型忽略 padding 位置的是 `attention_mask`。

---

### 2. Special Tokens

本次使用的 Qwen tokenizer：

```text
pad_token: <|endoftext|>
pad_token_id: 151643

eos_token: <|im_end|>
eos_token_id: 151645

bos_token: None
bos_token_id: None
```

几个常见 special token 的作用：

- `PAD`：补齐不同长度的输入序列
- `EOS`：表示序列或消息结束
- `BOS`：部分模型中表示序列开始

不同 LLM 的 special token 设计并不完全相同。

Qwen 没有单独设置传统的 `BOS token`，而是使用：

```text
<|im_start|>
<|im_end|>
```

描述聊天消息的开始和结束。

例如：

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.
<|im_end|>
<|im_start|>user
你好
<|im_end|>
<|im_start|>assistant
```

最后的：

```text
<|im_start|>assistant
```

来自：

```python
add_generation_prompt=True
```

它告诉模型：

> 前面的消息已经结束，现在应该由 assistant 继续生成下一个 token。

---

### 3. Tokenizer 的切分不是按照“字”或“单词”固定进行

Tokenizer 并不是简单地：

```text
中文 → 一个汉字一个 token
英文 → 一个单词一个 token
```

真正的切分粒度取决于：

```text
training corpus
+
tokenizer algorithm
+
vocabulary
```

例如：

```text
人工智能
```

可能被切成：

```text
["人工智能"]
```

也可能：

```text
["人工", "智能"]
```

甚至：

```text
["人", "工", "智", "能"]
```

高频字符串通常更有机会被合并成较大的 token，而低频或特殊组合则可能被拆得更细。

因此：

> token 的颗粒度并不是固定的。

甚至只是增加一个空格、标点或改变上下文，都可能导致完全不同的 tokenization 结果。

本次实验：

```text
"hello"
→ ['hello']
→ [14990]

" hello"
→ ['Ġhello']
→ [23811]
```

虽然只是多了一个空格，但已经变成了完全不同的 token ID。

中文实验：

```text
"你好"
→ 1 token
→ [108386]
```

而：

```text
"你 好"
→ 4 tokens
```

说明：

> 一个 Unicode 字符、一个汉字或一个英文单词，都不等于固定的一个 token。

---

### 4. Byte-level Token Representation

中文经过 `tokenizer.tokenize()` 后可能出现：

```text
['ä½łå¥½']
```

这样的字符串。

这并不表示中文发生了乱码，而是 tokenizer 内部对于 UTF-8 byte sequence 的可打印表示。

例如：

```python
ids = tokenizer.encode("你好", add_special_tokens=False)

print(ids)
print(tokenizer.decode(ids))
```

结果：

```text
[108386]
你好
```

因此：

```text
Human-readable text
        ↓
byte/subword tokenizer
        ↓
internal token representation
        ↓
token ID
```

最后仍然可以通过 `decode()` 正确恢复原始文本。

---

### 5. Vocabulary 和 Embedding Table 的关系

整个输入过程可以理解为：

```text
Text
 ↓
Tokenizer
 ↓
Tokens
 ↓
Vocabulary lookup
 ↓
Token IDs
 ↓
Embedding Table lookup
 ↓
Hidden-size vectors
 ↓
Transformer
```

其中：

### Vocabulary

Vocabulary 负责建立：

```text
token string → token ID
```

例如：

```text
"hello"
→ 14990
```

### Embedding Table

Embedding Table 根据：

```text
token ID
```

查询对应的：

```text
hidden_size-dimensional vector
```

例如：

```text
14990
↓
embedding_table[14990]
↓
[... hidden_size dimensions ...]
```

因此可以把二者理解为：

```text
Vocabulary
= Token 的编号表

Embedding Table
= 每一个编号对应的向量表
```

二者必须严格对应。

---

### 6. 为什么 Tokenizer 和 Model 必须匹配？

Tokenizer 并不是一个可以随意更换的前处理工具。

模型训练过程中使用了固定 tokenizer，因此模型学到的是：

```text
token ID
↔
embedding row
↔
token meaning
```

例如，假设一个模型训练时：

```text
"hello"
→ token ID 229
```

那么：

```text
embedding_table[229]
```

在训练过程中就逐渐学到了与 `"hello"` 有关的表示。

但另外一个 tokenizer 可能得到：

```text
"hello"
→ token ID 220
```

对于原来的模型：

```text
embedding_table[220]
```

可能对应完全不同的 token。

因此，如果 tokenizer 与 model 不匹配：

```text
Text
 ↓
Wrong Tokenizer
 ↓
Wrong Token IDs
 ↓
Model reads the wrong embedding rows
 ↓
Semantic interpretation is corrupted
```

所以：

> Tokenizer 和 LLM 必须使用训练时对应的一套 vocabulary 和 token-ID mapping。

---

### 7. 不同类型文本的 Tokenization 实验

本次测试了：

```text
Chinese
English
Code
Emoji
Numbers
```

结果：

```text
Chinese : 11 tokens
English : 13 tokens
Code    : 13 tokens
Emoji   : 8 tokens
Numbers : 28 tokens
```

这说明 token 数量并不能简单根据“字符数”或“单词数”预测。

#### Numbers

例如：

```text
123456
```

被切成：

```text
['1', '2', '3', '4', '5', '6']
```

对应：

```text
[16, 17, 18, 19, 20, 21]
```

说明 LLM 接收到的并不是 CPU 中直接表示的整数 `123456`，而是一系列 token embeddings。

因此 Transformer 本质上处理的是：

```text
token representations
```

而不是传统程序中的：

```text
integer / float values
```

---

## Key Takeaways

今天建立的 Tokenizer 完整心智模型：

```text
Raw Text
   ↓
Tokenizer algorithm
   ↓
Tokens
   ↓
Vocabulary
   ↓
Token IDs / input_ids
   ↓
Embedding Table
   ↓
Hidden Vectors
   ↓
Transformer
```

对于 batch 输入：

```text
Different sequence lengths
        ↓
PAD tokens
        ↓
Same tensor shape
        ↓
attention_mask marks valid positions
```

对于 Chat LLM：

```text
messages
 ↓
apply_chat_template()
 ↓
special-token formatted text
 ↓
tokenizer
 ↓
input_ids
 ↓
model.generate()
```

### Interview Questions

**Q1: 为什么中文和英文的 token 数通常不同？**

因为 tokenizer 并不是按照汉字或英文单词固定切分，而是根据训练语料、vocabulary 和 tokenizer algorithm 进行 subword / byte-level 切分。常见字符串可能成为一个 token，不常见字符串则可能被进一步拆分，所以不同语言和不同上下文中的 token 数量都会不同。

**Q2: Tokenizer vocabulary 和 embedding table 有什么关系？**

Vocabulary 将 token 映射为唯一的 token ID，而 embedding table 根据该 token ID 查询对应的 `hidden_size` 维向量。Vocabulary 决定编号，Embedding Table 存储每一个编号对应的模型表示。

**Q3: 为什么 tokenizer 和 model 必须匹配？**

因为模型训练时已经建立了固定的 `token ID → embedding → meaning` 对应关系。如果换用其他 tokenizer，相同文字会产生不同 token ID，模型就会查询错误的 embedding row，从而破坏原本学到的语义映射。