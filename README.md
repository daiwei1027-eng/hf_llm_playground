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

## 当日产出

```bash
git commit -m "feat: initialize Hugging Face LLM playground"
```