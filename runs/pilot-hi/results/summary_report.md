# Tokenizer evaluation summary

## Evaluation data

| Language | Test sentences | Test words |
|---|---:|---:|
| Hindi (hi) | 1217 | 18655 |

## Best tokenizer per metric and language

Ties are listed together; missing (unavailable) values are ignored. Tokenizers have different vocabulary sizes, so a larger vocabulary will often win on token counts. Compare like with like before drawing conclusions.

### Tokens per word (lower = less fragmentation)

| Language | Best | Value |
|---|---|---:|
| hi | `spm_multi_v8000` | 1.4563 |

### Tokens per sentence (lower = shorter sequences)

| Language | Best | Value |
|---|---|---:|
| hi | `spm_multi_v8000` | 22.3229 |

### Characters per token (higher = denser tokens)

| Language | Best | Value |
|---|---|---:|
| hi | `spm_multi_v8000` | 3.7286 |

### % words split into >=2 tokens (lower = fewer split words)

| Language | Best | Value |
|---|---|---:|
| hi | `spm_multi_v8000` | 26.3093 |

### Pooled over all languages (tokens per word)

| Rank | Tokenizer | Pooled tokens/word | Macro tokens/word |
|---:|---|---:|---:|
| 1 | `spm_multi_v8000` | 1.4563 | 1.4563 |
| 2 | `qwen2_5` | 5.0222 | 5.0222 |
| 3 | `llama2_tinyllama` | 5.8529 | 5.8529 |
| 4 | `gpt2` | 8.3727 | 8.3727 |

## How to read this

* **Token-count reduction**, **word fragmentation** and **language-model quality** are three different things. Fewer tokens does not by itself mean better understanding, accuracy or faster useful inference.
* Tokens per word is only a proxy: it depends on vocabulary size, normalisation, the corpus and the script, and it ignores whether the pieces are linguistically meaningful.
* A custom tokenizer cannot replace a pretrained LLM's tokenizer without changing the model's embedding matrix and output layer (i.e. retraining/adapting the model).
