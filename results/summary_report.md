    # Tokenizer evaluation summary

    ## Evaluation data

    | Language | Test sentences | Test words |
    |---|---:|---:|
    | Bengali (bn) | 14724 | 170494 |
    | Hindi (hi) | 13120 | 207265 |
    | Marathi (mr) | 11082 | 105444 |
    | Tamil (ta) | 13354 | 120167 |

    ## Best tokenizer per metric and language

    Ties are listed together; missing (unavailable) values are ignored. Tokenizers have different vocabulary sizes, so a larger vocabulary will often win on token counts. Compare like with like before drawing conclusions.

    ### Tokens per word (lower = less fragmentation)

    | Language | Best | Value |
    |---|---|---:|
    | bn | `spm_multi_v32000` | 1.6939 |
    | hi | `spm_multi_v32000` | 1.4259 |
    | mr | `spm_multi_v32000` | 1.7794 |
    | ta | `spm_multi_v32000` | 2.0602 |

    ### Tokens per sentence (lower = shorter sequences)

    | Language | Best | Value |
    |---|---|---:|
    | bn | `spm_multi_v32000` | 19.6145 |
    | hi | `spm_multi_v32000` | 22.5263 |
    | mr | `spm_multi_v32000` | 16.9303 |
    | ta | `spm_multi_v32000` | 18.5392 |

    ### Characters per token (higher = denser tokens)

    | Language | Best | Value |
    |---|---|---:|
    | bn | `spm_multi_v32000` | 4.0264 |
    | hi | `spm_multi_v32000` | 3.7460 |
    | mr | `spm_multi_v32000` | 3.8552 |
    | ta | `spm_multi_v32000` | 4.3746 |

    ### % words split into >=2 tokens (lower = fewer split words)

    | Language | Best | Value |
    |---|---|---:|
    | bn | `spm_multi_v32000` | 40.1082 |
    | hi | `spm_multi_v32000` | 26.1404 |
    | mr | `spm_multi_v32000` | 46.4000 |
    | ta | `spm_multi_v32000` | 58.3305 |

    ### Pooled over all languages (tokens per word)

    | Rank | Tokenizer | Pooled tokens/word | Macro tokens/word |
    |---:|---|---:|---:|
    | 1 | `spm_multi_v32000` | 1.6897 | 1.7399 |
    | 2 | `spm_multi_v16000` | 1.9229 | 1.9850 |
    | 3 | `spm_multi_v8000` | 2.2326 | 2.3087 |
    | 4 | `qwen2_5` | 6.8942 | 7.1934 |
    | 5 | `llama2_tinyllama` | 7.9192 | 8.2052 |
    | 6 | `gpt2` | 13.4303 | 14.2705 |

    ## How to read this

    * **Token-count reduction**, **word fragmentation** and **language-model quality** are three different things. Fewer tokens does not by itself mean better understanding, accuracy or faster useful inference.
    * Tokens per word is only a proxy: it depends on vocabulary size, normalisation, the corpus and the script, and it ignores whether the pieces are linguistically meaningful.
    * A custom tokenizer cannot replace a pretrained LLM's tokenizer without changing the model's embedding matrix and output layer (i.e. retraining/adapting the model).
