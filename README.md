# Indic Tokenizer Study

A Python benchmark for comparing how efficiently tokenizers represent **Hindi, Marathi, Tamil, and Bengali**. It evaluates GPT-2, TinyLlama, Qwen2.5, and three custom SentencePiece BPE tokenizers on the same held-out text.

On **52,280 Wikipedia test lines** with **603,370 words**, the custom 32k tokenizer averaged **1.69 tokens per word** and used **75.49% fewer tokens than Qwen2.5**, the most token-efficient pretrained baseline in this run. [Full report](results/summary_report.md)

## Benchmark results

**Tokens per whitespace-separated word** (lower means fewer tokens for the same text).

| Tokenizer | Vocabulary size | Hindi | Marathi | Tamil | Bengali | Pooled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-2 | 50,257 | 8.21 | 11.01 | 24.13 | 13.73 | 13.43 |
| TinyLlama | 32,000 | 5.77 | 7.59 | 10.65 | 8.82 | 7.92 |
| Qwen2.5-0.5B | 151,665 | 4.95 | 6.67 | 9.81 | 7.34 | 6.89 |
| Custom 8k | 8,000 | 1.79 | 2.35 | 2.79 | 2.31 | 2.23 |
| Custom 16k | 16,000 | 1.58 | 2.02 | 2.38 | 1.96 | 1.92 |
| **Custom 32k** | **32,000** | **1.43** | **1.78** | **2.06** | **1.69** | **1.69** |

The custom 32k tokenizer used **1,019,543 tokens** across the four test sets. That is **87.42% fewer than GPT-2**, **78.66% fewer than TinyLlama**, and **24.31% fewer than the custom 8k tokenizer**. [Exact measurements](results/metrics_by_tokenizer_language.csv) · [Reduction calculations](results/token_reduction_vs_baseline.csv)

![Bar chart comparing tokens per word for six tokenizers across Hindi, Marathi, Tamil, and Bengali](plots/01_tokens_per_word.png)

## Quick start

Run these commands from the project directory. The recorded benchmark used **Python 3.13.1**. The pipeline runs on a CPU with tokenizer files, so it requires neither a GPU nor an LLM API key.

**Windows Command Prompt**

```cmd
py -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Linux or macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If you already have an active environment such as `.ai_venv`, install the requirements there and continue.

### Run the offline demo

```bash
python scripts/run_all.py --smoke-test
python -m pytest
```

The demo uses [160 bundled sample sentences](data/sample/README.md) and a locally trained stand-in baseline. After installing the dependencies, it runs offline and writes its report and charts to `results/smoke/` and `plots/smoke/`. Use the demo to check the pipeline.

### Run the full benchmark

```bash
python scripts/run_all.py
```

The default run streams the November 2023 Wikipedia subsets from Hugging Face and fetches the pretrained tokenizer files. Check [tokenizer_status.csv](results/tokenizer_status.csv) after the run because an individual baseline can fail to load while the rest of the evaluation completes. [Dataset card](https://huggingface.co/datasets/wikimedia/wikipedia) · [Default configuration](configs/default.yaml)

For a smaller first run with real data, use a separate work directory:

```bash
python scripts/run_all.py --language hi --max-samples 20000 --vocab-size 8000 --workdir runs/pilot-hi
```

The separate work directory gives the pilot its own dataset cache and output folders.

To rerun only evaluation and plotting after the data and custom tokenizers are ready:

```bash
python -m src.evaluation.evaluate_tokenizers
python -m src.visualization.generate_plots
```

### Use your own text

Copy `configs/default.yaml` to `configs/local.yaml`. Under `data.sources`, set each language you plan to run to a UTF-8 file with one text example per line:

```yaml
data:
  sources:
    hi:
      type: local_text
      path: data/raw/my_hindi.txt
      license: "Your corpus license"
```

Keep the other configuration sections from the default file. Run this example with `--language hi` to use only the Hindi source:

```bash
python scripts/run_all.py --config configs/local.yaml --language hi --vocab-size 8000 --workdir runs/local-hi
```

Add `--skip-pretrained` for a custom-only run without baseline downloads. Set `training.train_language_specific` to `true` to include separate tokenizers for each language.

## How the benchmark works

1. **Prepare the corpus.** Extract text, normalize Unicode to NFC, filter by script and length, and remove duplicate lines. Within each language, lines that share a normalized key stay in the same split. The default split targets 90% training, 5% validation, and 5% test.
2. **Train the custom vocabularies.** SentencePiece BPE learns pieces by merging frequent adjacent units. All three recorded vocabularies used the same **797,888 training lines**, with **199,472 from each language**.
3. **Evaluate the tokenizers.** Encode the same test lines for each language and exclude automatically added special tokens. The pretrained checkpoints are `gpt2`, `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, and `Qwen/Qwen2.5-0.5B`.
4. **Write the outputs.** Save the metrics as CSVs, summarize the run in Markdown, and generate six PNG charts.

| Metric | Definition |
| --- | --- |
| Tokens per word | Total tokens divided by total whitespace-separated words. |
| Tokens per sentence | Total tokens divided by the number of processed lines. The evaluator also reports the median and 95th-percentile token counts per line. |
| Characters per token | Total Unicode code points, including spaces, divided by total tokens. |
| Words split | Percentage of aligned words that overlap two or more non-empty token spans. With less than 99% alignment coverage, the default evaluator leaves this metric unavailable. |
| Token reduction | `100 × (baseline tokens − comparison tokens) ÷ baseline tokens`. A positive percentage means the comparison tokenizer used fewer tokens. |
| Pooled and macro averages | Pooled scores use totals across languages. Macro scores give each language equal weight. |

These results describe Wikipedia text from the four languages tested. The split is at the line level, so text from the same article can appear in different splits. Vocabulary size, training data, and normalization can all affect the comparison. Model accuracy, runtime, and cost require separate experiments. Integrating a custom vocabulary into a pretrained LLM requires adapting the model to use the new token IDs.

## Output files

| Location | Contents |
| --- | --- |
| [`results/summary_report.md`](results/summary_report.md) | Test set sizes and best tokenizer by metric and language. |
| [`results/metrics_by_tokenizer_language.csv`](results/metrics_by_tokenizer_language.csv) | Detailed measurements for each tokenizer and language. |
| [`results/metrics_by_tokenizer.csv`](results/metrics_by_tokenizer.csv) | Pooled and macro scores across languages. |
| [`results/token_reduction_vs_baseline.csv`](results/token_reduction_vs_baseline.csv) | Token counts and percentage reductions by baseline. |
| [Vocabulary sizes](results/vocab_size_comparison.csv) and [language-specific comparison](results/multilingual_vs_specific.csv) | Custom vocabulary results and optional per-language comparisons. The recorded run trained shared vocabularies. |
| [Tokenizer status](results/tokenizer_status.csv) and [run metadata](results/run_metadata.json) | Load status, library versions, seed, and SHA-256 hashes of the evaluated text. |
| [`plots/`](plots/) | Tokens per word, tokens per line, word fragmentation, reduction by baseline, vocabulary scaling, and a heatmap. |
| `models/` and `data/processed/` | Generated SentencePiece models and vocabularies, training metadata, cleaned text splits, and a corpus manifest. |

### Load a trained tokenizer

After training the default 32k vocabulary, run this from the project directory:

```python
import sentencepiece as spm

tokenizer = spm.SentencePieceProcessor(
    model_file="models/spm_multi_v32000/spm_multi_v32000.model"
)
print(tokenizer.encode("आज मौसम अच्छा है", out_type=str))
# ['▁आज', '▁मौसम', '▁अच्छा', '▁है']
```

## Project layout

```text
configs/            Real benchmark and offline demo settings
data/sample/        Small corpus for the smoke test
scripts/run_all.py  End-to-end entry point
src/data/           Corpus loading, cleaning, and splitting
src/tokenizers/     Training and tokenizer adapters
src/evaluation/     Metrics, comparisons, and reporting
src/visualization/  Chart generation
tests/              Unit and end-to-end tests
docs/               Report template and article
```

## Reproducibility and license

The benchmark used seed `42`, one SentencePiece training thread, and the dependency versions in [run_metadata.json](results/run_metadata.json). Each model's `training_metadata.json` records the training mix, settings, and hashes. Compare `vocab_sha256` to check vocabulary reproducibility because the binary model can include a temporary path.

The project code is released under the [MIT License](LICENSE). The benchmark's source text has separate terms described on the [Wikimedia Wikipedia dataset card](https://huggingface.co/datasets/wikimedia/wikipedia).

For a longer account of the study, see the [benchmark article](docs/medium-article.html) and the [research report template](docs/report_template.md).

## Troubleshooting

| Issue | What to check |
| --- | --- |
| Missing `yaml` or `protobuf` | Run `python -m pip install -r requirements.txt` in the same environment you use to launch the benchmark. |
| A baseline shows `FAILED` | Read the `detail` column in `tokenizer_status.csv`. Check the connection and checkpoint, then rerun evaluation. |
| SentencePiece reports a vocabulary size error | For a small corpus, try a smaller `--vocab-size`. Use more training text for large vocabularies. |
| Transformers reports that PyTorch is missing | Tokenizer evaluation runs without PyTorch. |


## Research Article

I have published a detailed technical article on Medium covering
the research methodology, dataset preparation, tokenizer training,
benchmark results, vocabulary scaling, and experimental limitations.

📖 **[I Trained a Custom Tokenizer That Uses 75% Fewer Tokens Than Qwen2.5 on Four Indian Languages](https://medium.com/@ninadpatil2518/i-trained-a-custom-tokenizer-that-uses-75-fewer-tokens-than-qwen2-5-on-four-indian-languages-b63afa9355e5)**