# Tokenization Efficiency for Hindi, Marathi, Tamil and Bengali: Existing vs Custom SentencePiece Tokenizers

*(Template – fill every section from `results/` after a real run. Remove this line.)*

## Abstract
<!-- 3-5 sentences: question, data, method, main measured result, main caveat. -->

## 1. Introduction and research questions
<!-- Motivation (cost/context length per token). The four questions from the README. -->

## 2. Methodology
### 2.1 Tokenizers evaluated
<!-- Table: name, checkpoint id + revision, vocab size, license, date accessed. State GPT-2 is a legacy baseline. -->
### 2.2 Custom tokenizers
<!-- SentencePiece version, BPE, vocab sizes, character_coverage, byte_fallback, balance mode, seed, training split only. -->
### 2.3 Metrics
<!-- Word definition, token counting (no special tokens), tokens/word, chars/token, multi-token %, reduction formula. -->

## 3. Datasets
<!-- Source, license, collection date, cleaning settings, per-language lines/words/chars/MB, split sizes (from manifest.json). -->

## 4. Experimental setup
<!-- Config file + git commit, seed, library versions (run_metadata.json), hardware, test-set hashes, max_samples. -->

## 5. Results
<!-- Insert tables from CSVs and figures from plots/. Report only measured numbers. -->
### 5.1 Existing tokenizers
### 5.2 Custom tokenizers and vocabulary size
### 5.3 Multilingual vs language-specific
### 5.4 Differences across languages and scripts

## 6. Discussion
<!-- Interpret. Separate token-count reduction, word fragmentation and model quality. Do not claim downstream benefit. -->

## 7. Limitations
<!-- Corpus register/representativeness, vocabulary-size confound, normalization, whitespace-word definition,
     no perplexity/downstream evaluation, custom tokenizer cannot be dropped into a pretrained LLM. -->

## 8. Conclusion
<!-- What was established, what was not, next steps (e.g. train/adapt a model with the new vocabulary). -->

## Reproducibility statement
<!-- Commands, config, versions, hashes, data availability. -->
