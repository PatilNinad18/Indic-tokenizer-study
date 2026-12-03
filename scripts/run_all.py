"""One-command end-to-end runner.

    python scripts/run_all.py --smoke-test        # offline, seconds, sample corpus
    python scripts/run_all.py                     # real experiment (default config)

Order: prepare data -> (smoke only: train stand-in) -> train SentencePiece ->
evaluate -> plots.  Stops at the first failing step with a clear message.
Run from the repository root.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import add_common_args, config_from_args  # noqa: E402
from src.data import prepare_data  # noqa: E402
from src.evaluation import evaluate_tokenizers  # noqa: E402
from src.tokenizers import train_sentencepiece, train_standin  # noqa: E402
from src.visualization import generate_plots  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--vocab-size", type=int, nargs="+", default=None)
    p.add_argument("--skip-pretrained", action="store_true", help="do not evaluate Hugging Face tokenizers")
    args = p.parse_args(argv)
    cfg = config_from_args(args)

    common = []
    if args.config:
        common += ["--config", args.config]
    if args.smoke_test:
        common += ["--smoke-test"]
    if args.language:
        common += ["--language", *args.language]
    if args.workdir:
        common += ["--workdir", args.workdir]

    steps = [("1/5 prepare data", lambda: prepare_data.main(common + (["--max-samples", str(args.max_samples)] if args.max_samples and not args.smoke_test else [])))]
    if cfg.get("standin", {}).get("enabled"):
        steps.append(("2/5 train offline stand-in (smoke only)", lambda: train_standin.main(common)))
    train_args = common + (["--vocab-size", *map(str, args.vocab_size)] if args.vocab_size else [])
    steps.append(("3/5 train SentencePiece", lambda: train_sentencepiece.main(train_args)))
    eval_args = list(common)
    if args.max_samples:
        eval_args += ["--max-samples", str(args.max_samples)]
    if args.batch_size:
        eval_args += ["--batch-size", str(args.batch_size)]
    if args.skip_pretrained:
        eval_args += ["--skip-pretrained"]
    steps.append(("4/5 evaluate", lambda: evaluate_tokenizers.main(eval_args)))
    steps.append(("5/5 plots", lambda: generate_plots.main(common)))

    for label, fn in steps:
        print(f"\n=== {label} ===", flush=True)
        t0 = time.time()
        try:
            fn()
        except (FileNotFoundError, ValueError, RuntimeError) as e:
            print(f"\nSTEP FAILED [{label}]: {e}", file=sys.stderr)
            return 1
        print(f"--- done in {time.time() - t0:.1f}s", flush=True)
    print("\nAll steps finished. See the results and plots directories from your config.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
