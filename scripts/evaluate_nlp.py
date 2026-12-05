"""Steps 05/09 (NLP): run methods on a benchmark split and score them.

  python scripts/evaluate_nlp.py --split dev  --methods rule_based hybrid
  python scripts/evaluate_nlp.py --split test --final            # step 09, all methods

LLM methods use the provider in configs/app.yaml (nlp.llm_provider): Gemini needs GEMINI_API_KEY, Claude needs
`ant auth login` or ANTHROPIC_API_KEY; without credentials they are skipped. Gemini answers are cached in
data/llm_cache, so a run stopped by the free-tier daily quota resumes the next day at no extra cost.
"""

import argparse
import json
from pathlib import Path
import sys

from financial_assistant.nlp.experiment import load_configs, run_methods
from financial_assistant.nlp.generator import METHODS
from financial_assistant.nlp.llm import credentials_present, llm_settings, load_local_env
from financial_assistant.utils.paths import get_project_root


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--methods", nargs="*", default=list(METHODS))
    parser.add_argument("--final", action="store_true", help="required for the test split (step 09)")
    parser.add_argument("--run-id", default="nlp_bench_v2")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    root = get_project_root(Path(__file__))
    app, ev = load_configs(root)
    methods = args.methods
    load_local_env(root)
    provider, model = llm_settings(app["nlp"])
    if not credentials_present(provider):
        skipped = [m for m in methods if m.startswith("llm")]
        methods = [m for m in methods if not m.startswith("llm")]
        if skipped:
            print(f"No {provider} credentials: skipping", ", ".join(skipped))
    out = run_methods(root, app, ev, args.split, methods, args.run_id, allow_test=args.final)
    print(json.dumps(out["summaries"], ensure_ascii=False, indent=1))
    print(out["by_type"].to_string())
    print("saved to", out["out_dir"])


if __name__ == "__main__":
    main()
