"""Step 04 from the terminal: build the frozen Text-to-Pandas benchmark (questions + gold results)."""

from collections import Counter
from pathlib import Path
import sys

from financial_assistant.nlp.experiment import build_benchmark, load_configs
from financial_assistant.utils.paths import get_project_root


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    root = get_project_root(Path(__file__))
    app, ev = load_configs(root)
    out = build_benchmark(root, app, ev)
    m = out["manifest"]
    print(f"{m['questions']} questions -> {m['by_split']}")
    print("actions:", m["by_action"])
    print("relabelled no_data (empty gold) by type:",
          dict(Counter(q["query_type"] for q in out["questions"]
                       if q["expected_action"] == "no_data" and q["query_type"] != "no_data")))


if __name__ == "__main__":
    main()
