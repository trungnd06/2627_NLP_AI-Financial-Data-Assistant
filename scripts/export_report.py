"""Step 11 from the terminal: export figures and LaTeX tables into reports/."""

from pathlib import Path
import sys

from financial_assistant.reporting import export_report
from financial_assistant.utils.paths import get_project_root

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    out = export_report(get_project_root(Path(__file__)))
    print("figures:", ", ".join(out["figures"]))
    print("tables:", ", ".join(out["tables"]))
