"""Bundle the report and the slides for Overleaf (no local TeX installation needed).

    python scripts/package_reports.py
    -> reports/build/report_overleaf.zip   (upload into a project created from the official ACL template)
    -> reports/build/slides_overleaf.zip   (upload as a new blank project; compiler: XeLaTeX)
"""

from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REPORT_FIGURES = ["fig_architecture.pdf", "fig_risk_prauc.pdf", "app_assistant.png"]
SLIDE_FIGURES = ["fig_architecture.pdf", "fig_risk_prauc.pdf", "fig_ablation.pdf", "app_assistant.png",
                 "app_company.png"]


def bundle(target: Path, files: dict):
    target.parent.mkdir(parents=True, exist_ok=True)
    missing = [str(src) for src in files.values() if not src.is_file()]
    if missing:
        raise FileNotFoundError(f"Run scripts/export_report.py and the screenshots first; missing: {missing}")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for arcname, src in sorted(files.items()):
            z.write(src, arcname)
    print(f"{target.relative_to(ROOT)}: {len(files)} files")


def main():
    paper, figs, slides = ROOT / "reports" / "paper", ROOT / "reports" / "figures", ROOT / "reports" / "slides"
    report = {"main.tex": paper / "main.tex", "references.bib": paper / "references.bib"}
    used = set(__import__("re").findall(r"input\{tables/([^}]+)\}", (paper / "main.tex").read_text(encoding="utf-8")))
    report.update({f"tables/{n}": paper / "tables" / n for n in sorted(used)})   # only tables the paper inputs
    report.update({f"figures/{n}": figs / n for n in REPORT_FIGURES})
    bundle(ROOT / "reports" / "build" / "report_overleaf.zip", report)
    deck = {"slides.tex": slides / "slides.tex"}
    deck.update({f"Fonts/{p.name}": p for p in sorted((slides / "Fonts").glob("*.ttf"))})
    deck.update({f"Image/{p.name}": p for p in sorted((slides / "Image").glob("*.png"))})
    deck.update({f"figures/{n}": figs / n for n in SLIDE_FIGURES})
    bundle(ROOT / "reports" / "build" / "slides_overleaf.zip", deck)


if __name__ == "__main__":
    main()
