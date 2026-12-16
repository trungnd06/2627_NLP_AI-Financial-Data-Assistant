"""Step 11: export the frozen results as figures (PNG/PDF) and LaTeX tables for the ACL report.

Only reads artifacts written by steps 03-09; never recomputes or tunes anything.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from .data.features import load_analytics  # noqa: E402
from .utils.paths import project_path  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GOOD, BAD, NEUTRAL = "#0aac23", "#dc3c3d", "#9a9a9a"
ROLE_EN = {"pilot": "Pilot", "risk_candidate": "Risk candidates", "matched_control": "Matched controls",
           "market_control": "Market population"}
METHOD_EN = {"P0": "P0 persistence", "B0": "B0 LR, last quarter", "B1": "B1 LR, 4-quarter history (H)",
             "B2": "B2 H + frequent patterns", "B3": "B3 H + pooled emerging", "C1": "C1 H + industry thresholds",
             "B4": "B4 H + industry-mined emerging", "B1X": "B1X LR, extended history (8q + raw signals)"}
# Risk v3 (distress-onset label, itemset patterns): P0 is the last-quarter loss rule, B4 mines with back-off.
METHOD_EN_V3 = {**METHOD_EN, "P0": "P0 last-quarter loss rule", "B4": "B4 H + industry-mined emerging (back-off)"}
SIGNAL_EN = {"net_income": "loss", "cfo": r"neg.\ CFO", "debt_to_assets": "high debt", "net_margin": "low margin",
             "revenue_yoy": "revenue drop", "accruals_to_assets": "high accruals"}


def _pattern_tex(pattern, signals) -> str:
    """Itemset elements such as ``1..1..`` in words (``loss+low margin``); legacy 3-bit tokens unchanged."""
    if signals and all(set(e) <= {"1", "."} and len(e) == len(signals) for e in pattern):
        words = ["+".join(SIGNAL_EN.get(s["column"], s["id"]) for c, s in zip(e, signals) if c == "1") for e in pattern]
    else:
        words = [rf"\texttt{{{e}}}" for e in pattern]
    return r" $\rightarrow$ ".join(words)


def _style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _tex_escape(text) -> str:
    return (str(text).replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%")
            .replace("_", r"\_").replace("#", r"\#").replace("→", r"$\rightarrow$"))


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _adverse_rate(frame: pd.DataFrame) -> float:
    """Share of firm-quarters with a loss AND negative CFO, among quarters where both are known."""
    known = frame.loc[frame.net_income.notna() & frame.cfo.notna()]
    return float(((known.net_income < 0) & (known.cfo < 0)).mean()) if len(known) else float("nan")


ROBUST_NAMES = {"original": "Original wording", "no_diacritics": "No diacritics$^\\dagger$",
                "lowercase": "All lower case$^\\dagger$", "typo": "One typo", "filler": "Polite filler",
                "teencode": "Chat abbreviations$^\\dagger$", "chat_style": "Chat style (all above, no typo)",
                "chat_style_typo": "Chat style + typo"}


def _export_robustness(nlp_base: Path, tabs: Path, figs: Path, summary: dict):
    """Rule-based robustness before the spelling/abbreviation fixes (frozen draw) and after (fresh draw)."""
    before = nlp_base / "nlp_robustness_prefix" / "accuracy.csv"
    after = nlp_base / "nlp_robustness" / "accuracy_salt-v2.csv"
    if not (before.is_file() and after.is_file()):
        return
    cols = {"Rules, before fix": pd.read_csv(before, encoding="utf-8-sig"),
            "Rules, after fix (fresh draw)": pd.read_csv(after, encoding="utf-8-sig")}
    for path in sorted((nlp_base / "nlp_robustness").glob("accuracy_*llm*_salt-v2.csv")):
        frame = pd.read_csv(path, encoding="utf-8-sig")
        for method, g in frame.groupby("method", sort=False):
            cols[f"{method} (n={int(g.n.iloc[0])})"] = g
    names = list(cols)
    lines = [r"\begin{tabular}{l" + "r" * len(names) + "}", r"\toprule",
             "Perturbation & " + " & ".join(_tex_escape(n) for n in names) + r" \\", r"\midrule"]
    table = {}
    for p, label in ROBUST_NAMES.items():
        cells = []
        for name in names:
            row = cols[name].loc[cols[name].perturbation.eq(p)]
            if row.empty:
                cells.append("--")
                continue
            r = row.iloc[0]
            mark = "$^{*}$" if p != "original" and r.p_holm < 0.05 else ""
            cells.append(f"{r.accuracy * 100:.1f}{mark}")
            table.setdefault(p, {})[name] = {"accuracy": float(r.accuracy), "p_holm": float(r.p_holm), "n": int(r.n)}
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tabs / "nlp_robustness.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary["nlp_robustness"] = table
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    perts = [p for p in ROBUST_NAMES if p != "original"]
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        frame = cols[name].set_index("perturbation")
        vals = [frame.accuracy.get(p, float("nan")) * 100 for p in perts]
        xs = [j + (i - (len(names) - 1) / 2) * width for j in range(len(perts))]
        ax.bar(xs, vals, width=width * 0.9, color=SERIES[i], label=name)
    ax.set_xticks(range(len(perts)))
    ax.set_xticklabels(["no diacr.", "lower", "typo", "filler", "abbrev.", "chat", "chat+typo"], fontsize=7)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)", color=INK2, fontsize=8)
    _style(ax)
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    _save(fig, figs, "fig_robustness")


def _export_nlp_analysis(nlp_base: Path, tabs: Path, summary: dict):
    """Error taxonomy, cost and significant paired differences from scripts/analyze_nlp.py."""
    base = nlp_base / "nlp_analysis"
    if not (base / "errors.csv").is_file():
        return
    errors = pd.read_csv(base / "errors.csv", encoding="utf-8-sig")
    cost = pd.read_csv(base / "cost.csv", encoding="utf-8-sig")
    pairwise = pd.read_csv(base / "pairwise.csv", encoding="utf-8-sig")
    groups = {"Refused answerable": ["over_refusal"], "Answered unanswerable": ["unsupported_answer"],
              "Wrong refusal type": ["wrong_refusal_type"], "Code failed": ["runtime_error", "llm_unavailable"],
              "Wrong rows": ["wrong_rows"], "Wrong values": ["wrong_values", "wrong_scalar", "other"]}
    split_names = {"test": "Test", "stress_v1": "Stress v1", "stress_v2": "Stress v2", "stress_v3": "Stress v3"}
    lines = [r"\begin{tabular}{ll" + "r" * (len(groups) + 1) + "}", r"\toprule",
             "Split & Method & Correct & " + " & ".join(groups) + r" \\", r"\midrule"]
    for split in split_names:
        part = errors.loc[errors.split.eq(split)]
        for row in part.itertuples(index=False):
            d = row._asdict()
            cells = [str(int(sum(d.get(c, 0) or 0 for c in cs))) for cs in groups.values()]
            lines.append(f"{split_names[split]} & {_tex_escape(d['method'])} & {int(d.get('correct', 0))} & "
                         + " & ".join(cells) + r" \\")
        if len(part):
            lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (tabs / "nlp_errors.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    test = cost.loc[cost.split.eq("test")]
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Method & LLM share & p50 ms & p95 ms & In tok./q & Out tok./q & Repair rate \\", r"\midrule"]
    for r in test.itertuples():
        repair = "--" if pd.isna(r.repair_rate) else f"{r.repair_rate * 100:.0f}\\%"
        lines.append(f"{_tex_escape(r.method)} & {r.llm_share * 100:.0f}\\% & {r.latency_p50_ms:.0f} & "
                     f"{r.latency_p95_ms:.0f} & {r.input_tokens_per_q:.0f} & {r.output_tokens_per_q:.0f} & {repair} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tabs / "nlp_cost.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary["nlp_cost_test"] = test.round(3).to_dict("records")
    summary["nlp_significant_pairs"] = pairwise.loc[pairwise.p_holm < 0.05].round(4).to_dict("records")


def export_report(root, app_config_path="configs/app.yaml") -> dict:
    root = Path(root)
    app = yaml.safe_load(project_path(root, app_config_path).read_text(encoding="utf-8"))
    risk_cfg = yaml.safe_load(project_path(root, app["risk_config"]).read_text(encoding="utf-8"))
    rv, bv = risk_cfg["risk_version"], app["benchmark_version"]
    itemset = (risk_cfg.get("encoder") or {}).get("type") == "itemset"
    method_en = METHOD_EN_V3 if itemset else METHOD_EN
    signals = (risk_cfg.get("encoder") or {}).get("signals")
    figs, tabs = project_path(root, "reports/figures"), project_path(root, "reports/paper/tables")
    tabs.mkdir(parents=True, exist_ok=True)
    data = load_analytics(root, app["feature_version"])
    df, companies = data["df"], data["companies"]
    summary = {"feature_version": app["feature_version"], "risk_version": rv, "benchmark_version": bv}

    # ---------------------------------------------------------------- data
    roles = companies.sample_role.value_counts()
    rows = []
    for role in ("pilot", "risk_candidate", "matched_control", "market_control"):
        sub = df.loc[df.sample_role.eq(role)]
        rows.append({"Group": ROLE_EN[role], "Companies": int(roles.get(role, 0)), "Company-quarters": len(sub),
                     "Loss rate": sub.is_loss.mean() * 100, "Neg. CFO rate": sub.negative_cfo.mean() * 100,
                     "Adverse rate": _adverse_rate(sub) * 100})
    data_tab = pd.DataFrame(rows)
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Group & Firms & Firm-qtrs & Loss \% & CFO$<$0 \% & Adverse \% \\", r"\midrule"]
    for r in data_tab.itertuples():
        lines.append(f"{r.Group} & {r.Companies} & {getattr(r, '_3'):,} & {getattr(r, '_4'):.1f} & "
                     f"{getattr(r, '_5'):.1f} & {getattr(r, '_6'):.1f} \\\\")
    lines += [r"\midrule", f"Total & {len(companies)} & {len(df):,} & {df.is_loss.mean() * 100:.1f} & "
              f"{df.negative_cfo.mean() * 100:.1f} & {_adverse_rate(df) * 100:.1f} \\\\",
              r"\bottomrule", r"\end{tabular}"]
    (tabs / "data.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary["data"] = {"companies": int(len(companies)), "company_quarters": int(len(df)),
                       "industries": int(df.industry.nunique()), "periods": [df.period.min(), df.period.max()]}
    # Data quality: provider placeholders and annual coverage (manifests written by steps 02 and 03).
    fman = _read_json(project_path(root, f"artifacts/manifests/{app['feature_version']}/features_manifest.json")) or {}
    processed = (fman.get("config") or {}).get("input_processed_version")
    quality = _read_json(project_path(root, f"data/processed/{processed}/quality_report.json")) if processed else None
    flags = (quality or {}).get("quality_flag_counts", {})
    dfy = data["dfy"]
    summary["data_quality"] = {
        "provider_zero_placeholder_observations": flags.get("provider_zero_placeholder"),
        "provider_zero_total_observations": flags.get("provider_zero_total"),
        "cfo_missing_share": round(float(df.cfo.isna().mean()), 4),
        "annual_source_by_year": {int(y): g.annual_source.value_counts().to_dict() for y, g in dfy.groupby("year")}
        if "annual_source" in dfy else None,
        "annual_net_income_firms_by_year": dfy.loc[dfy.net_income.notna()].groupby("year").ticker.nunique().to_dict(),
    }

    by_period = df.groupby("period").agg(loss=("is_loss", "mean"), neg_cfo=("negative_cfo", "mean"))
    known = df.loc[df.net_income.notna() & df.cfo.notna()]
    by_period["adverse"] = known.assign(a=(known.net_income < 0) & (known.cfo < 0)).groupby("period").a.mean()
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    for i, (col, label) in enumerate((("neg_cfo", "Negative CFO"), ("loss", "Net loss"),
                                      ("adverse", "Loss and negative CFO (label)"))):
        ax.plot(by_period.index, by_period[col] * 100, color=SERIES[i], linewidth=2, label=label)
    ax.set_ylabel("% of reporting firms", color=INK2, fontsize=8)
    ax.set_xticks(range(0, len(by_period), 4))
    ax.set_xticklabels(by_period.index[::4])
    _style(ax)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    _save(fig, figs, "fig_signals")

    # ---------------------------------------------------------------- NLP
    nlp_base = project_path(root, f"evaluation/results/{bv}")
    nlp = {}
    # stress_v2_prefix: the frozen hand-written v2 set scored BEFORE the parser fixes (held-out estimate);
    # stress / stress_v2: after the fixes (v2 then informed the fixes, so it is no longer held-out).
    for split in ("dev", "test", "stress_prefix", "stress", "stress_v2_prefix", "stress_v2", "stress_v3"):
        s = _read_json(nlp_base / f"nlp_{split}" / "summary.json")
        if s:
            nlp[split] = s["methods"]
    bench = _read_json(project_path(root, f"evaluation/questions/{bv}/benchmark_manifest.json"))
    summary["nlp"] = nlp
    if nlp:
        methods = sorted({m for v in nlp.values() for m in v}, key=["rule_based", "hybrid", "llm_schema", "llm_dict",
                                                                     "llm_full"].index)
        lines = [r"\begin{tabular}{llrrrr}", r"\toprule", r"Split & Method & EX & Action & Overall & ms \\", r"\midrule"]
        split_names = {"test": "Template test", "stress": "Stress v1 (36)", "stress_v2_prefix": "Stress v2 held-out (38)",
                       "stress_v2": "Stress v2 after fixes", "dev": "Template dev",
                       "stress_v3": "Stress v3 chat held-out (29)"}
        for split in ("test", "stress_v2_prefix", "stress_v3", "stress", "stress_v2", "dev"):
            if split not in nlp:
                continue
            for m in methods:
                if m in nlp.get(split, {}):
                    v = nlp[split][m]
                    lines.append(f"{split_names[split]} & {_tex_escape(m)} & {v['execution_accuracy'] * 100:.1f} & "
                                 f"{v['action_accuracy'] * 100:.1f} & {v['overall_accuracy'] * 100:.1f} & "
                                 f"{v['mean_latency_ms']:.0f} \\\\")
            lines.append(r"\midrule")
        lines[-1] = r"\bottomrule"
        lines.append(r"\end{tabular}")
        (tabs / "nlp.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        # Compact paper table: overall accuracy, one row per evaluation set, one column per method.
        # Held-out rows are the first score of a frozen set; LLM prompts were fixed on dev, so LLM columns are
        # held-out on every stress row, while the rule-based "after fixes" rows are not.
        rows = (("dev", "Template dev (60)"), ("test", "Template test (60)"),
                ("stress_prefix", "Stress v1 (36), held-out"), ("stress_v2_prefix", "Stress v2 (38), held-out"),
                ("stress_v3", "Stress v3 chat (29), held-out"), ("stress", "Stress v1 after fixes"),
                ("stress_v2", "Stress v2 after fixes"))
        head = " & ".join(_tex_escape(m) for m in methods)
        lines = [r"\begin{tabular}{l" + "r" * len(methods) + "}", r"\toprule", f"Evaluation set & {head} \\\\",
                 r"\midrule"]
        for split, name in rows:
            if split not in nlp:
                continue
            # Prefix snapshots were scored before any LLM was configured (hybrid then fell back to the rules).
            shown = {"rule_based"} if split.endswith("_prefix") else set(nlp[split])
            cells = [f"{nlp[split][m]['overall_accuracy'] * 100:.1f}" if m in shown else "--" for m in methods]
            lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
            if split in ("test", "stress_v3"):
                lines.append(r"\midrule")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (tabs / "nlp_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        fig, ax = plt.subplots(figsize=(4.6, 2.7))
        splits = [s for s in ("test", "stress_v2_prefix", "stress_v3", "stress_v2") if s in nlp]
        tick = {"test": "Template test (60)", "stress_v2_prefix": "Stress v2\nheld-out (38)",
                "stress_v2": "Stress v2: rules post-fix,\nLLM held-out", "stress_v3": "Stress v3 chat\nheld-out (29)"}
        width = 0.8 / max(1, len(methods))
        for i, m in enumerate(methods):
            vals = [nlp[s].get(m, {}).get("overall_accuracy", float("nan")) * 100 for s in splits]
            xs = [j + (i - (len(methods) - 1) / 2) * width for j in range(len(splits))]
            ax.bar(xs, vals, width=width * 0.9, color=SERIES[i], label=m)
        ax.set_xticks(range(len(splits)))
        ax.set_xticklabels([tick[s] for s in splits], fontsize=7)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Overall accuracy (%)", color=INK2, fontsize=8)
        _style(ax)
        ax.legend(frameon=False, fontsize=6.5, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  handlelength=1.0, columnspacing=0.8)
        _save(fig, figs, "fig_nlp")
    if bench:
        summary["benchmark"] = {k: bench[k] for k in ("questions", "by_split", "by_action")}
    lex = _read_json(nlp_base / "nlp_ablation" / "summary.json")
    if lex:
        names = {"full": "Full lexicon", "no_synonyms": "$-$ metric synonyms/abbrev.",
                 "no_aliases": "$-$ company/industry aliases", "no_lexicon": "$-$ both"}
        lex_splits = [s for s in ("dev", "test", "stress", "stress_v2") if s in lex["splits"]]
        header = {"dev": "Dev (60)", "test": "Test (60)", "stress": "Stress v1 (36)", "stress_v2": "Stress v2 (38)"}
        lines = [r"\begin{tabular}{l" + "r" * len(lex_splits) + "}", r"\toprule",
                 "Rule-based variant & " + " & ".join(header[s] for s in lex_splits) + r" \\", r"\midrule"]
        for v in names:
            cells = []
            for split in lex_splits:
                s = lex["splits"][split][v]
                mark = "$^{*}$" if v != "full" and s["vs_full"]["p_value"] < 0.05 else ""
                cells.append(f"{s['overall_accuracy'] * 100:.1f}{mark}")
            lines.append(f"{names[v]} & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (tabs / "nlp_lexicon.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        summary["nlp_lexicon_ablation"] = {s: {v: {"overall": d["overall_accuracy"], **d["vs_full"]}
                                               for v, d in lex["splits"][s].items()} for s in lex["splits"]}
    _export_robustness(nlp_base, tabs, figs, summary)
    _export_nlp_analysis(nlp_base, tabs, summary)

    # ---------------------------------------------------------------- risk
    final = project_path(root, f"evaluation/results/{rv}/final")
    split_manifest = _read_json(project_path(root, f"artifacts/manifests/{rv}/split.json"))
    if (final / "risk_metrics.csv").is_file():
        metrics = pd.read_csv(final / "risk_metrics.csv")
        ablation = pd.read_csv(final / "ablation_deltas.csv")
        registry = _read_json(project_path(root, f"artifacts/manifests/{rv}/comparison_registry.json"))
        val = {m["method_id"]: m["validation"]["pr_auc"] for m in registry["methods"]}
        lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
                 r"Method & Val PR-AUC & Test PR-AUC [95\% CI] & ROC-AUC & F1 & Recall \\", r"\midrule"]
        for r in metrics.itertuples():
            lines.append(f"{_tex_escape(method_en.get(r.method_id, r.method_id))} & {val.get(r.method_id, float('nan')):.3f} & "
                         f"{r.pr_auc:.3f} [{r.pr_auc_lo:.3f}, {r.pr_auc_hi:.3f}] & {r.roc_auc:.3f} & {r.f1:.3f} & "
                         f"{r.recall:.3f} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (tabs / "risk.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        lines = [r"\begin{tabular}{lrr}", r"\toprule", r"Comparison & $\Delta$ PR-AUC [95\% CI] & $P(\Delta\le 0)$ \\",
                 r"\midrule"]
        for r in ablation.itertuples():
            lines.append(f"{_tex_escape(r.comparison).replace('−', '$-$')} & {r.delta_pr_auc:+.3f} "
                         f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}] & {r.p_delta_le_0:.3f} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (tabs / "ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        # Forest plots
        for name, labels, est, lo, hi, ref in (
            ("fig_risk_prauc", [method_en.get(m, m) for m in metrics.method_id], metrics.pr_auc, metrics.pr_auc_lo,
             metrics.pr_auc_hi, float(metrics.base_rate.iloc[0])),
            ("fig_ablation", [c.replace("−", "-") for c in ablation.comparison], ablation.delta_pr_auc,
             ablation.ci_low, ablation.ci_high, 0.0)):
            fig, ax = plt.subplots(figsize=(5.2, 0.38 * len(labels) + 0.7))
            ys = list(range(len(labels)))[::-1]
            for y, e, a, b in zip(ys, est, lo, hi):
                sig = a > ref or b < ref
                c = (GOOD if e > ref else BAD) if sig else NEUTRAL
                ax.plot([a, b], [y, y], color=c, linewidth=2, solid_capstyle="round")
                ax.plot([e], [y], "o", color=c, markersize=6, markeredgecolor="white", markeredgewidth=1.5)
            ax.axvline(ref, color=INK2, linewidth=1)
            ax.set_yticks(ys)
            ax.set_yticklabels(labels, fontsize=8, color=INK)
            ax.set_xlabel("PR-AUC (test)" if name == "fig_risk_prauc" else "Paired PR-AUC difference (test)",
                          color=INK2, fontsize=8)
            _style(ax, grid_axis="x")
            _save(fig, figs, name)
        summary["risk"] = {
            "selected": registry and _read_json(project_path(root, f"artifacts/manifests/{rv}/selected_model.json")),
            "test": metrics.to_dict("records"), "ablation": ablation.to_dict("records"),
            "splits": split_manifest["summary"] if split_manifest else None}
    # Post-hoc diagnostic: pattern methods forced to keep >= 1 pattern (scripts/run_risk_sensitivity.py).
    forced = project_path(root, f"evaluation/results/{rv}/sensitivity/forced_patterns.csv")
    if forced.is_file():
        sens = pd.read_csv(forced)
        lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
                 r"Forced variant & Patterns & Val PR-AUC & Test PR-AUC [95\% CI] & $\Delta$ vs B1 [95\% CI] \\",
                 r"\midrule"]
        for r in sens.itertuples():
            lines.append(f"{r.method_id} & {r.n_patterns} & {r.val_pr_auc:.3f} & {r.test_pr_auc:.3f} "
                         f"[{r.test_pr_auc_lo:.3f}, {r.test_pr_auc_hi:.3f}] & {r.delta_vs_B1:+.3f} "
                         f"[{r.delta_lo:+.3f}, {r.delta_hi:+.3f}] \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (tabs / "risk_sensitivity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        summary.setdefault("risk", {})["forced_patterns_post_hoc"] = sens.to_dict("records")
    # Top emerging patterns (pooled, industry-threshold encoder).
    pat = _read_json(project_path(root, f"artifacts/patterns/{rv}/industry/patterns.json"))
    if pat:
        lines = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Pattern & Supp.\ risk & Supp.\ normal & GR & Firms \\",
                 r"\midrule"]
        for p in pat["emerging"][:8]:
            g = p.get("smoothed_gr", p["growth_rate"])
            gr = "$\\infty$" if g is None else f"{g:.2f}"
            lines.append(f"{_pattern_tex(p['pattern'], signals if itemset else None)} & {p['support_risk'] * 100:.1f}\\% & "
                         f"{p['support_normal'] * 100:.1f}\\% & {gr} & {p['companies_risk']} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (tabs / "patterns.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if itemset:
        _export_risk_versions(root, rv, tabs, summary)
    out = project_path(root, "reports/paper/results_summary.json")
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return {"figures": sorted(p.name for p in figs.glob("*.png")), "tables": sorted(p.name for p in tabs.glob("*.tex")),
            "summary": summary}


def _risk_version_row(root, config_path) -> dict | None:
    cfg = yaml.safe_load(project_path(root, config_path).read_text(encoding="utf-8"))
    rv = cfg["risk_version"]
    split = _read_json(project_path(root, f"artifacts/manifests/{rv}/split.json"))
    selected = _read_json(project_path(root, f"artifacts/manifests/{rv}/selected_model.json"))
    metrics_path = project_path(root, f"evaluation/results/{rv}/final/risk_metrics.csv")
    if not (split and selected and metrics_path.is_file()):
        return None
    m = pd.read_csv(metrics_path).set_index("method_id")
    test = next(r for r in split["summary"] if r["split"] == "test")
    scores_path = project_path(root, f"data/features/{cfg['feature_version']}/risk/{rv}/scores.parquet")
    scored = distressed = None
    if scores_path.is_file():
        sc = pd.read_parquet(scores_path)
        scored = int(sc.loc[sc.split.eq("inference")].ticker.nunique())
        distressed = int(sc.loc[sc.split.eq("distressed")].ticker.nunique())
    red = _read_json(project_path(root, f"evaluation/results/{rv}/pattern_redundancy_summary.json")) or {}
    red = {r["method_id"]: r["median"] for r in red.get("summary", [])}
    sel = selected["method_id"]
    return {"version": rv, "test_windows": int(test["samples"]), "test_firms": int(test["companies"]),
            "test_positives": int(test["positives"]), "base_rate": float(test["positive_rate"]),
            "scored_latest": scored, "distressed_latest": distressed, "selected": sel,
            "selected_pr_auc": float(m.loc[sel, "pr_auc"]), "b1_pr_auc": float(m.loc["B1", "pr_auc"]),
            "p0_pr_auc": float(m.loc["P0", "pr_auc"]), "redundancy_b2": red.get("B2"),
            "redundancy_min": min(red.values()) if red else None}


def _export_risk_versions(root, rv, tabs, summary):
    """Table comparing the earlier protocol (v2) with the served one (v3): coverage, label, redundancy."""
    rows = [r for r in (_risk_version_row(root, "configs/risk.yaml"), _risk_version_row(root, "configs/risk_v3.yaml")) if r]
    if len(rows) < 2:
        return
    v2, v3 = rows
    f = lambda v, d=3: "--" if v is None else f"{v:.{d}f}"
    n = lambda v: "--" if v is None else f"{v:,}"
    lines = [r"\begin{tabular}{lrr}", r"\toprule", r" & v2 & v3 \\", r"\midrule",
             r"Label & net loss \& CFO$<$0 & TTM-loss onset \\",
             r"Missing signals & window dropped & kept (\texttt{x}, indicators) \\",
             r"State / sequence & 3 bits, 4 qtrs & 6 signals, 8 qtrs \\",
             f"Test windows / firms & {n(v2['test_windows'])} / {v2['test_firms']} & {n(v3['test_windows'])} / {v3['test_firms']} \\\\",
             f"Test positives (base rate) & {v2['test_positives']} ({v2['base_rate'] * 100:.1f}\\%) & "
             f"{v3['test_positives']} ({v3['base_rate'] * 100:.1f}\\%) \\\\",
             f"Firms covered at 2026Q1 & {n(v2['scored_latest'])} & {n(v3['scored_latest'])} + {n(v3['distressed_latest'])} distressed \\\\",
             f"Test PR-AUC P0 / B1 & {f(v2['p0_pr_auc'])} / {f(v2['b1_pr_auc'])} & {f(v3['p0_pr_auc'])} / {f(v3['b1_pr_auc'])} \\\\",
             f"Selected method (test PR-AUC) & {v2['selected']} ({f(v2['selected_pr_auc'])}) & {v3['selected']} ({f(v3['selected_pr_auc'])}) \\\\",
             f"Median AUC of H predicting B2 patterns & {f(v2['redundancy_b2'])} & {f(v3['redundancy_b2'])} \\\\",
             r"\bottomrule", r"\end{tabular}"]
    (tabs / "risk_versions.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary.setdefault("risk", {})["versions"] = rows
