"""Error analysis of the AI and keyword classifiers against human labels.

Reads the same inputs as evaluate_classifiers.py (held-out reference labels plus
one predictions JSONL per classifier) and writes, to a NEW output folder:

    error_analysis.json   all findings, machine readable
    error_analysis.md     human-readable report (tables + example skills)
    errors.csv            one row per (skill, classifier) with FP/FN labels

It covers:
  1. false positives / false negatives, overall and per category
  2. skills where the AI beats the keyword baseline
  3. skills where the keyword baseline beats the AI
  4. frequently confused category pairs (missed label -> wrongly predicted label)
  5. ambiguous / multi-purpose skills
  6. error patterns (over/under-prediction, "other" handling, noisy keywords)
     and data-driven suggestions for improvement

Usage (after labeling is finished):
    python src/error_analysis.py --ai ai=results/ai_classification.jsonl \
        --keyword results/keyword_classification.jsonl
    python src/error_analysis.py --demo --out results/error_analysis_demo

Scoring is per skill, using Jaccard similarity between predicted and human label
sets (1.0 = identical, 0.0 = nothing in common); "better" means a higher Jaccard.
Skills a classifier has no successful prediction for are skipped and counted.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

try:  # run as a script (python src/error_analysis.py) or as a package
    from evaluate_classifiers import ROOT, load_categories, load_records, verify_selection
except ImportError:  # pragma: no cover
    from src.evaluate_classifiers import ROOT, load_categories, load_records, verify_selection

AI, KEYWORD = "ai", "keyword"
EXAMPLES_PER_SECTION = 10
MIN_PATTERN_COUNT = 2


def jaccard(truth, predicted):
    truth, predicted = set(truth), set(predicted)
    union = truth | predicted
    return len(truth & predicted) / len(union) if union else 1.0


def usable(prediction):
    return prediction is not None and prediction.get("status", "ok") == "ok" and prediction.get("categories")


def skill_name(skill_id, reference, *prediction_sets):
    for row in (reference.get(skill_id), *(p.get(skill_id) for p in prediction_sets)):
        if row and row.get("name"):
            return row["name"]
    return skill_id[:12]


def classify_errors(reference, predictions):
    """Per-skill FP/FN sets for one classifier. Returns (rows, skipped_ids)."""
    rows, skipped = {}, []
    for skill_id, ref in reference.items():
        pred = predictions.get(skill_id)
        if not usable(pred):
            skipped.append(skill_id)
            continue
        truth, guess = set(ref["categories"]), set(pred["categories"])
        rows[skill_id] = {
            "truth": sorted(truth), "predicted": sorted(guess),
            "false_positives": sorted(guess - truth), "false_negatives": sorted(truth - guess),
            "jaccard": jaccard(truth, guess), "exact": truth == guess,
            "matched_keywords": pred.get("matched_keywords"), "explanation": pred.get("explanation"),
        }
    return rows, sorted(skipped)


def category_error_table(rows, categories):
    """FP/FN counts and the skills behind them, for each category."""
    table = {c: {"false_positives": [], "false_negatives": [], "support": 0} for c in categories}
    for skill_id, row in rows.items():
        for c in row["truth"]:
            table[c]["support"] += 1
        for c in row["false_positives"]:
            table[c]["false_positives"].append(skill_id)
        for c in row["false_negatives"]:
            table[c]["false_negatives"].append(skill_id)
    return table


def confusions(rows):
    """Count (missed human label -> wrongly predicted label) pairs within a skill.

    A skill labelled {testing} but predicted {debugging} gives testing->debugging.
    Only skills with both a miss and a wrong guess contribute, since only then can
    we say one category was mistaken for another rather than simply dropped/added.
    """
    pairs = Counter()
    for row in rows.values():
        for missed in row["false_negatives"]:
            for wrong in row["false_positives"]:
                pairs[(missed, wrong)] += 1
    return pairs


def compare(ai_rows, kw_rows, reference, ai_preds, kw_preds):
    """Skills both classifiers scored, split by who was closer to the human labels."""
    ai_better, kw_better, tied_wrong, tied_right = [], [], [], []
    for skill_id in sorted(set(ai_rows) & set(kw_rows)):
        a, k = ai_rows[skill_id], kw_rows[skill_id]
        entry = {
            "content_hash": skill_id, "name": skill_name(skill_id, reference, ai_preds, kw_preds),
            "truth": a["truth"], "ai": a["predicted"], "keyword": k["predicted"],
            "ai_jaccard": a["jaccard"], "keyword_jaccard": k["jaccard"],
            "delta": a["jaccard"] - k["jaccard"],
            "ai_explanation": a["explanation"], "matched_keywords": k["matched_keywords"],
        }
        if entry["delta"] > 0:
            ai_better.append(entry)
        elif entry["delta"] < 0:
            kw_better.append(entry)
        elif a["exact"]:
            tied_right.append(entry)
        else:
            tied_wrong.append(entry)
    ai_better.sort(key=lambda e: -e["delta"])
    kw_better.sort(key=lambda e: e["delta"])
    return {"ai_better": ai_better, "keyword_better": kw_better,
            "both_wrong_same_score": tied_wrong, "both_exact": tied_right}


def find_ambiguous(reference, ai_rows, kw_rows, reference_preds):
    """Skills that look multi-purpose or genuinely hard.

    Flags (a skill can have several):
      multi_label        humans assigned 2+ categories
      classifiers_disagree  AI and keyword predictions differ
      both_wrong         neither classifier matched the human labels exactly
      keyword_broad      keyword baseline fired 3+ categories (no clear primary purpose)
      ai_other_vs_human  one side says "other" and the other does not
    """
    out = []
    for skill_id, ref in reference.items():
        a, k = ai_rows.get(skill_id), kw_rows.get(skill_id)
        flags = []
        if len(ref["categories"]) >= 2:
            flags.append("multi_label")
        if a and k and a["predicted"] != k["predicted"]:
            flags.append("classifiers_disagree")
        if a and k and not a["exact"] and not k["exact"]:
            flags.append("both_wrong")
        if k and len(k["predicted"]) >= 3:
            flags.append("keyword_broad")
        for row in (a, k):
            if row and ("other" in row["predicted"]) != ("other" in row["truth"]):
                flags.append("ai_other_vs_human" if row is a else "keyword_other_vs_human")
        if flags:
            out.append({
                "content_hash": skill_id, "name": skill_name(skill_id, reference, reference_preds),
                "truth": ref["categories"], "ai": a["predicted"] if a else None,
                "keyword": k["predicted"] if k else None, "flags": sorted(set(flags)),
                "notes": ref.get("notes"),
            })
    # More flags first: these are the most ambiguous.
    out.sort(key=lambda e: (-len(e["flags"]), e["name"]))
    return out


def error_patterns(name, rows, categories):
    """Aggregate behavioural patterns for one classifier."""
    n = len(rows)
    if not n:
        return {}
    over = sum(len(r["predicted"]) > len(r["truth"]) for r in rows.values())
    under = sum(len(r["predicted"]) < len(r["truth"]) for r in rows.values())
    pred_total = sum(len(r["predicted"]) for r in rows.values())
    truth_total = sum(len(r["truth"]) for r in rows.values())
    pattern = {
        "skills_scored": n,
        "exact_match_rate": sum(r["exact"] for r in rows.values()) / n,
        "mean_jaccard": sum(r["jaccard"] for r in rows.values()) / n,
        "over_predicts_count": over, "under_predicts_count": under,
        "mean_labels_predicted": pred_total / n, "mean_labels_human": truth_total / n,
        "predicted_other_but_human_not": sum("other" in r["predicted"] and "other" not in r["truth"] for r in rows.values()),
        "human_other_but_predicted_not": sum("other" in r["truth"] and "other" not in r["predicted"] for r in rows.values()),
        "partially_correct": sum(0 < r["jaccard"] < 1 for r in rows.values()),
        "completely_wrong": sum(r["jaccard"] == 0 for r in rows.values()),
    }
    if name == KEYWORD:
        # Which keywords were behind the false positives, and how often were they right?
        wrong, right = Counter(), Counter()
        for r in rows.values():
            for cat, kws in (r["matched_keywords"] or {}).items():
                bucket = wrong if cat in r["false_positives"] else right
                for kw in kws:
                    bucket[(cat, kw)] += 1
        noisy = [{"category": c, "keyword": kw, "false_positive_hits": w, "correct_hits": right[(c, kw)]}
                 for (c, kw), w in wrong.most_common() if w >= MIN_PATTERN_COUNT and w > right[(c, kw)]]
        pattern["noisy_keywords"] = noisy[:20]
        seen_by_cat = Counter(c for r in rows.values() for c in r["false_negatives"])
        pattern["categories_with_no_keyword_hit"] = [{"category": c, "missed": m} for c, m in seen_by_cat.most_common()]
    return pattern


def suggestions(report):
    """Turn the numbers into concrete, checkable improvement ideas."""
    out = []
    for name, per_cat in report["per_category"].items():
        for cat, info in per_cat.items():
            fp, fn, sup = len(info["false_positives"]), len(info["false_negatives"]), info["support"]
            if sup and fn / sup >= 0.5 and fn >= MIN_PATTERN_COUNT:
                out.append(f"{name}: misses {fn}/{sup} human '{cat}' skills (low recall); review its definition"
                           + (" and add keywords." if name == KEYWORD else " and prompt examples."))
            if fp >= MIN_PATTERN_COUNT and fp > sup:
                out.append(f"{name}: over-predicts '{cat}' ({fp} false positives vs {sup} true skills); "
                           "tighten its criteria" + (" or raise the match threshold." if name == KEYWORD else " in the prompt."))
    for name, pat in report["patterns"].items():
        if pat and pat["mean_labels_predicted"] > pat["mean_labels_human"] * 1.25:
            out.append(f"{name}: predicts {pat['mean_labels_predicted']:.2f} labels/skill vs {pat['mean_labels_human']:.2f} "
                       "from humans; it is over-labelling multi-purpose skills.")
        if pat and pat["mean_labels_predicted"] < pat["mean_labels_human"] * 0.75:
            out.append(f"{name}: predicts {pat['mean_labels_predicted']:.2f} labels/skill vs {pat['mean_labels_human']:.2f} "
                       "from humans; it is under-labelling multi-purpose skills.")
        for item in (pat or {}).get("noisy_keywords", [])[:5]:
            out.append(f"keyword: '{item['keyword']}' ({item['category']}) caused {item['false_positive_hits']} false positives "
                       f"vs {item['correct_hits']} correct hits; remove it or require a second match.")
    for name, pairs in report["confusions"].items():
        for item in pairs[:3]:
            if item["count"] >= MIN_PATTERN_COUNT:
                out.append(f"{name}: '{item['missed']}' is often mistaken for '{item['predicted']}' ({item['count']}x); "
                           "clarify the boundary between them in the guidelines/prompt.")
    if not out:
        out.append("No recurring pattern reached the minimum count; inspect the example lists manually.")
    return out


def analyse(reference, ai_preds, kw_preds, categories):
    ai_rows, ai_skipped = classify_errors(reference, ai_preds)
    kw_rows, kw_skipped = classify_errors(reference, kw_preds)
    rows = {AI: ai_rows, KEYWORD: kw_rows}
    report = {
        "categories": categories, "reference_count": len(reference),
        "skipped": {AI: ai_skipped, KEYWORD: kw_skipped},
        "totals": {n: {"false_positives": sum(len(r["false_positives"]) for r in rs.values()),
                       "false_negatives": sum(len(r["false_negatives"]) for r in rs.values())}
                   for n, rs in rows.items()},
        "per_category": {n: category_error_table(rs, categories) for n, rs in rows.items()},
        "confusions": {n: [{"missed": m, "predicted": p, "count": c} for (m, p), c in confusions(rs).most_common()]
                       for n, rs in rows.items()},
        "comparison": compare(ai_rows, kw_rows, reference, ai_preds, kw_preds),
        "ambiguous": find_ambiguous(reference, ai_rows, kw_rows, ai_preds),
        "patterns": {n: error_patterns(n, rs, categories) for n, rs in rows.items()},
        "co_occurring_human_labels": [
            {"categories": list(pair), "count": c} for pair, c in Counter(
                pair for ref in reference.values() for pair in combinations(sorted(ref["categories"]), 2)
            ).most_common()
        ],
    }
    report["suggestions"] = suggestions(report)
    report["_rows"] = rows  # for CSV export; stripped before JSON
    return report


def write_csv(report, reference, path):
    fields = ["classifier", "content_hash", "truth", "predicted", "false_positives", "false_negatives", "jaccard", "exact"]
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for name, rows in report["_rows"].items():
            for skill_id, r in sorted(rows.items()):
                writer.writerow({"classifier": name, "content_hash": skill_id, "exact": r["exact"],
                                 "jaccard": round(r["jaccard"], 4),
                                 **{k: ";".join(r[k]) for k in ("truth", "predicted", "false_positives", "false_negatives")}})


def _example_table(entries, limit=EXAMPLES_PER_SECTION):
    if not entries:
        return ["_None._", ""]
    lines = ["| Skill | Human | AI | Keyword |", "|---|---|---|---|"]
    for e in entries[:limit]:
        lines.append(f"| {e['name']} | {', '.join(e['truth'])} | {', '.join(e['ai'])} | {', '.join(e['keyword'])} |")
    if len(entries) > limit:
        lines.append(f"\n_{len(entries) - limit} more in error_analysis.json._")
    return lines + [""]


def render_markdown(report, reference, demo):
    L = ["# Classifier error analysis", ""]
    if demo:
        L += ["> **SYNTHETIC DEMO** - invented data, not project results.", ""]
    L += [f"Reference skills: {report['reference_count']}. Skipped (no usable prediction): "
          f"AI {len(report['skipped'][AI])}, keyword {len(report['skipped'][KEYWORD])}.", ""]

    L += ["## 1. False positives and false negatives", "",
          "| Classifier | False positives | False negatives | Exact match | Mean Jaccard |", "|---|---|---|---|---|"]
    for n in (AI, KEYWORD):
        t, p = report["totals"][n], report["patterns"][n]
        if p:
            L.append(f"| {n} | {t['false_positives']} | {t['false_negatives']} | {p['exact_match_rate']:.1%} | {p['mean_jaccard']:.3f} |")
    for n in (AI, KEYWORD):
        L += ["", f"### {n}: per category", "", "| Category | Human support | FP | FN |", "|---|---|---|---|"]
        for cat, info in report["per_category"][n].items():
            L.append(f"| {cat} | {info['support']} | {len(info['false_positives'])} | {len(info['false_negatives'])} |")
    L.append("")

    cmp = report["comparison"]
    L += [f"## 2. AI better than keyword ({len(cmp['ai_better'])} skills)", ""] + _example_table(cmp["ai_better"])
    L += [f"## 3. Keyword better than AI ({len(cmp['keyword_better'])} skills)", ""] + _example_table(cmp["keyword_better"])
    L += [f"Tied: {len(cmp['both_exact'])} both exactly right, {len(cmp['both_wrong_same_score'])} both equally wrong.", ""]

    L += ["## 4. Frequently confused categories", "", "Human label missed -> category predicted instead.", ""]
    for n in (AI, KEYWORD):
        L += [f"### {n}", ""]
        pairs = report["confusions"][n][:10]
        if pairs:
            L += ["| Human label | Predicted instead | Count |", "|---|---|---|"]
            L += [f"| {p['missed']} | {p['predicted']} | {p['count']} |" for p in pairs]
        else:
            L.append("_None._")
        L.append("")
    if report["co_occurring_human_labels"]:
        L += ["Categories humans often assign together (natural overlap):", ""]
        L += [f"- {' + '.join(c['categories'])}: {c['count']}" for c in report["co_occurring_human_labels"][:8]] + [""]

    amb = report["ambiguous"]
    L += [f"## 5. Ambiguous / multi-purpose skills ({len(amb)} flagged)", "",
          "| Skill | Human | AI | Keyword | Flags |", "|---|---|---|---|---|"]
    for e in amb[:EXAMPLES_PER_SECTION * 2]:
        L.append(f"| {e['name']} | {', '.join(e['truth'])} | {', '.join(e['ai'] or [])} | "
                 f"{', '.join(e['keyword'] or [])} | {', '.join(e['flags'])} |")
    L.append("")

    L += ["## 6. Error patterns and suggested improvements", ""]
    for n in (AI, KEYWORD):
        p = report["patterns"][n]
        if p:
            L.append(f"- **{n}**: predicts {p['mean_labels_predicted']:.2f} labels/skill (humans {p['mean_labels_human']:.2f}); "
                     f"over-predicts on {p['over_predicts_count']} skills, under-predicts on {p['under_predicts_count']}; "
                     f"{p['partially_correct']} partially correct, {p['completely_wrong']} completely wrong; "
                     f"said 'other' wrongly {p['predicted_other_but_human_not']}x, missed 'other' {p['human_other_but_predicted_not']}x.")
    L += [""] + [f"- {s}" for s in report["suggestions"]] + [""]
    return "\n".join(L)


def demo_data():
    categories = ["testing", "debugging", "documentation", "other"]
    truth = [["testing"], ["debugging"], ["testing", "documentation"], ["other"], ["debugging"], ["documentation"]]
    ai = [["testing"], ["debugging"], ["testing"], ["other"], ["testing"], ["documentation"]]
    kw = [["testing", "debugging"], ["testing"], ["testing", "documentation"], ["documentation"], ["testing"], ["other"]]
    ids = [f"{i:064x}" for i in range(1, len(truth) + 1)]
    reference = {i: {"name": f"skill-{n}", "categories": t, "split": "evaluation"} for n, (i, t) in enumerate(zip(ids, truth), 1)}
    ai_preds = {i: {"name": f"skill-{n}", "categories": c, "status": "ok", "explanation": "demo"} for n, (i, c) in enumerate(zip(ids, ai), 1)}
    kw_preds = {i: {"name": f"skill-{n}", "categories": c, "matched_keywords": {x: ["demo"] for x in c}} for n, (i, c) in enumerate(zip(ids, kw), 1)}
    return categories, reference, ai_preds, kw_preds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=ROOT / "data/labels/team/evaluation_labels.jsonl")
    parser.add_argument("--selection", type=Path, default=ROOT / "data/labels/team/selection.json")
    parser.add_argument("--categories", type=Path, default=ROOT / "config/categories.yaml")
    parser.add_argument("--ai", type=Path, default=ROOT / "results/ai_classification.jsonl", help="AI predictions JSONL")
    parser.add_argument("--keyword", type=Path, default=ROOT / "results/keyword_classification.jsonl", help="Keyword predictions JSONL")
    parser.add_argument("--out", type=Path, default=ROOT / "results/error_analysis")
    parser.add_argument("--demo", action="store_true", help="Run on four invented examples; no project data")
    args = parser.parse_args(argv)
    try:
        if args.demo:
            categories, reference, ai_preds, kw_preds = demo_data()
        else:
            categories = load_categories(args.categories)
            reference = load_records(args.labels, categories, reference=True)
            verify_selection(reference, args.selection)
            ai_preds = load_records(args.ai, categories)
            kw_preds = load_records(args.keyword, categories)
        report = analyse(reference, ai_preds, kw_preds, categories)
        args.out.mkdir(parents=True, exist_ok=False)
        write_csv(report, reference, args.out / "errors.csv")
        markdown = render_markdown(report, reference, args.demo)
        report.pop("_rows")
        report = {"created_at": datetime.now(timezone.utc).isoformat(), "synthetic_demo": args.demo, **report}
        (args.out / "error_analysis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (args.out / "error_analysis.md").write_text(markdown, encoding="utf-8")
        print("SYNTHETIC DEMO: not project results." if args.demo else "Error analysis complete.")
        print(f"Saved error_analysis.md, error_analysis.json, errors.csv to {args.out}")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Error analysis failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
