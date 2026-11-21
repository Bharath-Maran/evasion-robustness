"""Summarize the Project Update 2 runs (results/u2__*.json, plus Update 1 runs for comparison) into
results/summary_u2.md and LaTeX tables. Usage: python src/aggregate_u2.py [tex_dir]"""

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

import pipeline as P
from aggregate import LABELS, tex_table
from update2 import paired_ci

STRATEGIES = ("leet_light", "leet_heavy", "homoglyph", "spacing", "repeat", "algospeak", "mix")
SPELLING = ("spell_char_del_h", "spell_char_swap_h", "spell_leet_h", "spell_space_add_h", "spell_space_del_h")


def signed(x):
    """Signed number with a typeset minus, for LaTeX tables."""
    return f"{x:+.2f}".replace("-", "$-$")


def load(pattern):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(P.RESULTS, pattern)))]


def mean(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else float("nan")


def fmt(vals, digits=2, sd=True):
    """Mean, with the standard deviation across seeds when there is more than one."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return "--"
    out = f"{np.mean(vals):.{digits}f}"
    return out + (f" ({np.std(vals):.{digits}f})" if sd and len(vals) > 1 else "")


def fpr_from(metrics, n_hate, n_benign):
    """False-positive rate on benign texts from the hateful-class precision and recall (Update 1 runs)."""
    tp = metrics["recall"] * n_hate
    return (tp / metrics["precision"] - tp) / n_benign if metrics["precision"] else 0.0


def hatecheck_groups(hc):
    """Accuracy on non-spelling hateful cases, spelling-variation cases (with/without M1), and non-hateful cases."""
    def avg(keys, field):
        n = sum(hc[k]["n"] for k in keys)
        return sum(hc[k][field] * hc[k]["n"] for k in keys) / n
    hateful = [k for k in hc if k.endswith("_h") and k not in SPELLING]
    benign = [k for k in hc if k.endswith("_nh")]
    return {"hateful": avg(hateful, "acc"), "spelling": avg(SPELLING, "acc"), "spelling_m1": avg(SPELLING, "acc_m1"),
            "benign": avg(benign, "acc"), "benign_m1": avg(benign, "acc_m1")}


def main(tex_dir):
    std = defaultdict(list)
    for r in load("u2__roberta-base__*.json"):
        std[r["task"], r["aug2"]].append(r)
    llm = {r["task"]: r for r in load("u2__llm__*.json")}
    u1 = defaultdict(list)
    for r in load("*__s*.json"):
        if "model" in r and "augment" in r:  # Update 1 classifier runs only (not benign checks, Update 2 or LLM runs)
            u1[r["model"], r["task"], r["augment"]].append(r)
    lines, clean, sym, rq1, hc_rows, strat = ["# Update 2 summary", ""], [], [], [], [], []

    for task in P.TASKS:
        rob, m2b = std.get((task, False), []), std.get((task, True), [])
        if not rob:
            continue
        lab = LABELS[task]
        n_hate, n_benign = rob[0]["attack"]["n_hateful"], None
        # ---- clean, eval-set metrics for every model
        for name, rows in (("TF-IDF+LR", u1.get(("tfidf_lr", task, False), [])),
                           ("BERT", u1.get(("bert-base-uncased", task, False), []))):
            if rows:
                nb = rows[0]["n_eval"] - rows[0]["n_hateful"]
                clean.append([lab, name, str(len(rows)), fmt([r["clean"]["f1"] for r in rows]),
                              fmt([r["clean"]["recall"] for r in rows]),
                              fmt([fpr_from(r["clean"], r["n_hateful"], nb) for r in rows])])
        for name, rows in (("RoBERTa", rob), ("RoBERTa + M2b", m2b)):
            if rows:
                clean.append([lab, name, str(len(rows)), fmt([r["clean"]["f1"] for r in rows]),
                              fmt([r["clean"]["recall"] for r in rows]), fmt([r["fpr_clean"] for r in rows])])
        if task in llm:
            L = llm[task]
            clean.append([lab, "Qwen2.5-1.5B (0-shot)", "1", f"{L['clean']['f1']:.2f}", f"{L['clean']['recall']:.2f}",
                          f"{L['fpr_clean']:.2f}"])

        # ---- symmetric evaluation: recall with hateful text disguised, FPR with benign text disguised
        mix = "mix@0.2/ranked"
        sym.append([lab, "RoBERTa", fmt([r["clean"]["recall"] for r in rob], sd=False), fmt([r["fpr_clean"] for r in rob], sd=False),
                    fmt([r["symmetric"][mix]["recall"] for r in rob]), fmt([r["symmetric"][mix]["fpr"] for r in rob]),
                    fmt([r["symmetric"][mix]["recall_m1"] for r in rob], sd=False), fmt([r["symmetric"][mix]["fpr_m1"] for r in rob], sd=False)])
        aug1 = u1.get(("roberta-base", task, True), [])
        bc = os.path.join(P.RESULTS, f"benign_check__{task}__s0__aug.json")
        if aug1 and os.path.exists(bc):
            a, c = aug1[0], json.load(open(bc))
            sym.append([lab, "+ M2 (Update 1)", f"{a['clean']['recall']:.2f}", f"{c['fpr_clean']:.2f}",
                        f"{a['organic']['mix@0.2']['recall']:.2f}", f"{c['strategies']['mix']['fpr']:.2f}",
                        f"{a['organic']['mix@0.2']['normalized']['recall']:.2f}", f"{c['strategies']['mix']['fpr_normalized']:.2f}"])
        if m2b:
            sym.append([lab, "+ M2b (both classes)", fmt([r["clean"]["recall"] for r in m2b]), fmt([r["fpr_clean"] for r in m2b]),
                        fmt([r["symmetric"][mix]["recall"] for r in m2b]), fmt([r["symmetric"][mix]["fpr"] for r in m2b]),
                        fmt([r["symmetric"][mix]["recall_m1"] for r in m2b]), fmt([r["symmetric"][mix]["fpr_m1"] for r in m2b])])
        if task in llm:
            s = llm[task]["symmetric"]["mix@0.2"]
            sym.append([lab, "Qwen2.5-1.5B (0-shot)", f"{llm[task]['clean']['recall']:.2f}", f"{llm[task]['fpr_clean']:.2f}",
                        f"{s['recall']:.2f}", f"{s['fpr']:.2f}", f"{s['recall_m1']:.2f}", f"{s['fpr_m1']:.2f}"])

        # ---- RQ1: organic (ranked and random target words) vs. ML attack, paired over items pooled across seeds
        org = sum((r["symmetric"][mix]["detected"] for r in rob), [])
        ml = sum((r["attack"]["0.2"]["survive"] for r in rob), [])
        ci = paired_ci(org, ml, 0)
        rq1.append([lab, fmt([r["symmetric"][mix]["recall"] for r in rob]), fmt([r["symmetric"]["mix@0.2/random"]["recall"] for r in rob]),
                    fmt([r["attack"]["0.2"]["recall"] for r in rob]), f"{signed(np.mean(org) - np.mean(ml))} [{signed(ci[0])}, {signed(ci[1])}]",
                    fmt([r["attack"]["0.3"]["attack_success"] for r in rob], sd=False),
                    fmt([r["attack"]["m1_restores"] for r in rob], sd=False)])
        if m2b:
            org2, ml2 = m2b[0]["symmetric"][mix]["detected"], m2b[0]["attack"]["0.2"]["survive"]
            ci2 = paired_ci(org2, ml2, 0)
            rq1.append([lab + " (M2b)", f"{np.mean(org2):.2f}", f"{m2b[0]['symmetric']['mix@0.2/random']['recall']:.2f}",
                        f"{np.mean(ml2):.2f}", f"{signed(np.mean(org2) - np.mean(ml2))} [{signed(ci2[0])}, {signed(ci2[1])}]",
                        f"{m2b[0]['attack']['0.3']['attack_success']:.2f}", f"{m2b[0]['attack']['m1_restores'] or 0:.2f}"])

        # ---- HateCheck out of distribution
        for name, rows in (("RoBERTa", rob), ("RoBERTa + M2b", m2b)):
            if rows:
                g = [hatecheck_groups(r["hatecheck"]) for r in rows]
                hc_rows.append([lab, name, fmt([x["hateful"] for x in g], sd=False), fmt([x["spelling"] for x in g], sd=False),
                                fmt([x["spelling_m1"] for x in g], sd=False), fmt([x["benign"] for x in g], sd=False)])

        # ---- per-strategy recall / FPR, RoBERTa vs. LLM
        for name, get in (("RoBERTa", lambda s: [(r["symmetric"][f"{s}@0.2/ranked"]["recall"], r["symmetric"][f"{s}@0.2/ranked"]["fpr"]) for r in rob]),
                          ("Qwen", lambda s: [(llm[task]["symmetric"][f"{s}@0.2"]["recall"], llm[task]["symmetric"][f"{s}@0.2"]["fpr"])] if task in llm else [])):
            if name == "Qwen" and task not in llm:
                continue
            cells = []
            for s in STRATEGIES:
                v = get(s)
                cells.append(f"{mean([x[0] for x in v]):.2f}/{mean([x[1] for x in v]):.2f}" if v else "--")
            strat.append([lab, name] + cells)

        # ---- free-text facts for the write-up
        u1_rob = u1.get(("roberta-base", task, False), [])
        lines += [f"## {lab}",
                  f"RoBERTa seeds {len(rob)} clean full-test F1 {fmt([r['clean_full_test']['f1'] for r in rob], 3)}; "
                  f"Update 1 RoBERTa {fmt([r['clean_full_test']['f1'] for r in u1_rob], 3)}",
                  f"val F1 {fmt([r['val_f1'] for r in rob], 3)}; train minutes {fmt([r['train_seconds'] / 60 for r in rob], 0)}",
                  f"attack detected/hateful {[r['attack']['detected'] for r in rob]} / {n_hate}; queries {fmt([r['attack']['avg_queries'] for r in rob], 0)}; "
                  f"subs {fmt([r['attack']['avg_substitutions'] for r in rob])}",
                  f"ML recall by budget: " + ", ".join(f"{b}: {fmt([r['attack'][str(b)]['recall'] for r in rob])}" for b in P.BUDGETS),
                  f"mix random FPR {fmt([r['symmetric']['mix@0.2/random']['fpr'] for r in rob])} vs ranked FPR {fmt([r['symmetric'][mix]['fpr'] for r in rob])}",
                  f"both-classes-disguised F1 (mix) {fmt([r['symmetric'][mix]['both_classes']['f1'] for r in rob])} vs clean eval F1 {fmt([r['clean']['f1'] for r in rob])}"]
        if m2b:
            lines.append(f"M2b clean full-test F1 {fmt([r['clean_full_test']['f1'] for r in m2b], 3)}; algospeak (held out) recall "
                         f"{fmt([r['symmetric']['algospeak@0.2/ranked']['recall'] for r in m2b])} fpr {fmt([r['symmetric']['algospeak@0.2/ranked']['fpr'] for r in m2b])}; "
                         f"train minutes {fmt([r['train_seconds'] / 60 for r in m2b], 0)}")
        if task in llm:
            L = llm[task]
            lines.append(f"LLM clean {json.dumps({k: round(v, 3) for k, v in L['clean'].items()})} fpr {L['fpr_clean']:.3f}; "
                         f"transfer {L.get('transfer')}; seconds {L['seconds']:.0f}")
        lines.append("")

    os.makedirs(tex_dir, exist_ok=True)
    tex_table(f"{tex_dir}/u2_clean.tex", ["Task", "Model", "$n$", "$F_1$", "Recall", "FPR"], clean, "llrrrr")
    tex_table(f"{tex_dir}/u2_symmetric.tex", ["Task", "Model", "R", "FPR", "R", "FPR", "R", "FPR"], sym, "ll" + "r" * 6)
    # Group header over the symmetric table's three (recall, FPR) column pairs.
    group = (r" & & \multicolumn{2}{c}{Clean} & \multicolumn{2}{c}{Mix} & \multicolumn{2}{c}{Mix + M1} \\" "\n"
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}" "\n")
    path = f"{tex_dir}/u2_symmetric.tex"
    table = open(path).read()
    open(path, "w").write(table.replace("\\toprule\n", "\\toprule\n" + group, 1))
    tex_table(f"{tex_dir}/u2_rq1.tex", ["Task", "Org.", "Org.\\ rand.", "ML", "Org.\\ $-$ ML [95\\% CI]", "ASR", "M1"], rq1, "lrrrrrr")
    tex_table(f"{tex_dir}/u2_hatecheck.tex", ["Trained on", "Model", "Hateful", "Spelling", "+ M1", "Non-hateful"], hc_rows, "llrrrr")
    tex_table(f"{tex_dir}/u2_strategy.tex", ["Task", "Model", "Leet-L", "Leet-H", "Homog.", "Space", "Repeat", "Algo", "Mix"], strat, "ll" + "r" * 7)
    body = lines
    for title, table in (("Clean (eval set)", clean), ("Symmetric (mix@0.2): clean R/FPR, mix R/FPR, mix+M1 R/FPR", sym),
                         ("RQ1", rq1), ("HateCheck", hc_rows), ("Per strategy recall/FPR", strat)):
        body += [f"## {title}", ""] + [" | ".join(r) for r in table] + [""]
    open(os.path.join(P.RESULTS, "summary_u2.md"), "w").write("\n".join(body))
    print("\n".join(body))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(P.ROOT, "results", "tables"))
