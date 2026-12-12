"""Tables for the final paper, built from the same per-run JSON files as aggregate_u2.py.

Usage: python src/aggregate_final.py <tex_dir>

Differences from the Update 2 tables: within each task block, the value that is best for the detector is bolded, every
row of the symmetric table also gets the both-classes-disguised F1 (the one number that flagging all disguised
text cannot improve), ASR is reported at the main budget (0.2), and RoBERTa cells show the mean over seeds with
the standard deviation as a subscript once more than one seed has finished.
"""

import json
import os
import sys
from collections import defaultdict

import numpy as np

import pipeline as P
from aggregate import LABELS
from aggregate_u2 import STRATEGIES, fpr_from, hatecheck_groups, load
from update2 import paired_ci

MIX = "mix@0.2/ranked"
SHORT = {"leet_light": "Leet-L", "leet_heavy": "Leet-H", "homoglyph": "Homoglyph", "spacing": "Separator",
         "repeat": "Repeat", "algospeak": "Algospeak$^\\dagger$", "mix": "Mix"}


def f1_from(recall, fpr, n_hate, n_benign):
    """Hateful-class F1 with both classes disguised, from recall and FPR at the 0.5 threshold."""
    tp, fp, fn = recall * n_hate, fpr * n_benign, (1 - recall) * n_hate
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


class Cell:
    """A number (mean over seeds) with an optional seed std; renders itself, bold if marked best."""

    def __init__(self, vals, sd=True):
        vals = [v for v in (vals if isinstance(vals, list) else [vals]) if v is not None]
        self.v = float(np.mean(vals)) if vals else None
        self.sd = float(np.std(vals)) if sd and len(vals) > 1 else None
        self.bold = False

    def tex(self, pad=False):
        """`pad` adds an invisible \\sd so a single-seed value lines up with the seed-averaged ones in its column."""
        if self.v is None:
            return "--"
        s = f"{self.v:.2f}"
        s = f"\\textbf{{{s}}}" if self.bold else s
        if self.sd is not None:
            return s + f"\\sd{{{self.sd:.2f}}}"
        return s + (r"\nosd" if pad else "")


def mark_best(rows, col, higher=True):
    """Bold the best value in column `col` over the given rows (ties all bolded)."""
    vals = [r[col].v for r in rows if isinstance(r[col], Cell) and r[col].v is not None]
    if not vals:
        return
    best = max(vals) if higher else min(vals)
    for r in rows:
        if isinstance(r[col], Cell) and r[col].v is not None and round(r[col].v, 2) == round(best, 2):
            r[col].bold = True


def render(path, spec, header_lines, blocks):
    """Write a booktabs tabular; `blocks` are lists of rows separated by \\midrule."""
    out = [r"\begin{tabular}{@{}" + spec + r"@{}}", r"\toprule"] + header_lines + [r"\midrule"]
    rows = [r for block in blocks for r in block]
    has_sd = {j for r in rows for j, c in enumerate(r) if isinstance(c, Cell) and c.sd is not None}
    for i, block in enumerate(blocks):
        if i:
            out.append(r"\midrule")
        out += [" & ".join(c.tex(j in has_sd) if isinstance(c, Cell) else c for j, c in enumerate(r)) + r" \\"
                for r in block]
    out += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(out) + "\n")


def main(tex_dir):
    std = defaultdict(list)
    for r in load("u2__roberta-base__*.json"):
        std[r["task"], r["aug2"]].append(r)
    llm = {r["task"]: r for r in load("u2__llm__*.json")}
    u1 = defaultdict(list)
    for r in load("*__s*.json"):
        if "model" in r and "augment" in r:
            u1[r["model"], r["task"], r["augment"]].append(r)

    clean_b, sym_b, rq1_b, strat_b, hc_b, budget_b = [], [], [], [], [], []
    facts = {}
    for task in P.TASKS:
        rob, m2b = std.get((task, False), []), std.get((task, True), [])
        if not rob:
            continue
        lab = LABELS[task]
        nh = rob[0]["attack"]["n_hateful"]
        nb = json.load(open(os.path.join(P.RESULTS, f"benign_check__{task}__s0.json")))["n_benign"]

        # ---- clean
        block = []
        for name, key in (("TF-IDF+LR", "tfidf_lr"), ("BERT", "bert-base-uncased")):
            rows = u1.get((key, task, False), [])
            if rows:
                n_b = rows[0]["n_eval"] - rows[0]["n_hateful"]
                block.append([lab, name, Cell([r["clean"]["f1"] for r in rows]), Cell([r["clean"]["recall"] for r in rows]),
                              Cell([fpr_from(r["clean"], r["n_hateful"], n_b) for r in rows])])
        for name, rows in (("RoBERTa", rob), ("+M2b", m2b)):
            if rows:
                block.append([lab, name, Cell([r["clean"]["f1"] for r in rows]), Cell([r["clean"]["recall"] for r in rows]),
                              Cell([r["fpr_clean"] for r in rows])])
        if task in llm:
            L = llm[task]
            block.append([lab, "Qwen2.5-1.5B", Cell(L["clean"]["f1"]), Cell(L["clean"]["recall"]), Cell(L["fpr_clean"])])
        mark_best(block, 2)  # F1 only: the best recall or FPR alone often belongs to a degenerate classifier
        clean_b.append(block)

        # ---- symmetric: clean R/FPR, mix R/FPR/F1, mix+M1 R/FPR/F1
        block = []

        def sym_row(name, cr, cf, mr, mf, nr, nf, f1m=None, f1n=None):
            f1m = f1m if f1m is not None else [f1_from(a, b, nh, nb) for a, b in zip(mr, mf)]
            f1n = f1n if f1n is not None else [f1_from(a, b, nh, nb) for a, b in zip(nr, nf)]
            return [lab, name, Cell(cr), Cell(cf), Cell(mr), Cell(mf), Cell(f1m), Cell(nr), Cell(nf), Cell(f1n)]

        g = lambda rows, k: [r["symmetric"][MIX][k] for r in rows]
        block.append(sym_row("RoBERTa", [r["clean"]["recall"] for r in rob], [r["fpr_clean"] for r in rob],
                             g(rob, "recall"), g(rob, "fpr"), g(rob, "recall_m1"), g(rob, "fpr_m1"),
                             f1m=[r["symmetric"][MIX]["both_classes"]["f1"] for r in rob]))
        aug1 = u1.get(("roberta-base", task, True), [])
        bc = os.path.join(P.RESULTS, f"benign_check__{task}__s0__aug.json")
        if aug1 and os.path.exists(bc):
            a, c = aug1[0], json.load(open(bc))
            block.append(sym_row("+M2", [a["clean"]["recall"]], [c["fpr_clean"]],
                                 [a["organic"]["mix@0.2"]["recall"]], [c["strategies"]["mix"]["fpr"]],
                                 [a["organic"]["mix@0.2"]["normalized"]["recall"]], [c["strategies"]["mix"]["fpr_normalized"]]))
        if m2b:
            block.append(sym_row("+M2b", [r["clean"]["recall"] for r in m2b], [r["fpr_clean"] for r in m2b],
                                 g(m2b, "recall"), g(m2b, "fpr"), g(m2b, "recall_m1"), g(m2b, "fpr_m1"),
                                 f1m=[r["symmetric"][MIX]["both_classes"]["f1"] for r in m2b]))
        if task in llm:
            s = llm[task]["symmetric"]["mix@0.2"]
            block.append(sym_row("Qwen2.5-1.5B", [llm[task]["clean"]["recall"]], [llm[task]["fpr_clean"]],
                                 [s["recall"]], [s["fpr"]], [s["recall_m1"]], [s["fpr_m1"]]))
        for col in (6, 9):
            mark_best(block, col)  # F1± is the only column that flagging all disguised text cannot improve
        sym_b.append(block)

        # ---- RQ1
        block = []
        for name, rows in (("RoBERTa", rob), ("+M2b", m2b)):
            if not rows:
                continue
            org = sum((r["symmetric"][MIX]["detected"] for r in rows), [])
            ml = sum((r["attack"]["0.2"]["survive"] for r in rows), [])
            ci = paired_ci(org, ml, 0)
            d = np.mean(org) - np.mean(ml)
            sig = lambda x: f"{x:+.2f}".replace("-", "$-$")
            o, m = Cell([r["symmetric"][MIX]["recall"] for r in rows]), Cell([r["attack"]["0.2"]["recall"] for r in rows])
            block.append([lab, name, o, Cell([r["symmetric"]["mix@0.2/random"]["recall"] for r in rows]), m,
                          f"{sig(d)} [{sig(ci[0])}, {sig(ci[1])}]",
                          Cell([r["attack"]["0.2"]["attack_success"] for r in rows]),
                          f"{np.mean([r['attack']['avg_queries'] for r in rows]):.0f}",
                          Cell([r["attack"]["m1_restores"] or 0.0 for r in rows], sd=False)])
            facts[f"{task}/{name}/subs"] = float(np.mean([r["attack"]["avg_substitutions"] for r in rows]))
            facts[f"{task}/{name}/detected"] = [r["attack"]["detected"] for r in rows]
            facts[f"{task}/{name}/ml_by_budget"] = {b: float(np.mean([r["attack"][str(b)]["recall"] for r in rows])) for b in P.BUDGETS}
            facts[f"{task}/{name}/ml_by_budget_clean"] = float(np.mean([r["clean"]["recall"] for r in rows]))
            facts[f"{task}/{name}/asr_by_budget"] = {b: float(np.mean([r["attack"][str(b)]["attack_success"] for r in rows])) for b in P.BUDGETS}
            facts[f"{task}/{name}/clean_full_test_f1"] = [r["clean_full_test"]["f1"] for r in rows]
            facts[f"{task}/{name}/algospeak"] = [r["symmetric"]["algospeak@0.2/ranked"]["recall"] for r in rows]
            facts[f"{task}/{name}/seeds"] = [r["seed"] for r in rows]
        # Only the attack columns: organic recall is inflated by the disguise shortcut (see the symmetric table)
        mark_best(block, 4)  # more recall left after the ML attack
        mark_best(block, 6, higher=False)  # lower attack success
        rq1_b.append(block)

        # ---- per transform (RoBERTa, M2b, Qwen): recall/FPR, most damaging transform in bold
        block = []
        for name, rows in (("RoBERTa", rob), ("+M2b", m2b)):
            if rows:
                cells = []
                for s in STRATEGIES:
                    rr = np.mean([r["symmetric"][f"{s}@0.2/ranked"]["recall"] for r in rows])
                    ff = np.mean([r["symmetric"][f"{s}@0.2/ranked"]["fpr"] for r in rows])
                    cells.append((rr, ff))
                block.append((lab, name, cells))
        if task in llm:
            block.append((lab, "Qwen2.5-1.5B", [(llm[task]["symmetric"][f"{s}@0.2"]["recall"], llm[task]["symmetric"][f"{s}@0.2"]["fpr"])
                                        for s in STRATEGIES]))
        # bold, per transform, the model with the best both-classes F1 (recall alone rewards flagging disguise)
        best = [max(round(f1_from(*b[2][i], nh, nb), 3) for b in block) for i in range(len(STRATEGIES))]
        rendered = []
        for lab_, name, cells in block:
            row = [lab_, name]
            for i, (rr, ff) in enumerate(cells):
                c = f"{rr:.2f}\\,/\\,{ff:.2f}"
                row.append(f"\\textbf{{{c}}}" if round(f1_from(rr, ff, nh, nb), 3) == best[i] else c)
            rendered.append(row)
        strat_b.append(rendered)

        # ---- HateCheck
        block = []
        for name, rows in (("RoBERTa", rob), ("+M2b", m2b)):
            if rows:
                gg = [hatecheck_groups(r["hatecheck"]) for r in rows]
                block.append([lab, name] + [Cell([x[k] for x in gg]) for k in ("hateful", "spelling", "spelling_m1", "benign")])
        for col in (2, 3, 4, 5):
            mark_best(block, col)
        hc_b.append(block)

        # ---- ML recall by budget, and transfer to the LLM
        block = []
        for name, rows in (("RoBERTa", rob), ("+M2b", m2b)):
            if rows:
                block.append([lab, name] + [Cell([r["attack"][str(b)]["recall"] for r in rows]) for b in P.BUDGETS]
                                + [Cell([r["attack"][str(b)]["attack_success"] for r in rows]) for b in P.BUDGETS])
        nbud = len(P.BUDGETS)
        for col in range(2, 2 + nbud):
            mark_best(block, col)  # more recall left after the attack
        for col in range(2 + nbud, 2 + 2 * nbud):
            mark_best(block, col, higher=False)  # lower attack success
        budget_b.append(block)
        if task in llm and llm[task].get("transfer"):
            facts[f"{task}/transfer"] = llm[task]["transfer"]

    os.makedirs(tex_dir, exist_ok=True)
    render(f"{tex_dir}/clean.tex", "llrrr", [r"Task & Model & $F_1$ & $R$ & FPR \\"], clean_b)
    render(f"{tex_dir}/symmetric.tex", "ll" + "r" * 8,
           [r" & & \multicolumn{2}{c}{Clean} & \multicolumn{3}{c}{Mix} & \multicolumn{3}{c}{Mix + M1} \\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
            r"Task & Model & $R$ & FPR & $R$ & FPR & $F_1^{\pm}$ & $R$ & FPR & $F_1^{\pm}$ \\"], sym_b)
    render(f"{tex_dir}/rq1.tex", "llrrrcrrr",
           [r"Task & Model & $R$(Org.) & $R$(Rand.) & $R_{\mathrm{ML}}$ & $\Delta$ [95\% CI] & ASR & $\bar{q}$ & M1 \\"], rq1_b)
    render(f"{tex_dir}/strategy.tex", "ll" + "r" * 7,
           ["Task & Model & " + " & ".join(SHORT[s] for s in STRATEGIES) + r" \\"], strat_b)
    render(f"{tex_dir}/hatecheck.tex", "llrrrr",
           [r" & & & \multicolumn{2}{c}{Spelling} & \\",
            r"\cmidrule(lr){4-5}",
            r"Trained on & Model & Hateful & Raw & +M1 & Non-hate \\"], hc_b)
    render(f"{tex_dir}/budget.tex", "ll" + "r" * 6,
           [r" & & \multicolumn{3}{c}{$R_{\mathrm{ML}}$} & \multicolumn{3}{c}{ASR} \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
            "Task & Model & " + " & ".join(f"$\\beta{{=}}{b}$" for b in P.BUDGETS) * 1 + " & "
            + " & ".join(f"$\\beta{{=}}{b}$" for b in P.BUDGETS) + r" \\"], budget_b)
    # Budget curves for a pgfplots figure: ML recall at each budget, with organic mix at 0.2 as a single mark.
    styles = {"hatexplain": "c0", "dyna_exp": "c1", "dyna_imp": "c2"}
    plot = []
    for task in P.TASKS:
        for name, dash in (("RoBERTa", "solid"), ("+M2b", "dashed")):
            key = f"{task}/{name}/ml_by_budget"
            if key in facts:
                pts = " ".join(f"({b},{facts[key][b]:.3f})" for b in P.BUDGETS)
                legend = f"{LABELS[task]}" + (" +M2b" if name == "+M2b" else "")
                plot.append(f"\\addplot[{styles[task]}, {dash}, mark=*, mark size=1.2pt] coordinates {{(0,{facts[key + '_clean']:.3f}) {pts}}};"
                            f" \\addlegendentry{{{legend}}}")
                facts.pop(key + "_clean")
        for aug, mark in ((False, "triangle*"), (True, "triangle")):
            org = [r["symmetric"][MIX]["recall"] for r in std.get((task, aug), [])]
            if org:
                plot.append(f"\\addplot[{styles[task]}, only marks, mark={mark}, mark size=2.4pt, forget plot] coordinates {{(0.2,{np.mean(org):.3f})}};")
    open(f"{tex_dir}/budget_plot.tex", "w").write("\n".join(plot) + "\n")
    json.dump(facts, open(os.path.join(tex_dir, "facts.json"), "w"), indent=1)
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(P.ROOT, "results", "tables_final"))
