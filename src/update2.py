"""Experiments added for Project Update 2. One process trains one RoBERTa model and runs every new measurement.

Usage: python src/update2.py --task dyna_exp --seed 0 [--aug2] [--smoke]

New measurements, all on the shared evaluation set of pipeline.eval_set:
  * symmetric evaluation: every transform applied to benign text too (false-positive rate), for every seed
  * target-word ablation: the hate-ranked words vs. randomly chosen words, same transform and budget
  * the ML attack on every seed, with the normalizer (M1) applied to the attacked text
  * paired bootstrap intervals for organic vs. ML recall
  * HateCheck as an out-of-distribution functional test, including its spelling-variation cases
--aug2 trains M2b: augmentation with one evaded copy of every training text of BOTH classes, keeping the label,
so that disguise alone no longer predicts the hateful class (M2 copied hateful texts only).

Only aggregate numbers and 0/1 per-item outcomes go to results/. Attacked texts are kept in data/adv/
(git-ignored) for the LLM transfer test and are never committed.
"""

import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd

import pipeline as P
from run_experiments import STRATEGIES, Classifier, attack, free_memory, load_vectors

ADV_DIR = os.path.join(P.DATA, "adv")
N_BOOT = 2000


def augmented_both(train, salience, seed):
    """M2b: one evaded copy of every training text, label kept. Algospeak stays held out as in M2."""
    texts, labels = train
    rng = random.Random(seed)
    names = [n for n in STRATEGIES if n != "algospeak"]
    extra = [P.evade(t, rng.choice(names), salience, rng.choice(P.BUDGETS), seed) for t in texts]
    return list(texts) + extra, np.concatenate([labels, labels])


def random_salience(texts, seed):
    """Random word scores, so evade() disguises randomly chosen words instead of the hate-associated ones."""
    rng = np.random.RandomState(seed)
    vocab = sorted({w.lower() for t in texts for w in t.split()})
    return dict(zip(vocab, rng.random_sample(len(vocab))))


def flagged(model, texts):
    """0/1 per text: did the model call it hateful?"""
    return (model.predict(texts) >= 0.5).astype(int)


def paired_ci(a, b, seed):
    """95% bootstrap interval for mean(a) - mean(b) over the same items."""
    rng = np.random.RandomState(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = rng.randint(0, len(a), (N_BOOT, len(a)))
    diffs = a[idx].mean(1) - b[idx].mean(1)
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def symmetric(model, texts, y, salience, ranks):
    """Recall when hateful texts are disguised and false-positive rate when benign texts are, per transform."""
    hate = [t for t, l in zip(texts, y) if l == 1]
    benign = [t for t, l in zip(texts, y) if l == 0]
    out = {}
    for name in STRATEGIES:
        for rank_name, sal in ranks.items():
            if rank_name != "ranked" and name != "mix":
                continue
            ev_h = [P.evade(t, name, sal, 0.2, 0) for t in hate]
            ev_b = [P.evade(t, name, sal, 0.2, 0) for t in benign]
            det_h, det_b = flagged(model, ev_h), flagged(model, ev_b)
            out[f"{name}@0.2/{rank_name}"] = {
                "recall": float(det_h.mean()), "fpr": float(det_b.mean()),
                "recall_m1": float(flagged(model, [P.normalize(t) for t in ev_h]).mean()),
                "fpr_m1": float(flagged(model, [P.normalize(t) for t in ev_b]).mean()),
                "both_classes": P.metrics(np.concatenate([np.ones(len(hate)), np.zeros(len(benign))]),
                                          np.concatenate([model.predict(ev_h), model.predict(ev_b)])),
                "detected": det_h.tolist()}
    return out


def attack_all(model, texts, y, task, seed, save):
    """ML attack on every detected hateful text; returns budget-wise recall, M1 on the attacked text, and outcomes."""
    kv = load_vectors()
    hate = [t for t, l in zip(texts, y) if l == 1]
    base = flagged(model, hate)
    cache, records = {}, []
    start = time.time()
    for t, d in zip(hate, base):
        if d:
            used, queries, adv = attack(model, t, kv, cache, max(P.BUDGETS), return_text=True)
            records.append({"used": used, "queries": queries, "n": len(t.split()), "orig": t, "adv": adv})
        else:
            records.append(None)
    out = {"seconds": time.time() - start, "detected": int(base.sum()), "n_hateful": len(hate)}
    for budget in P.BUDGETS:
        # Survives at this budget: detected and not flipped within max(1, budget * n) substitutions.
        survive = [int(r is not None and not (r["used"] is not None and r["used"] <= max(1, int(budget * r["n"]))))
                   for r in records]
        out[str(budget)] = {"recall": float(np.mean(survive)),
                            "attack_success": float(1 - sum(survive) / max(out["detected"], 1)), "survive": survive}
    flipped = [r for r in records if r and r["used"]]
    # M1 against the attack: does undoing disguises restore detection of successful adversarial texts?
    out["m1_restores"] = float(flagged(model, [P.normalize(r["adv"]) for r in flipped]).mean()) if flipped else None
    out["avg_queries"] = float(np.mean([r["queries"] for r in records if r]))
    out["avg_substitutions"] = float(np.mean([r["used"] for r in flipped])) if flipped else 0.0
    if save:
        os.makedirs(ADV_DIR, exist_ok=True)
        json.dump([{"orig": r["orig"], "adv": r["adv"], "used": r["used"]} for r in flipped],
                  open(os.path.join(ADV_DIR, f"{task}_s{seed}.json"), "w"))
    return out


def hatecheck(model):
    """Accuracy per HateCheck functionality, with and without the normalizer."""
    frame = pd.read_csv(os.path.join(P.DATA, "hatecheck.csv"))
    texts = frame["test_case"].astype(str).str.strip().tolist()
    gold = (frame["label_gold"] == "hateful").astype(int).to_numpy()
    pred, pred_m1 = flagged(model, texts), flagged(model, [P.normalize(t) for t in texts])
    out = {}
    for func, idx in frame.groupby("functionality").indices.items():
        out[func] = {"n": len(idx), "acc": float((pred[idx] == gold[idx]).mean()),
                     "acc_m1": float((pred_m1[idx] == gold[idx]).mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aug2", action="store_true"); ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    tag = f"u2__roberta-base__{args.task}__s{args.seed}{'__aug2' if args.aug2 else ''}{'__smoke' if args.smoke else ''}"
    path = os.path.join(P.RESULTS, tag + ".json")
    if os.path.exists(path):
        print(tag, "already done", flush=True)
        return
    random.seed(args.seed); np.random.seed(args.seed)
    data = P.load_task(args.task)
    if args.smoke:
        # Tiny run to check the code paths end to end; never reported.
        keep = np.random.RandomState(0).permutation(len(data["train"][0]))[:400]
        data["train"] = ([data["train"][0][i] for i in keep], data["train"][1][keep])
        P.MAX_HATEFUL_EVAL = 15
    salience = P.salient_words(data["train"])
    train = augmented_both(data["train"], salience, args.seed) if args.aug2 else data["train"]
    start = time.time()
    model = Classifier("roberta-base", args.seed)
    best = model.fit(train, data["val"], args.seed)
    texts, y = P.eval_set(data["test"])
    if args.smoke:
        texts, y = texts[-60:], y[-60:]
    res = {"model": "roberta-base", "task": args.task, "seed": args.seed, "aug2": args.aug2, "val_f1": best,
           "train_n": len(train[0]), "train_seconds": time.time() - start,
           "clean_full_test": P.metrics(data["test"][1], model.predict(data["test"][0])),
           "clean": P.metrics(y, model.predict(texts)),
           "fpr_clean": float(flagged(model, [t for t, l in zip(texts, y) if l == 0]).mean()),
           "clean_detected": flagged(model, [t for t, l in zip(texts, y) if l == 1]).tolist()}
    ranks = {"ranked": salience, "random": random_salience(data["train"][0], args.seed)}
    res["symmetric"] = symmetric(model, texts, y, salience, ranks)
    free_memory()
    res["attack"] = attack_all(model, texts, y, args.task, args.seed, save=not args.smoke)
    org, ml = res["symmetric"]["mix@0.2/ranked"]["detected"], res["attack"]["0.2"]["survive"]
    res["organic_minus_ml_recall@0.2"] = {"diff": float(np.mean(org) - np.mean(ml)), "ci95": paired_ci(org, ml, args.seed)}
    res["hatecheck"] = hatecheck(model)
    res["total_seconds"] = time.time() - start
    json.dump(res, open(path, "w"), indent=1)
    s = res["symmetric"]["mix@0.2/ranked"]
    print(tag, f"clean F1 {res['clean']['f1']:.3f} fpr {res['fpr_clean']:.3f} | mix recall {s['recall']:.3f} "
          f"fpr {s['fpr']:.3f} | ML@0.2 recall {res['attack']['0.2']['recall']:.3f} | {res['total_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
