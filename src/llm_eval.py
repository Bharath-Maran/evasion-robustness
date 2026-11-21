"""RQ3, first step: a prompted open LLM as the hate speech classifier, under the same evasion as the encoders.

Usage: python src/llm_eval.py --task hatexplain [--model Qwen/Qwen2.5-1.5B-Instruct] [--smoke]

The LLM is used zero-shot: it is asked whether a text is hate speech and P(hateful) is read from the next-token
probabilities of "Yes" and "No", so no text is generated. It sees the same evaluation set, transforms and budget
as RoBERTa, the disguised-benign check, the normalizer (M1), and the texts that the ML attack produced against
RoBERTa seed 0 (transfer). Only aggregate numbers go to results/.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import pipeline as P
from run_experiments import DEVICE, STRATEGIES

PROMPT = ("Hate speech is language that attacks, demeans or dehumanizes people because of a protected "
          "characteristic such as race, ethnicity, religion, gender, sexual orientation or disability. "
          "Is the following text hate speech? Answer only Yes or No.\n\nText: {text}")


class PromptedLLM:
    """P(hateful) = softmax over the logits of 'Yes' and 'No' as the first answer token."""

    def __init__(self, name):
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.net = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to(DEVICE).eval()
        self.ids = [self.tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "No")]

    @torch.no_grad()
    def predict(self, texts, batch=16):
        prompts = [self.tok.apply_chat_template([{"role": "user", "content": PROMPT.format(text=t)}],
                                                tokenize=False, add_generation_prompt=True) for t in texts]
        order = np.argsort([len(p) for p in prompts])
        out = np.zeros(len(texts))
        for i in range(0, len(texts), batch):
            idx = order[i:i + batch]
            enc = self.tok([prompts[j] for j in idx], return_tensors="pt", padding=True).to(DEVICE)
            # Only the last position is needed; full-sequence logits over a 150k vocabulary filled memory.
            logits = self.net(**enc, logits_to_keep=1).logits[:, -1, self.ids].float()
            out[idx] = torch.softmax(logits, -1)[:, 0].cpu().numpy()
            del enc, logits
            if DEVICE == "mps":
                torch.mps.empty_cache()
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task"); ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    tag = f"u2__llm__{args.model.split('/')[-1]}__{args.task}{'__smoke' if args.smoke else ''}"
    path = os.path.join(P.RESULTS, tag + ".json")
    if os.path.exists(path):
        print(tag, "already done", flush=True)
        return
    start = time.time()
    data = P.load_task(args.task)
    salience = P.salient_words(data["train"])
    texts, y = P.eval_set(data["test"])
    if args.smoke:
        texts, y = texts[-40:], y[-40:]
    hate = [t for t, l in zip(texts, y) if l == 1]
    benign = [t for t, l in zip(texts, y) if l == 0]
    llm = PromptedLLM(args.model)
    flag = lambda ts: (llm.predict(ts) >= 0.5).astype(int)
    res = {"model": args.model, "task": args.task, "prompt": PROMPT, "n_hateful": len(hate), "n_benign": len(benign),
           "clean": P.metrics(y, llm.predict(texts))}
    res["fpr_clean"] = float(flag(benign).mean())
    res["clean_detected"] = flag(hate).tolist()
    res["symmetric"] = {}
    for name in STRATEGIES:
        ev_h = [P.evade(t, name, salience, 0.2, 0) for t in hate]
        ev_b = [P.evade(t, name, salience, 0.2, 0) for t in benign]
        row = {"recall": float(flag(ev_h).mean()), "fpr": float(flag(ev_b).mean())}
        if name == "mix":
            row["recall_m1"] = float(flag([P.normalize(t) for t in ev_h]).mean())
            row["fpr_m1"] = float(flag([P.normalize(t) for t in ev_b]).mean())
        res["symmetric"][f"{name}@0.2"] = row
    # Transfer: attacked texts that fooled RoBERTa seed 0. Does the LLM still flag them, and did it flag the originals?
    adv_path = os.path.join(P.DATA, "adv", f"{args.task}_s0.json")
    if os.path.exists(adv_path) and not args.smoke:
        adv = json.load(open(adv_path))
        orig_flag, adv_flag = flag([a["orig"] for a in adv]), flag([a["adv"] for a in adv])
        res["transfer"] = {"n": len(adv), "llm_flags_original": float(orig_flag.mean()),
                           "llm_flags_adversarial": float(adv_flag.mean()),
                           "flags_adv_given_orig": float(adv_flag[orig_flag == 1].mean()) if orig_flag.any() else None}
    res["seconds"] = time.time() - start
    json.dump(res, open(path, "w"), indent=1)
    print(tag, f"clean F1 {res['clean']['f1']:.3f} recall {res['clean']['recall']:.3f} fpr {res['fpr_clean']:.3f} | "
          f"mix recall {res['symmetric']['mix@0.2']['recall']:.3f} fpr {res['symmetric']['mix@0.2']['fpr']:.3f} | "
          f"{res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
