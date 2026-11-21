# Update 2 summary

## HateXplain
RoBERTa seeds 1 clean full-test F1 0.885; Update 1 RoBERTa 0.884 (0.004)
val F1 0.867; train minutes 35
attack detected/hateful [357] / 400; queries 56; subs 3.04
ML recall by budget: 0.1: 0.79, 0.2: 0.75, 0.3: 0.72
mix random FPR 0.10 vs ranked FPR 0.05
both-classes-disguised F1 (mix) 0.69 vs clean eval F1 0.86
M2b clean full-test F1 0.879; algospeak (held out) recall 0.87 fpr 0.11; train minutes 439
LLM clean {"f1": 0.565, "macro_f1": 0.507, "precision": 0.405, "recall": 0.935, "acc": 0.514} fpr 0.701; transfer {'n': 67, 'llm_flags_original': 0.9402985074626866, 'llm_flags_adversarial': 0.8656716417910447, 'flags_adv_given_orig': 0.9047619047619048}; seconds 100346

## DynaHate-Exp
RoBERTa seeds 1 clean full-test F1 0.809; Update 1 RoBERTa 0.816 (0.004)
val F1 0.824; train minutes 47
attack detected/hateful [322] / 400; queries 46; subs 2.53
ML recall by budget: 0.1: 0.49, 0.2: 0.41, 0.3: 0.33
mix random FPR 0.59 vs ranked FPR 0.60
both-classes-disguised F1 (mix) 0.51 vs clean eval F1 0.73
M2b clean full-test F1 0.824; algospeak (held out) recall 0.81 fpr 0.13; train minutes 63
LLM clean {"f1": 0.501, "macro_f1": 0.561, "precision": 0.36, "recall": 0.82, "acc": 0.57} fpr 0.520; transfer {'n': 189, 'llm_flags_original': 0.8201058201058201, 'llm_flags_adversarial': 0.6878306878306878, 'flags_adv_given_orig': 0.7935483870967742}; seconds 26428

## DynaHate-Imp
RoBERTa seeds 1 clean full-test F1 0.382; Update 1 RoBERTa 0.388 (0.034)
val F1 0.380; train minutes 327
attack detected/hateful [62] / 227; queries 42; subs 1.38
ML recall by budget: 0.1: 0.06, 0.2: 0.04, 0.3: 0.03
mix random FPR 0.05 vs ranked FPR 0.04
both-classes-disguised F1 (mix) 0.25 vs clean eval F1 0.38
LLM clean {"f1": 0.27, "macro_f1": 0.441, "precision": 0.178, "recall": 0.555, "acc": 0.493} fpr 0.520; transfer {'n': 55, 'llm_flags_original': 0.6909090909090909, 'llm_flags_adversarial': 0.6, 'flags_adv_given_orig': 0.8421052631578947}; seconds 16810

## Clean (eval set)

HateXplain | TF-IDF+LR | 1 | 0.79 | 0.81 | 0.12
HateXplain | BERT | 1 | 0.83 | 0.86 | 0.10
HateXplain | RoBERTa | 1 | 0.86 | 0.89 | 0.10
HateXplain | RoBERTa + M2b | 1 | 0.85 | 0.89 | 0.11
HateXplain | Qwen2.5-1.5B (0-shot) | 1 | 0.57 | 0.94 | 0.70
DynaHate-Exp | TF-IDF+LR | 1 | 0.52 | 0.59 | 0.24
DynaHate-Exp | BERT | 1 | 0.70 | 0.79 | 0.17
DynaHate-Exp | RoBERTa | 1 | 0.73 | 0.81 | 0.15
DynaHate-Exp | RoBERTa + M2b | 1 | 0.76 | 0.81 | 0.11
DynaHate-Exp | Qwen2.5-1.5B (0-shot) | 1 | 0.50 | 0.82 | 0.52
DynaHate-Imp | TF-IDF+LR | 1 | 0.13 | 0.07 | 0.02
DynaHate-Imp | BERT | 1 | 0.32 | 0.22 | 0.03
DynaHate-Imp | RoBERTa | 1 | 0.38 | 0.27 | 0.03
DynaHate-Imp | Qwen2.5-1.5B (0-shot) | 1 | 0.27 | 0.56 | 0.52

## Symmetric (mix@0.2): clean R/FPR, mix R/FPR, mix+M1 R/FPR

HateXplain | RoBERTa | 0.89 | 0.10 | 0.57 | 0.05 | 0.87 | 0.09
HateXplain | + M2 (Update 1) | 0.87 | 0.10 | 1.00 | 0.97 | 0.89 | 0.25
HateXplain | + M2b (both classes) | 0.89 | 0.11 | 0.88 | 0.13 | 0.88 | 0.11
HateXplain | Qwen2.5-1.5B (0-shot) | 0.94 | 0.70 | 0.89 | 0.78 | 0.93 | 0.70
DynaHate-Exp | RoBERTa | 0.81 | 0.15 | 0.92 | 0.60 | 0.81 | 0.21
DynaHate-Exp | + M2 (Update 1) | 0.81 | 0.12 | 0.99 | 0.98 | 0.86 | 0.31
DynaHate-Exp | + M2b (both classes) | 0.81 | 0.11 | 0.76 | 0.15 | 0.82 | 0.13
DynaHate-Exp | Qwen2.5-1.5B (0-shot) | 0.82 | 0.52 | 0.86 | 0.64 | 0.82 | 0.54
DynaHate-Imp | RoBERTa | 0.27 | 0.03 | 0.17 | 0.04 | 0.26 | 0.04
DynaHate-Imp | + M2 (Update 1) | 0.41 | 0.06 | 0.99 | 0.98 | 0.58 | 0.25
DynaHate-Imp | Qwen2.5-1.5B (0-shot) | 0.56 | 0.52 | 0.71 | 0.64 | 0.58 | 0.53

## RQ1

HateXplain | 0.57 | 0.83 | 0.75 | $-$0.18 [$-$0.22, $-$0.13] | 0.19 | 0.01
HateXplain (M2b) | 0.88 | 0.91 | 0.68 | +0.20 [+0.16, +0.24] | 0.29 | 0.01
DynaHate-Exp | 0.92 | 0.94 | 0.41 | +0.51 [+0.46, +0.56] | 0.59 | 0.02
DynaHate-Exp (M2b) | 0.76 | 0.79 | 0.39 | +0.37 [+0.32, +0.42] | 0.60 | 0.03
DynaHate-Imp | 0.17 | 0.22 | 0.04 | +0.14 [+0.09, +0.18] | 0.89 | 0.00

## HateCheck

HateXplain | RoBERTa | 0.28 | 0.21 | 0.27 | 0.89
HateXplain | RoBERTa + M2b | 0.50 | 0.46 | 0.45 | 0.87
DynaHate-Exp | RoBERTa | 0.96 | 0.87 | 0.89 | 0.89
DynaHate-Exp | RoBERTa + M2b | 0.97 | 0.82 | 0.87 | 0.95
DynaHate-Imp | RoBERTa | 0.15 | 0.09 | 0.11 | 0.98

## Per strategy recall/FPR

HateXplain | RoBERTa | 0.50/0.04 | 0.43/0.03 | 0.42/0.03 | 0.60/0.04 | 0.80/0.08 | 0.89/0.09 | 0.57/0.05
HateXplain | Qwen | 0.91/0.78 | 0.88/0.76 | 0.86/0.71 | 0.89/0.78 | 0.92/0.82 | 0.94/0.67 | 0.89/0.78
DynaHate-Exp | RoBERTa | 0.97/0.71 | 0.98/0.82 | 0.82/0.36 | 0.89/0.47 | 0.85/0.37 | 0.81/0.17 | 0.92/0.60
DynaHate-Exp | Qwen | 0.85/0.63 | 0.83/0.63 | 0.82/0.55 | 0.87/0.64 | 0.89/0.69 | 0.81/0.52 | 0.86/0.64
DynaHate-Imp | RoBERTa | 0.16/0.03 | 0.16/0.03 | 0.12/0.02 | 0.19/0.06 | 0.15/0.04 | 0.25/0.03 | 0.17/0.04
DynaHate-Imp | Qwen | 0.70/0.61 | 0.73/0.65 | 0.62/0.56 | 0.69/0.63 | 0.79/0.67 | 0.55/0.52 | 0.71/0.64
