# Evasion-Robust Hate Speech Detection

Code and aggregate results for a CS 59300-03 NLP final project: how much do hate speech classifiers degrade under
organic evasion (leetspeak, homoglyphs, spacing, repeated letters, algospeak) compared with an ML-optimized
synonym attack at the same perturbation budget, on explicit and implicit hate?

**Content warning:** this project concerns offensive language. Datasets are not redistributed, and the repository
holds aggregate numbers only, never evaded or generated hateful text.

## Layout

- `src/pipeline.py`: data loading, pair-aware DynaHate split, evasion transforms, normalizer, metrics
- `src/run_experiments.py`: training, evaluation, and the greedy synonym attack
- `src/run_all.sh`: reproduces every run (finished runs are skipped)
- `src/aggregate.py`: builds `results/summary.md` and the LaTeX tables
- `src/update2.py`, `src/llm_eval.py`, `src/run_update2.sh`: symmetric evaluation, M2b, ML attack, HateCheck and the LLM arm (Update 2 and final paper)
- `src/aggregate_final.py`: builds every table and the budget figure of the final paper
- `results/`: one JSON file per run (`u2__*` files are the final-paper runs)

## Reproducing

Place these in `data/`: `hatexplain.json` and `hatexplain_splits.json` (HateXplain), and `dynahate.csv` (DynaHate).
The attack reads word2vec-google-news-300 from `~/gensim-data/` in gensim `.kv` format.

    pip install -r requirements.txt
    cd src && ./run_all.sh && python aggregate.py

Final paper runs and tables (RoBERTa seeds 0 and 1 on every task, M2b and the LLM on seed 0):

    cd src
    for t in hatexplain dyna_exp dyna_imp; do for s in 0 1; do python update2.py --task $t --seed $s; done; done
    for t in hatexplain dyna_exp dyna_imp; do python update2.py --task $t --seed 0 --aug2; python llm_eval.py --task $t; done
    python aggregate_final.py <paper>/tables

On a 16 GB Mac, quit other memory-heavy apps first: under memory pressure a run can take hours instead of about an hour.
