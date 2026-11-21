#!/bin/bash
# Reproduces every Project Update 2 result (finished runs are skipped). Run from src/.
set -u
PY=${PY:-python}
for task in hatexplain dyna_exp dyna_imp; do
  $PY update2.py --task $task --seed 0
done
# The LLM transfer test reads the texts the attack produced against seed 0, so it runs after it.
for task in hatexplain dyna_exp dyna_imp; do
  $PY llm_eval.py --task $task
done
for task in hatexplain dyna_exp dyna_imp; do
  $PY update2.py --task $task --seed 0 --aug2
done
for seed in 1 2; do
  for task in hatexplain dyna_exp dyna_imp; do
    $PY update2.py --task $task --seed $seed
  done
done
