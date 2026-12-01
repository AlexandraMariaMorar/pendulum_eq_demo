# Changes after protocol-v1

## 2026-11-30: structure check treated exact constants as separate terms

AI Feynman sometimes writes a coefficient with an exact constant, e.g.
`-0.181*(v + sin(theta)*(exp(pi) - 1))`. The structure check kept `exp(pi)`
symbolic, so after expanding it saw two `sin(theta)` terms and reported
"different". It now converts constants to numbers first (`sp.N`), so the
coefficient counts as one term.

This was a bug in the evaluator, not in fitting or selection, so the 42 fits and
the selected equations were kept and only the evaluation was re-run
(`python -m pendulum_lab.run reevaluate`). The frozen config is unchanged.

Effect: 8 AI Feynman runs changed from "different" to "established"
(c01 seed 103, c02 seeds 102-103, c03 seeds 101-103, c04 seeds 102-103), now
reporting a ≈ 4.00 and b ≈ 0.18. None of them counts as recovered (b is about
10% off, the limit is 5%). No other field and no other run changed.

## 2026-12-01: AI Feynman's raw-data front added to its candidates

AI Feynman searches in branches (the raw data, then transformed versions of it) and
finally merges every branch's Pareto front, keeping only formulas no other formula
beats on both size and error. On the real pendulum video (separate experiment on the
`physical_data_experiment` branch) that merge kept one degenerate formula,
`1/(666 + 1/sin(pi))` = 0, whose error was measured on a transformed sub-problem, and
dropped every real fit, including `-30.16*sin(theta)` from its raw-data branch.

The adapter used to read only the merged front (`results/solution_data.txt`). It now
also reads AI Feynman's front on the untransformed data, the first front printed in
its `stdout.log`, as extra candidates (`aifeynman_branch0_row<k>`). Selection is
unchanged: validation data only, same rule. Applied to every AI Feynman run, from
the saved output, with no refitting (`python -m pendulum_lab.run reselect`). The
frozen config is unchanged.

Effect on the benchmark: none. All 21 AI Feynman runs select the same candidate as
before, so every result and figure number is unchanged; only `candidates.json` and
`selection.json` list the extra candidates. The pilot run was not re-read.
