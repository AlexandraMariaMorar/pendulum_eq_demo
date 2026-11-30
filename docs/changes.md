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
