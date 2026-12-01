"""AI Feynman's raw-data front is read from its log, next to its final front."""
from pendulum_lab.adapters.aifeynman_adapter import raw_branch_candidates

LOG = """Checking polyfit

Pareto frontier in the current branch:

Complexity #  MDL Loss #  Expression
42.01 30.01 0.005553763655+(-x0)
56.48 27.17 -3.931910319834*sin(x0)

Checking for brute force +

Pareto frontier in the current branch:

Complexity #  MDL Loss #  Expression
1.0 1.0 x1
"""


def test_only_the_first_front_is_read(tmp_path):
    (tmp_path / "stdout.log").write_text(LOG)
    c = raw_branch_candidates(tmp_path / "stdout.log", {})
    assert [x["candidate_id"] for x in c] == ["aifeynman_branch0_row0", "aifeynman_branch0_row1"]
    assert [x["expression"] for x in c] == ["0.005553763655+(-theta)", "-3.931910319834*sin(theta)"]


def test_a_log_without_a_front_gives_no_candidates(tmp_path):
    (tmp_path / "stdout.log").write_text("Checking for brute force + \n")
    assert raw_branch_candidates(tmp_path / "stdout.log", {}) == []
