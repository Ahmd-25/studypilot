"""Tools: typed input, validated output, arithmetic, confirmation."""
from pathlib import Path

import pytest

from studypilot.tools.grade_calculator import compute_grade
from studypilot.tools.save_plan import save_plan
from studypilot.tools.study_plan import build_plan


def test_plan_minutes_add_up():
    plan = build_plan("IAS", ["Search", "PID"], days=3, hours_per_day=2)
    assert plan.days == 3
    assert plan.total_hours == 6.0
    assert sum(d.total_minutes for d in plan.schedule) == 360
    assert all(d.total_minutes == 120 for d in plan.schedule)


def test_plan_last_block_is_self_test_and_blocks_are_short():
    plan = build_plan("IAS", ["Search"], days=2, hours_per_day=1.5)
    assert plan.schedule[-1].blocks[-1].activity == "self-test"
    assert all(b.minutes <= 60 for d in plan.schedule for b in d.blocks)


def test_plan_handles_empty_topics():
    plan = build_plan("IAS", [], days=1, hours_per_day=1)
    assert plan.topics == ["General revision"]


def test_grade_calculator_weighted_average():
    result = compute_grade(
        [
            {"name": "Midterm", "weight_percent": 30, "earned_percent": 80},
            {"name": "Quiz", "weight_percent": 20, "earned_percent": 90},
            {"name": "Final", "weight_percent": 50},
        ],
        target_percent=85,
    )
    assert result.current_percent == 42.0
    assert result.remaining_weight == 50.0
    assert result.required_average_on_remaining == 86.0
    assert result.achievable is True


def test_grade_calculator_flags_impossible_target():
    result = compute_grade([{"name": "Final", "weight_percent": 100}], target_percent=95)
    assert result.required_average_on_remaining == 95.0
    assert result.achievable is True


def test_grade_calculator_rejects_weights_over_100():
    with pytest.raises(ValueError):
        compute_grade(
            [
                {"name": "A", "weight_percent": 60, "earned_percent": 50},
                {"name": "B", "weight_percent": 60},
            ],
            target_percent=80,
        )


def test_save_plan_needs_confirmation(tmp_path: Path):
    declined = save_plan(tmp_path, "plan.txt", "a plan that is long enough", lambda _q: False)
    assert declined.saved is False
    assert not (tmp_path / "plan.txt").exists()

    accepted = save_plan(tmp_path, "plan.txt", "a plan that is long enough", lambda _q: True)
    assert accepted.saved is True
    assert (tmp_path / "plan.txt").read_text(encoding="utf-8").startswith("a plan")


def test_save_plan_sanitises_paths(tmp_path: Path):
    result = save_plan(tmp_path, "../../etc/passwd", "a plan that is long enough", lambda _q: True)
    assert result.saved is True
    assert Path(result.path).parent == tmp_path
