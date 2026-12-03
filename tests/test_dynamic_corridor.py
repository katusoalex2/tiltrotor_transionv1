import pytest

from scripts import dynamic_corridor


def test_partial_study_rejects_even_existing_trajectory(monkeypatch, tmp_path):
    monkeypatch.setattr(dynamic_corridor, "OUTPUT", tmp_path)
    monkeypatch.setattr(
        dynamic_corridor, "load_study_summary",
        lambda: {"status": "partial_static_corridor_only"},
    )
    (tmp_path / "optimized_trajectory.csv").write_text("stale", encoding="utf-8")

    with pytest.raises(dynamic_corridor.StudyUnavailableError, match="optimization failed"):
        dynamic_corridor.load_study()


def test_missing_trajectory_reports_required_study(monkeypatch, tmp_path):
    monkeypatch.setattr(dynamic_corridor, "OUTPUT", tmp_path)
    monkeypatch.setattr(dynamic_corridor, "load_study_summary", lambda: {"status": "trajectory_replayed"})
    monkeypatch.setattr(dynamic_corridor, "load_static_grid", lambda: {})

    with pytest.raises(dynamic_corridor.StudyUnavailableError, match="optimized trajectory is missing"):
        dynamic_corridor.load_study()


def test_missing_summary_reports_required_study(monkeypatch, tmp_path):
    monkeypatch.setattr(dynamic_corridor, "OUTPUT", tmp_path)

    with pytest.raises(dynamic_corridor.StudyUnavailableError, match="summary is missing"):
        dynamic_corridor.load_study_summary()
