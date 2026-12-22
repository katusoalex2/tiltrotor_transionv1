import json

from scripts import result_viewer, transition_study as study


def test_static_inputs_reused_only_when_complete(monkeypatch, tmp_path):
    monkeypatch.setattr(study, "OUTPUT", tmp_path)
    aircraft = study.load_aircraft_parameters()
    summary = {
        "aircraft_signature": study.aircraft_signature(aircraft),
        "flight_path_angle_deg": 0.0,
        "tilt_convention": study.TILT_CONVENTION,
        "status": "static_corridor",
        "boundaries": {},
    }
    required = ("static_corridor.csv", "trim_schedule.csv", *study.BOUNDARY_FILES.values())
    calls = []

    def regenerate(**kwargs):
        calls.append(kwargs)
        (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        for name in required:
            (tmp_path / name).touch()

    monkeypatch.setattr(study, "main", regenerate)
    study.ensure_static_study(workers=1)
    study.ensure_static_study(workers=1)
    assert len(calls) == 1

    (tmp_path / "trim_schedule.csv").unlink()
    study.ensure_static_study(workers=1)
    assert len(calls) == 2


def test_viewer_failure_preserves_saved_result(monkeypatch, tmp_path, capsys):
    result = tmp_path / "plot.png"
    result.write_bytes(b"figure")

    def unavailable(_path):
        raise OSError("no viewer")

    monkeypatch.setattr(result_viewer.os, "startfile", unavailable, raising=False)
    result_viewer.open_result(result)
    assert result.read_bytes() == b"figure"
    assert "Open the saved file manually" in capsys.readouterr().out


def test_locked_result_keeps_new_output(monkeypatch, tmp_path):
    result = tmp_path / "plot.png"
    result.write_bytes(b"old")

    def locked(_source, _target):
        raise PermissionError("file in use")

    monkeypatch.setattr(result_viewer.os, "replace", locked)
    with result_viewer.result_destination(result) as destination:
        destination.write_bytes(b"new")

    assert result.read_bytes() == b"old"
    assert destination.read_bytes() == b"new"
