import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gemini_read as g  # noqa: E402
import store  # noqa: E402

GOOD = {"video": {"duration_s": 24.0}, "elements": [{"id": f"e{i}"} for i in range(5)],
        "sound": {"speech": [{"text": "Performance is engineered."}]}}


def test_parse_repairs_stray_quotes():
    raw = '{\n"elements": [\n{\n"text": ""Oh, mom\'s good.",\n"t": 1\n}\n],\n"words": [{ "w": ""Oh,", "t": 2 }]\n}'
    d = g.parse_answer(json.dumps(raw))  # browser_evaluate saves a JSON string
    assert d["elements"][0]["text"].startswith('"Oh')
    assert d["words"][0]["w"] == '"Oh,'


def test_judge_states():
    assert g.judge(json.dumps(GOOD), 24.06)[0] == "ok"
    unsure = dict(GOOD, video={"duration_s": "unsure"}, elements=[])
    assert g.judge(json.dumps(unsure), 24.0)[0] == "not_read"
    assert g.judge("I cannot open or view the attached video (P06.mp4) because the file could not be opened.",
                   18.0)[0] == "not_read"
    assert g.judge(json.dumps(GOOD), 40.0)[0] == "wrong_video"
    assert g.judge("no json here", 10.0)[0] == "invalid"


def test_numbers_as_strings_are_read():
    doc = dict(GOOD, video={"duration_s": "24.00"},
               elements=[{"id": "7", "text": "2026", "t_in": "1.50", "box": ["10", "20", "30", "5"]}] * 3)
    state, d, _ = g.judge(json.dumps(doc), 24.06)
    assert state == "ok"
    assert d["video"]["duration_s"] == 24.0 and d["elements"][0]["t_in"] == 1.5
    assert d["elements"][0]["box"] == [10.0, 20.0, 30.0, 5.0]
    assert d["elements"][0]["text"] == "2026" and d["elements"][0]["id"] == "7"


def test_settings_default_and_setup(home):
    assert store.settings()["gemini_read"] == {"route": "off", "preapproved": False, "upload_dir": None,
                                               "browser": "playwright"}
    assert g.main(["setup", "--route", "playwright", "--preapproved", "yes", "--upload-dir", str(home)]) == 0
    c = store.settings()["gemini_read"]
    assert c["route"] == "playwright" and c["preapproved"] is True and c["upload_dir"] == str(home)


def _pack(tmp_path):
    pack = tmp_path / "pack"
    (pack / "refs").mkdir(parents=True)
    (pack / "analysis" / "V01").mkdir(parents=True)
    (pack / "fingerprint.json").write_text(json.dumps({"held_out": ["V02"]}), encoding="utf-8")
    return pack


def test_prep_needs_yes_without_standing_yes(home, tmp_path):
    pack = _pack(tmp_path)
    assert g.main(["prep", str(pack), "--all", "--upload-dir", str(tmp_path / "up")]) == 2


def test_ingest_writes_read_and_queue(home, tmp_path, monkeypatch):
    pack = _pack(tmp_path)
    up = tmp_path / "up"
    up.mkdir()
    (up / "V01.gemini.txt").write_text(json.dumps(json.dumps(GOOD)), encoding="utf-8")
    g.save_queue(pack, {"upload_dir": str(up), "items": {"V01": {"duration_s": 24.1, "upload": ""}}})
    assert g.main(["ingest", str(pack), "--id", "V01"]) == 0
    doc = json.loads((pack / "analysis" / "V01" / "gemini_read.json").read_text(encoding="utf-8"))
    assert doc["_meta"]["source"] == "gemini-playwright" and doc["_meta"]["schema"] == g.SCHEMA
    assert g.load_queue(pack)["items"]["V01"]["state"] == "ok"
    (up / "V01.gemini.txt").write_text("the file could not be opened", encoding="utf-8")
    assert g.main(["ingest", str(pack), "--id", "V01"]) == 3


def test_scripts_carry_prompt_and_sign_in_guard():
    assert "signed_in: false" in g.OPEN_JS
    js = g.ASK_JS.replace("__PROMPT__", json.dumps(g.PROMPT)).replace("__RETRY__", json.dumps(g.RETRY_PROMPT))
    assert "__PROMPT__" not in js and '"design_system"' in js.replace('\\"', '"')


def test_api_without_yes_prints_price_and_stops(home, tmp_path, monkeypatch):
    pack = _pack(tmp_path)
    monkeypatch.setattr(g, "find_video", lambda p, v: Path("x.mp4"))
    monkeypatch.setattr(g, "duration", lambda p: 30.0)
    assert g.main(["api", str(pack), "--id", "V01", "--redo"]) == 2


def test_reconcile_all_reads_gemini_read_by_default(tmp_path):
    import reconcile
    pack = _pack(tmp_path)
    (pack / "analysis" / "V01" / "gemini_read.json").write_text(json.dumps(GOOD), encoding="utf-8")
    seen = []
    orig = reconcile.reconcile
    reconcile.reconcile = lambda read, d: seen.append(d.name) or {
        "counts": {"measured_named": 0, "named": 0, "noise": 0, "measured_layers": 0},
        "design": {"palette": []}, "cuts": {"read_only_check_by_eye": []}, "clock_offset_s": 0.0}
    try:
        assert reconcile.main([str(pack), "--all"]) == 0
    finally:
        reconcile.reconcile = orig
    assert seen == ["V01"]
