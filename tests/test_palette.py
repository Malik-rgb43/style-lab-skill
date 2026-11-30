import json
import random

import pytest

import palette
from conftest import run_cli

ROLE_KEYS = {"background", "surface", "text", "muted", "brand", "brand_deep", "tint", "accent", "highlight",
             "caption_pill", "cta"}
CHECK_KEYS = {"text_on_background", "text_on_surface", "muted_on_background", "brand_on_background",
              "caption_text", "cta_text",
              "text_on_highlight", "accent_large_text", "accent_vs_brand_cvd", "one_accent", "pass"}
FIXTURES = ["#008754", "#7C5CFF", "#E11D48", "#111111", "#FFD400"]


def test_parse_hex_forms():
    assert palette.parse_hex("008754") == "#008754"
    assert palette.parse_hex("#0a5") == "#00AA55"
    assert palette.parse_hex(" #008754 ") == "#008754"
    for bad in ("rgb(0,0,0)", "##008754", "#12345", ""):
        with pytest.raises(ValueError, match="hex colour like #008754"):
            palette.parse_hex(bad)


def test_oklch_roundtrip():
    rnd = random.Random(7)
    for _ in range(20):
        h = "#" + "".join(f"{rnd.randrange(256):02X}" for _ in range(3))
        assert palette.delta_e2000(h, palette.oklch_to_hex(*palette.hex_to_oklch(h))) < 0.5, h


def test_oklch_gamut_clamp():
    out = palette.oklch_to_hex(0.7, 0.5, 145)  # far outside sRGB
    L, C, H = palette.hex_to_oklch(out)
    assert abs(L - 0.7) < 0.01 and abs(H - 145) < 3 and C < 0.5


def test_ramp_monotonic():
    for h in ("#008754", "#7C5CFF", "#F18044"):
        r = palette.ramp(h)
        assert list(r) == [50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 950]
        ls = [palette.hex_to_oklch(r[k])[0] for k in r]
        assert all(a > b for a, b in zip(ls, ls[1:])), (h, ls)
        assert ls[0] > 0.95 and ls[-1] < 0.25


def test_contrast_known():
    assert palette.contrast("#FFFFFF", "#000000") == pytest.approx(21, rel=1e-3)
    assert palette.contrast("#777777", "#777777") == pytest.approx(1)


def test_delta_e2000_sharma_pair():
    # Sharma, Wu and Dalal (2005) test data, pair 1
    assert palette._de2000((50, 2.6772, -79.7751), (50, 0, -82.7485)) == pytest.approx(2.0425, abs=1e-4)


def test_accent_rule():
    def hue(h):
        return palette.hex_to_oklch(h)[2]
    assert abs(hue(palette.accent_for("#008754")) - 50) < 3   # cool brand -> warm orange
    assert abs(hue(palette.accent_for("#E11D48")) - 250) < 3  # warm brand -> blue


def test_neutral_brands_get_blue_accent():
    hues = [palette.hex_to_oklch(palette.accent_for(h))[2] for h in ("#FFFFFF", "#808080", "#000000", "#111111")]
    assert all(abs(h - 250) < 3 for h in hues), hues
    assert len({palette.accent_for(h) for h in ("#FFFFFF", "#808080", "#000000")}) == 1


def test_proposals_shape():
    ps = palette.proposals("#008754")
    assert [p["kind"] for p in ps] == ["monochrome", "analogous", "accent"]
    for p in ps:
        assert set(p) == {"kind", "brand", "ramp", "neutrals", "accent", "roles", "labels", "checks"}
        assert p["brand"] == "#008754"
        assert set(p["roles"]) == set(p["labels"]) == {"dark", "light"}
        for theme in p["roles"].values():
            assert set(theme) == ROLE_KEYS
        for lab in p["labels"].values():
            assert set(lab) == {"caption", "cta", "highlight", "accent_text"}
        assert set(p["checks"]) == CHECK_KEYS


def test_teal_fixture():
    p = palette.proposals("#008754")[2]
    assert p["kind"] == "accent"
    de = palette.delta_e2000
    light = p["roles"]["light"]
    assert de(p["accent"], "#F18044") <= 10
    assert de(light["brand_deep"], "#014D46") <= 12
    assert de(light["tint"], "#BFE9CF") <= 12
    assert de(light["background"], "#F5F6F1") <= 12


def _verify(p):
    """Recompute every bar from the stored roles and labels, per theme (never trust the reported numbers)."""
    c, ct = p["checks"], palette.contrast
    assert c["pass"] is True, (p["brand"], p["kind"], c)
    for t in ("light", "dark"):
        r, lab = p["roles"][t], p["labels"][t]
        where = (p["brand"], p["kind"], t)
        assert ct(r["text"], r["background"]) >= 4.5 and ct(r["text"], r["surface"]) >= 4.5, where
        assert ct(r["muted"], r["background"]) >= 4.5, where
        assert ct(lab["caption"], r["caption_pill"]) >= 4.5, where
        assert ct(lab["cta"], r["cta"]) >= 4.5, where
        assert ct(lab["highlight"], r["highlight"]) >= 4.5, where
        assert ct(lab["accent_text"], r["background"]) >= 3.0, where
        assert palette.cvd_delta(lab["accent_text"], r["brand"]) >= 10, where
        La, Ca, Ha = palette.hex_to_oklch(r["accent"])
        Lt, Ct, Ht = palette.hex_to_oklch(lab["accent_text"])
        assert Ct < 0.03 or palette._hue_gap(Ha, Ht) < 6, where  # lightness-only move (gamut may trim chroma)
        assert palette.cvd_delta(r["accent"], r["brand"]) >= 10, where
        assert palette.delta_e2000(r["accent"], r["brand"]) >= 20, where
        for k in ("caption", "cta", "highlight"):
            assert lab[k] in (r["text"], r["background"], "#FFFFFF", "#000000"), where
        assert ct(r["text"], r["background"]) >= c["text_on_background"] - 0.01, where


def test_teal_accent_role_stays_owner_orange():
    p = palette.proposals("#008754")[2]
    light = p["roles"]["light"]
    assert palette.delta_e2000(light["accent"], "#F18044") <= 10
    assert palette.contrast(p["labels"]["light"]["accent_text"], light["background"]) >= 3.0
    mono = palette.proposals("#008754")[0]["roles"]["light"]["accent"]
    assert palette.hex_to_oklch(mono)[0] > 0.75  # monochrome light accent stays a light tint


@pytest.mark.parametrize("h", FIXTURES)
def test_all_proposals_pass_checks(h):
    for p in palette.proposals(h):
        _verify(p)


def test_random_brands_pass_per_theme():
    rnd = random.Random(2026)
    brands = FIXTURES + ["#" + "".join(f"{rnd.randrange(256):02X}" for _ in range(3)) for _ in range(300)]
    for h in brands:
        for p in palette.proposals(h):
            _verify(p)


def test_cvd_uses_theme_brand():
    # regression: the light theme moves a yellow brand darker; the accent must clear that colour, not the input
    for h in ("#FFD400", "#7FC102"):
        for p in palette.proposals(h):
            for t in ("light", "dark"):
                r = p["roles"][t]
                assert palette.cvd_delta(r["accent"], r["brand"]) >= 10, (h, p["kind"], t)
            assert p["checks"]["accent_vs_brand_cvd"] == pytest.approx(
                min(palette.cvd_delta(p["roles"][t]["accent"], p["roles"][t]["brand"]) for t in ("light", "dark")),
                abs=0.01)


def test_one_accent_flags_hue_drift():
    p = palette.proposals("#008754")[2]
    r = dict(p["roles"]["light"])
    assert palette._one_accent(r, palette.hex_to_oklch("#008754")[2], 0.128)
    r["tint"] = "#D04080"  # a second loud hue outside accent/highlight/cta
    assert not palette._one_accent(r, palette.hex_to_oklch("#008754")[2], 0.128)


def test_cli_prints_and_json(home):
    r = run_cli("palette.py", "#008754")
    assert r.returncode == 0, r.stderr
    for kind in ("monochrome", "analogous", "accent"):
        assert kind in r.stdout
    assert "caption_pill" in r.stdout and "PASS" in r.stdout
    r = run_cli("palette.py", "008754", "--json")
    assert r.returncode == 0, r.stderr
    assert [p["kind"] for p in json.loads(r.stdout)] == ["monochrome", "analogous", "accent"]
    r = run_cli("palette.py", "rgb(0,0,0)")
    assert r.returncode == 1 and "hex colour like #008754" in r.stderr and "Traceback" not in r.stderr


def _profile(home, slug):
    return json.loads((home / "clients" / slug / "client.json").read_text(encoding="utf-8"))


def test_save_to_client(home):
    assert run_cli("clients.py", "add", "--name", "Teal Co", "--color", "#008754").returncode == 0
    r = run_cli("palette.py", "#008754", "--save", "Teal Co", "--pick", "accent")
    assert r.returncode == 0, r.stderr
    pal = _profile(home, "teal-co")["palette"]
    assert pal["kind"] == "accent" and pal["source_hex"] == "#008754"
    assert pal["picked"] and set(pal["roles"]["light"]) == ROLE_KEYS


def test_save_errors(home):
    r = run_cli("palette.py", "#008754", "--save", "ghost", "--pick", "accent")
    assert r.returncode == 1 and "no client" in r.stderr
    assert run_cli("clients.py", "add", "--name", "Teal Co").returncode == 0
    r = run_cli("palette.py", "#008754", "--save", "teal-co")
    assert r.returncode == 1 and "--pick" in r.stderr
    assert _profile(home, "teal-co")["palette"] is None


def test_clients_palette_command(home):
    assert run_cli("clients.py", "add", "--name", "Teal Co", "--color", "#008754").returncode == 0
    r = run_cli("clients.py", "palette", "teal-co")
    assert r.returncode == 0, r.stderr
    assert "accent" in r.stdout and _profile(home, "teal-co")["palette"] is None  # show only
    r = run_cli("clients.py", "palette", "teal-co", "--pick", "monochrome")
    assert r.returncode == 0, r.stderr
    pal = _profile(home, "teal-co")["palette"]
    assert pal["kind"] == "monochrome" and pal["source_hex"] == "#008754"
    assert run_cli("clients.py", "add", "--name", "No Colour").returncode == 0
    r = run_cli("clients.py", "palette", "no-colour")
    assert r.returncode == 1 and "brand colour" in r.stderr


def test_pass_uses_raw_values_not_rounded(monkeypatch):
    p = palette.proposals("#008754")[2]
    L, C, H = palette.hex_to_oklch(p["brand"])
    assert palette._check(p, H, C)["pass"] is True
    light = p["roles"]["light"]
    real = palette.contrast

    def fake(a, b):
        if {a, b} == {light["text"], light["background"]}:
            return 4.496  # rounds to 4.5 but misses the bar
        return real(a, b)

    monkeypatch.setattr(palette, "contrast", fake)
    c = palette._check(p, H, C)
    assert c["text_on_background"] == 4.5 and c["pass"] is False


def test_brand_shape_bar_in_pass(monkeypatch):
    p = palette.proposals("#008754")[2]
    L, C, H = palette.hex_to_oklch(p["brand"])
    assert palette._check(p, H, C)["brand_on_background"] >= 3.0
    p["roles"]["light"]["brand"] = "#E8F0EA"  # a failed nudge: brand nearly invisible on the background
    c = palette._check(p, H, C)
    assert c["brand_on_background"] < 3.0 and c["pass"] is False
    others = {k: bar for k, bar in palette.CHECK_BARS.items() if k != "brand_on_background"}
    assert c["one_accent"] and all(c[k] >= bar for k, bar in others.items())  # only the brand bar fails


def test_table_columns_align():
    text = palette.format_proposals(palette.proposals("#008754")[:1])
    rows = [ln for ln in text.splitlines() if ln.startswith("   ") and not ln.startswith("   checks")]
    assert any("accent_text label" in ln for ln in rows)
    assert len({ln.index("#") for ln in rows if "#" in ln}) == 1


def test_accent_candidates_from_footage():
    import numpy as np
    frames = np.zeros((4, 20, 20, 3), dtype=np.uint8)
    frames[:, :, :] = (120, 120, 120)          # grey wall: never a candidate
    frames[:, :8, :8] = (235, 170, 40)         # a warm lamp
    frames[:, 12:, 12:] = (30, 70, 200)        # a blue shirt
    c = palette.accent_candidates(frames, n=5)
    hexes = [x["hex"] for x in c]
    assert len(c) == 2 and all(x["C"] >= 0.05 for x in c)
    assert not any(palette.delta_e2000(h, "#787878") < 12 for h in hexes)


def test_from_video_cli(tmp_path):
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        import pytest
        pytest.skip("ffmpeg")
    v = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=10:d=1",
                    "-pix_fmt", "yuv420p", str(v)], check=True)
    r = run_cli("palette.py", "--from-video", v, "--json")
    assert r.returncode == 0, r.stderr
    import json
    assert json.loads(r.stdout)["candidates"]
    assert run_cli("palette.py", "--from-video", tmp_path / "nope.mp4").returncode == 2
