"""site_v5: displayed numbers come from the result files, links and assets resolve, P6 is shown only as invalid."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site_v5"
PAGES = sorted(SITE.glob("*.html"))


def _evidence() -> dict:
    txt = (SITE / "data/evidence.js").read_text()
    return json.loads(txt[txt.index("=") + 1:].strip().rstrip(";"))


def test_evidence_js_is_fresh_build_of_result_files():
    r = subprocess.run(["python3", str(SITE / "build_data.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_headline_numbers_match_the_claims():
    e = _evidence()
    t = e["th1"]
    assert (t["cells"], t["decided_k"], t["decided_n"], t["n_supported"], t["n_hyp"]) == (731, 721, 721, 5, 7)
    hs = {h["id"]: h for h in t["hypotheses"]}
    assert hs["H6"]["status"] == "not supported" and (hs["H6"]["k"], hs["H6"]["n"]) == (53, 75)
    assert hs["H7"]["status"] == "untestable"
    c = e["adc1"]
    assert round(c["warm"], 3) == 0.687 and all(round(v, 3) == 0.687 for v in c["grpo"]) and len(c["grpo"]) == 5
    assert round(sum(c["nostd"]) / 5, 3) == 0.807 and round(c["diff"], 3) == 0.120
    assert [round(x, 3) for x in c["ci95"]] == [0.088, 0.153] and round(c["p_holm"], 3) == 0.016
    a = e["adc2"]["arms"]
    assert a["grpo_c005"]["reads"] == 0 and a["grpo_c001"]["reads"] == 0 and round(a["grpo_c000"]["reads"], 2) == 2.72
    assert round(a["nostd_c005"]["reads"], 2) == 1.81 and round(a["nostd_c001"]["reads"], 2) == 2.63
    assert [round(x, 3) for x in e["adc2"]["d1"]] == [0.113, 0.077, 0.152]
    p = e["p4"]
    assert (round(p["h1"]["Dw"], 3), round(p["h1"]["Dwaug"], 3)) == (0.137, 0.741)
    assert (round(p["h2"]["Dw"], 3), round(p["h2"]["Dwaug"], 3)) == (0.268, 0.842)


def test_p6_corrected_result_matches_file():
    import json
    html = (SITE / "evidence.html").read_text()
    m = re.search(r'id="p6-status"[^>]*>(.*?)</p>', html, re.S)
    assert m and "first evaluation invalid (disclosed)" in m.group(1)
    for f in list(SITE.rglob("*.html")) + list(SITE.rglob("*.js")):
        assert "collapse" not in f.read_text().lower(), f
    h = json.loads((ROOT / "results/p6/p6_summary.json").read_text())["hypotheses"]
    for k in ("H1_surface_randomisation_improves_heldout_api", "H2_surface_randomised_rl_retains_api_transfer",
              "H3_surface_randomised_rl_retains_unseen_workflow", "H4_surface_randomised_rl_retains_canonical_performance"):
        assert f'{h[k]["estimate"]:+.3f}' in m.group(1), k
    assert set(_evidence()["p6"]) == {"status", "links"}


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs, self.ids = [], set()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.add(a["id"])
        for k in ("href", "src"):
            if a.get(k):
                self.refs.append(a[k])


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_internal_links_and_assets_exist(page):
    ids = {p.name: _parse(p).ids for p in PAGES}
    for ref in _parse(page).refs:
        if ref.startswith(("http://", "https://", "mailto:")):
            continue
        path, _, frag = ref.partition("#")
        target = page.name if not path else path
        assert (SITE / target).exists(), (page.name, ref)
        if frag:
            assert frag in ids[target], (page.name, ref)


def _parse(p: Path) -> _Links:
    x = _Links()
    x.feed(p.read_text())
    return x


def test_external_links_point_at_existing_repo_files():
    e = json.dumps(_evidence())
    hrefs = set(re.findall(r'https://github.com/atharvgaur1845/actionproof-v2/blob/submission-candidate/([^"#]+)', e))
    for p in PAGES:
        hrefs |= set(re.findall(r'https://github.com/atharvgaur1845/actionproof-v2/blob/submission-candidate/([^"#]+)',
                                p.read_text()))
    tracked = set(subprocess.run(["git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", "HEAD"], capture_output=True,
                                 text=True, check=True).stdout.split())
    missing = sorted(h for h in hrefs if h not in tracked)
    assert not missing, missing


CHROME = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")


@pytest.mark.skipif(CHROME is None, reason="no headless chrome")
def test_rendered_pages_show_the_numbers():
    def dom(name):
        return subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", "--virtual-time-budget=4000",
                               "--dump-dom", (SITE / name).as_uri()], capture_output=True, text=True, timeout=90).stdout
    ev = dom("evidence.html")
    for s in ("721/721", "53/75", "untestable", "+0.120", "[0.088, 0.153]", "0.016", "0.807", "+0.113",
              "[0.077, 0.152]", "2.72", "1.81", "2.63", "0.137", "0.741", "0.268", "0.842"):
        assert s in ev, s
    idx = dom("index.html")
    for s in ("-2.961", "-0.015", "+57.258", "R-C53EDF", "identical to"):
        assert s in idx, s
    lab = dom("lab.html")
    assert "-2.961" in lab and "Interactive theoretical illustration, not a trained-model evaluation." in lab
