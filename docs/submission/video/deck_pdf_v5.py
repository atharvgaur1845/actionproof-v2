"""Render the theory-first deck (docs/submission/deck_v5, deck.json order) to one 16:9 PDF.

Same page assembly as deck_pdf.py (slides concatenated, 1920x1080 pages, <aside> notes hidden), but driven by the
Chrome command line so it needs no Playwright. deck_pdf.py is unchanged and still renders the old deck.
    python docs/submission/video/deck_pdf_v5.py            # -> docs/submission/ActionProof_deck_v5.pdf
Also exports every inline <svg data-fig="name"> to deck_v5/figures/name.svg.
"""
import json, pathlib, re, subprocess, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parents[1]
D = ROOT / "deck_v5"
OUT = ROOT / "ActionProof_deck_v5.pdf"
FONT = ('<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700'
        '&family=JetBrains+Mono:wght@400;600&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400'
        '&display=swap" rel="stylesheet">')
CHROME = "google-chrome"


def main() -> None:
    deck = json.loads((D / "deck.json").read_text())
    css = (D / "deck.css").read_text()
    body = "".join((D / "slides" / f"{s}.html").read_text() for s in deck["order"])
    for m in re.finditer(r'<svg[^>]*data-fig="([^"]+)"[^>]*>.*?</svg>', body, flags=re.S):
        name, svg = m.group(1), m.group(0)
        if "xmlns=" not in svg:
            svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
        root = css[css.index(":root"):css.index("section {")]
        style = f"<style>{root} text{{font-family:Inter,Arial,sans-serif}}</style>"
        (D / "figures" / f"{name}.svg").write_text(svg.replace(">", ">" + style, 1))
    html = (f"<!DOCTYPE html><html><head><meta charset='utf-8'>{FONT}<style>{css}"
            "@page{size:1920px 1080px;margin:0} html,body{margin:0;padding:0} "
            "section{page-break-after:always;break-after:page} aside{display:none}</style></head><body>"
            + body + "</body></html>")
    with tempfile.TemporaryDirectory() as t:
        src = pathlib.Path(t) / "deck.html"
        src.write_text(html)
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=8000",
                        f"--print-to-pdf={OUT}", src.as_uri()], check=True, capture_output=True)
    print(OUT, len(deck["order"]))


if __name__ == "__main__":
    sys.exit(main())
