"""Inline docs/data.json into docs/index.html (served by GitHub Pages)."""
import pathlib
docs = pathlib.Path(__file__).resolve().parent.parent / "docs"
html = (docs / "template.html").read_text(encoding="utf-8")
(docs / "index.html").write_text(html.replace("__DATA__", (docs / "data.json").read_text().replace("</", "<\\/")), encoding="utf-8")
