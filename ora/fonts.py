"""
Self-host the UI fonts. Google Fonts is reachable from Grant's machine but not
from the build container, so setup.bat runs this once (and boot re-runs it if
static/fonts/ is empty). Downloads the latin woff2 files for the weights the
design uses and writes static/fonts/fonts.css with @font-face rules.
Never fatal: without fonts the page falls back to Segoe UI / Consolas.
"""
from __future__ import annotations

import re
import sys

from . import config

FONT_DIR = config.ROOT / "static" / "fonts"
# A5 D4: Inter Tight and Plex Sans come as one variable file each (the stage word uses 300);
# Google answers a wght range with a single face whose font-weight is that range.
FAMILIES = [
    ("Inter Tight", "Inter+Tight:wght@100..900"),
    ("IBM Plex Sans", "IBM+Plex+Sans:wght@100..700"),
    ("IBM Plex Mono", "IBM+Plex+Mono:wght@400;500"),
]
# A modern UA makes the API answer with woff2 + unicode-range subsets.
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/128.0 Safari/537.36")
_FACE = re.compile(r"@font-face\s*\{(.*?)\}", re.S)
_URL = re.compile(r"url\((https://[^)]+\.woff2)\)")


def have_fonts() -> bool:
    return (FONT_DIR / "fonts.css").exists() and any(FONT_DIR.glob("*.woff2"))


def fetch(timeout: float = 20.0) -> bool:
    import httpx
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    css_out: list[str] = []
    ok_any = False
    with httpx.Client(headers={"User-Agent": UA}, timeout=timeout, follow_redirects=True) as c:
        for family, spec in FAMILIES:
            try:
                r = c.get(f"https://fonts.googleapis.com/css2?family={spec}&display=swap")
                r.raise_for_status()
            except Exception as exc:
                print(f"  fonts: {family}: {exc}")
                continue
            n = 0
            for m in _FACE.finditer(r.text):
                block = m.group(1)
                if "/* latin */" not in block and "U+0000-00FF" not in block:
                    continue        # latin subset only
                u = _URL.search(block)
                if not u:
                    continue
                weight = re.search(r"font-weight:\s*(\d+(?:\s+\d+)?)", block)
                w = " ".join(weight.group(1).split()) if weight else "400"
                tag = "var" if " " in w else w          # "100 900" → one variable file
                name = f"{family.lower().replace(' ', '-')}-{tag}.woff2"
                dest = FONT_DIR / name
                if not dest.exists():
                    try:
                        data = c.get(u.group(1)).content
                        dest.write_bytes(data)
                    except Exception as exc:
                        print(f"  fonts: {name}: {exc}")
                        continue
                css_out.append(
                    f"@font-face{{font-family:'{family}';font-style:normal;font-weight:{w};"
                    f"font-display:swap;src:url('/static/fonts/{name}') format('woff2');}}")
                n += 1
            if n:
                ok_any = True
                print(f"  fonts: {family}: {n} face(s)")
    if ok_any:
        (FONT_DIR / "fonts.css").write_text("\n".join(css_out) + "\n", encoding="utf-8")
    return ok_any


def main() -> int:
    if have_fonts() and "--force" not in sys.argv:
        print("  fonts: already present")
        return 0
    return 0 if fetch() else 1


if __name__ == "__main__":
    sys.exit(main())
