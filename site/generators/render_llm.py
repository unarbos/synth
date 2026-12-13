#!/usr/bin/env python3
"""Render llm.txt as a styled HTML page that matches the Synth homepage chrome.

Standalone (stdlib only) so the validator VM can regenerate /llm whenever
/var/www/sn50/llm.txt is rewritten. Does not modify llm.txt.

  python3 tools/render_llm.py --src llm.txt --out www/llm.html --site-root www
"""
from __future__ import annotations

import argparse
import hashlib
import html
import os
import re
import sys
import tempfile

LEAK = re.compile(
    r"Cost[a] Rica|\bCR time\b|America/Cost[a]_Rica|"
    r"\b127\.0\.0\.1\b|\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b|"
    r"\b192\.168\.\d{1,3}\.\d{1,3}\b|\b172\.(1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}\b|"
    r"\bsn50[v]\b|/var/www|/srv/sn50|computeinstance",
    re.I,
)
META_RE = re.compile(r"^([a-z][a-z0-9_]*):\s+(.*)$")
HEAD_RE = re.compile(r"^(#{1,3})\s+(.*)$")
UL_RE = re.compile(r"^(\s*)- (.*)$")
OL_RE = re.compile(r"^(\s*)(\d+)\. (.*)$")
FENCE_RE = re.compile(r"^```([\w+-]*)\s*$")
URL_RE = re.compile(r"(https://[^\s<>\")]+)")
CODE_SPLIT = re.compile(r"(`+[^`]+`+)")


def sha8(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:8]


def asset_ver(root: str, rel: str) -> str:
    p = os.path.join(root, rel)
    with open(p, "rb") as f:
        return sha8(f.read())


def slugify(text: str, used: dict[str, int]) -> str:
    s = text.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-") or "section"
    n = used.get(s, 0) + 1
    used[s] = n
    return s if n == 1 else f"{s}-{n}"


def inline(text: str) -> str:
    """Escape, then wrap inline code and autolink bare https URLs outside code."""
    parts = CODE_SPLIT.split(text)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1 and part.startswith("`") and part.endswith("`"):
            inner = part.strip("`")
            out.append(f"<code>{html.escape(inner)}</code>")
            continue
        esc = html.escape(part)

        def link(m: re.Match[str]) -> str:
            url = m.group(1).rstrip(").,;:!?")
            trail = m.group(1)[len(url):]
            return f'<a href="{html.escape(url, quote=True)}">{html.escape(url)}</a>{html.escape(trail) if False else trail}'

        # trail is already escaped as part of esc; split carefully
        pieces, last = [], 0
        for m in URL_RE.finditer(part):
            pieces.append(html.escape(part[last:m.start()]))
            raw = m.group(1)
            # trim trailing punctuation that is usually not part of the URL
            url, trail = raw, ""
            while url and url[-1] in ".,;:!?":
                trail = url[-1] + trail
                url = url[:-1]
            # a closing paren is trailing when it has no matching open in the url
            if url.endswith(")") and url.count("(") < url.count(")"):
                trail = ")" + trail
                url = url[:-1]
            pieces.append(f'<a href="{html.escape(url, quote=True)}">{html.escape(url)}</a>{html.escape(trail)}')
            last = m.end()
        pieces.append(html.escape(part[last:]))
        out.append("".join(pieces))
    return "".join(out)


def split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def is_sep_row(line: str) -> bool:
    cells = split_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "") or "") or re.fullmatch(r":?-{3,}:?", c) for c in cells) and all("-" in c for c in cells)


def heading(level: int, text: str, used: dict[str, int]) -> str:
    plain = text.strip()
    hid = slugify(plain, used)
    body = inline(plain)
    return (
        f'<h{level} id="{html.escape(hid, quote=True)}">{body}'
        f'<a class="anchor" href="#{html.escape(hid, quote=True)}" aria-label="Link to this section">#</a>'
        f"</h{level}>"
    )


def render_table(rows: list[str]) -> str:
    if not rows:
        return ""
    bodies = [r for r in rows if not is_sep_row(r)]
    if not bodies:
        return ""
    head = split_row(bodies[0])
    out = ['<div class="docTableWrap" tabindex="0"><table>', "<thead><tr>"]
    for c in head:
        out.append(f"<th>{inline(c)}</th>")
    out.append("</tr></thead><tbody>")
    for r in bodies[1:]:
        out.append("<tr>")
        cells = split_row(r)
        # pad / trim to header width
        while len(cells) < len(head):
            cells.append("")
        for c in cells[: len(head)]:
            out.append(f"<td>{inline(c)}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def render_meta(lines: list[str]) -> str:
    out = ['<ul class="docMeta">']
    for line in lines:
        m = META_RE.match(line)
        if not m:
            continue
        out.append(f"<li><b>{html.escape(m.group(1))}</b> {inline(m.group(2))}</li>")
    out.append("</ul>")
    return "".join(out)


def list_item_lines(lines: list[str], start: int, indent: int) -> tuple[list[str], int]:
    """Collect a single list item's body lines (continuations + nested) and the next index."""
    first = lines[start]
    body = [first[indent:]]  # includes the "- " or "1. " marker? we'll strip outside
    i = start + 1
    while i < len(lines):
        raw = lines[i]
        if raw.strip() == "":
            # blank inside a list ends the item unless the next line is more-indented continuation
            if i + 1 < len(lines) and len(lines[i + 1]) - len(lines[i + 1].lstrip(" ")) > indent:
                body.append("")
                i += 1
                continue
            break
        lead = len(raw) - len(raw.lstrip(" "))
        if lead < indent:
            break
        if lead == indent and (UL_RE.match(raw) or OL_RE.match(raw) or HEAD_RE.match(raw) or FENCE_RE.match(raw) or raw.lstrip().startswith("|")):
            break
        body.append(raw[indent:] if lead >= indent else raw)
        i += 1
    return body, i


def render_list(lines: list[str], start: int, kind: str, indent: int) -> tuple[str, int]:
    tag = "ul" if kind == "ul" else "ol"
    parts = [f"<{tag}>"]
    i = start
    while i < len(lines):
        raw = lines[i]
        if raw.strip() == "":
            break
        lead = len(raw) - len(raw.lstrip(" "))
        if lead < indent:
            break
        um, om = UL_RE.match(raw), OL_RE.match(raw)
        if lead == indent and kind == "ul" and um:
            marker_len = len(um.group(1)) + 2  # spaces + "- "
            item_first = um.group(2)
        elif lead == indent and kind == "ol" and om:
            marker_len = len(om.group(1)) + len(om.group(2)) + 2
            item_first = om.group(3)
        elif lead > indent and (um or om):
            # nested list starting without an open item — shouldn't happen often
            nested_kind = "ul" if um else "ol"
            html_l, i = render_list(lines, i, nested_kind, lead)
            parts.append(html_l)
            continue
        else:
            break
        # gather continuations
        chunks = [item_first]
        j = i + 1
        nested_html = ""
        while j < len(lines):
            nxt = lines[j]
            if nxt.strip() == "":
                if j + 1 < len(lines) and (len(lines[j + 1]) - len(lines[j + 1].lstrip(" "))) > indent:
                    j += 1
                    continue
                break
            nlead = len(nxt) - len(nxt.lstrip(" "))
            if nlead < indent:
                break
            num, nol = UL_RE.match(nxt), OL_RE.match(nxt)
            if nlead > indent and (num or nol):
                nested_kind = "ul" if num else "ol"
                nested_html, j = render_list(lines, j, nested_kind, nlead)
                continue
            if nlead == indent and (num or nol or HEAD_RE.match(nxt) or FENCE_RE.match(nxt)):
                break
            # continuation of this item
            chunks.append(nxt.strip())
            j += 1
        text = " ".join(c.strip() for c in chunks if c is not None)
        parts.append(f"<li>{inline(text)}{nested_html}</li>")
        i = j
    parts.append(f"</{tag}>")
    return "".join(parts), i


def render_body(src: str) -> tuple[str, dict[str, str]]:
    lines = src.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    # drop a single trailing empty from final newline
    if lines and lines[-1] == "":
        lines.pop()
    used: dict[str, int] = {}
    info: dict[str, str] = {}
    out: list[str] = []
    i = 0
    first_heading = True
    while i < len(lines):
        line = lines[i]
        if line.strip() == "":
            i += 1
            continue
        fm = FENCE_RE.match(line)
        if fm:
            lang = fm.group(1)
            i += 1
            buf = []
            while i < len(lines) and not FENCE_RE.match(lines[i]):
                buf.append(lines[i])
                i += 1
            if i < len(lines):
                i += 1  # closing fence
            cls = f' class="language-{html.escape(lang, quote=True)}"' if lang else ""
            out.append(f"<pre><code{cls}>{html.escape(chr(10).join(buf))}\n</code></pre>")
            continue
        hm = HEAD_RE.match(line)
        if hm:
            level = len(hm.group(1))
            text = hm.group(2).strip()
            out.append(heading(level, text, used))
            if level == 1 and "title" not in info:
                info["title"] = text
            i += 1
            # YAML-like meta block immediately after the document H1
            if first_heading and level == 1:
                first_heading = False
                # one optional blank line, then the key: value header
                j = i
                if j < len(lines) and lines[j].strip() == "":
                    j += 1
                meta = []
                while j < len(lines) and META_RE.match(lines[j]):
                    meta.append(lines[j])
                    m = META_RE.match(lines[j])
                    if m:
                        info[m.group(1)] = m.group(2)
                    j += 1
                if meta:
                    out.append(render_meta(meta))
                    i = j
            else:
                first_heading = False
            continue
        if line.lstrip().startswith("|") and "|" in line:
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append(lines[i])
                i += 1
            out.append(render_table(rows))
            continue
        um, om = UL_RE.match(line), OL_RE.match(line)
        if um:
            html_l, i = render_list(lines, i, "ul", len(um.group(1)))
            out.append(html_l)
            continue
        if om:
            html_l, i = render_list(lines, i, "ol", len(om.group(1)))
            out.append(html_l)
            continue
        # paragraph: gather wrapped lines that are not a new block
        buf = [line]
        i += 1
        while i < len(lines):
            nxt = lines[i]
            if nxt.strip() == "":
                break
            if HEAD_RE.match(nxt) or FENCE_RE.match(nxt) or UL_RE.match(nxt) or OL_RE.match(nxt) or nxt.lstrip().startswith("|"):
                break
            buf.append(nxt.strip())
            i += 1
        out.append(f"<p>{inline(' '.join(s.strip() for s in buf))}</p>")
    return "\n".join(out), info


def chrome(body: str, info: dict[str, str], vers: dict[str, str]) -> str:
    v = vers
    wordmark = (
        f'<img class="wordmark" src="/site/synth-logo.svg?v={v["logo"]}" '
        f'alt="Synth" width="116" height="22">'
    )
    title = info.get("title") or "SN50 (Synth) llm.txt"
    page_title = "Synth · llm.txt"
    desc = (
        "The canonical rules document for Synth, Bittensor subnet 50. "
        "Plain-text original at /llm.txt."
    )
    version = info.get("version", "")
    generated = info.get("generated_utc", "")
    stamp_bits = []
    if version:
        stamp_bits.append(f"llm.txt version {html.escape(version)}")
    if generated:
        stamp_bits.append(html.escape(generated))
    stamp = "<br>".join(stamp_bits) if stamp_bits else "Bittensor subnet 50"
    nav = f"""<div class="links"><a href="/#about">About</a><a href="/#live">Live</a><a href="/#miners">Miners</a><a href="/#dashboard">Dashboard</a></div>
<div class="links external"><a href="/llm" aria-current="page">llm.txt</a></div>
<div class="action"><a class="pillbtn" href="/#miners">Start mining</a></div>"""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(page_title)}</title><meta name="description" content="{html.escape(desc)}">
<meta name="color-scheme" content="dark"><meta name="theme-color" content="#181818">
<meta http-equiv="Content-Security-Policy" content="default-src 'self'; connect-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; font-src 'self'; base-uri 'self'; form-action 'none'">
<link rel="canonical" href="https://synth.arbos.life/llm">
<link rel="alternate" type="text/plain" href="https://synth.arbos.life/llm.txt" title="llm.txt (plain text)">
<link rel="icon" href="/favicon.svg?v={v['fav']}" type="image/svg+xml"><link rel="icon" href="/favicon.png?v={v['fav']}" type="image/png" sizes="32x32"><link rel="icon" href="/favicon.ico?v={v['fav']}" sizes="32x32"><link rel="apple-touch-icon" href="/apple-touch-icon.png?v={v['touch']}" sizes="256x256">
<link rel="preload" href="/site/fonts/serif-regular.woff2" as="font" type="font/woff2" crossorigin><link rel="preload" href="/site/fonts/sans.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="/site/style.css?v={v['css']}"></head>
<body class="llmPage"><div class="shell"><div class="frame">
<header class="header"><a class="brand" href="/" aria-label="Synth home">{wordmark}</a>
<button type="button" class="toggle" aria-label="Open menu" aria-expanded="false" aria-controls="nav"><span aria-hidden="true"></span><span aria-hidden="true"></span></button>
<nav class="navigation" id="nav" aria-label="Main navigation">{nav}</nav></header>
<main class="main" id="main-content">
<div class="docBar"><p class="docBarLead">Canonical rules, rendered from the live <a href="/llm.txt">llm.txt</a>.</p>
<div class="docActions"><a class="rawLink" href="/llm.txt">Raw text</a>
<button type="button" class="copyDoc" data-copy-url="/llm.txt">Copy</button></div></div>
<article class="doc">
{body}
</article>
</main></div>
<footer class="footer"><div class="footerInner"><div class="footerBrand"><a class="brand" href="/" aria-label="Synth home">{wordmark}</a></div>
<nav class="footerLinks" aria-label="Footer"><div class="footerColumn"><span class="footerLabel">Site</span><div class="footerList"><a href="/#about">About</a><a href="/#live">Live</a><a href="/#miners">Miners</a><a href="/#dashboard">Dashboard</a></div></div>
<div class="footerColumn"><span class="footerLabel">Data</span><div class="footerList"><a href="/llm.txt">llm.txt</a><a href="/skill/skill.json">skill.json</a><a href="/paper/equity.json">equity.json</a><a href="/data/dashboard.json">dashboard.json</a></div></div></nav>
<p class="footerCopyright"><span>Bittensor subnet 50</span><br>{stamp}</p></div></footer></div>
<script src="/site/home.js?v={v['home']}" defer></script></body></html>
"""


def versions_from(site_root: str, src_dir: str | None, explicit: dict[str, str]) -> dict[str, str]:
    v = dict(explicit)
    # Prefer already-built www/ assets; fall back to src/.
    def pick(key: str, *rels: str) -> None:
        if v.get(key):
            return
        for rel in rels:
            for root in (site_root, src_dir or ""):
                if root and os.path.isfile(os.path.join(root, rel)):
                    v[key] = asset_ver(root, rel)
                    return

    pick("logo", "site/synth-logo.svg", "src/brand/synth-logo.svg", "brand/synth-logo.svg")
    pick("fav", "favicon.png", "src/brand/favicon.png", "brand/favicon.png")
    pick("touch", "apple-touch-icon.png", "src/brand/apple-touch-icon.png", "brand/apple-touch-icon.png")
    pick("home", "site/home.js", "src/home.js", "home.js")
    if not v.get("css"):
        # style.css in site root, or concatenate src styles
        for rel in ("site/style.css", "style.css"):
            if site_root and os.path.isfile(os.path.join(site_root, rel)):
                v["css"] = asset_ver(site_root, rel)
                break
        if not v.get("css") and src_dir:
            a = os.path.join(src_dir, "style.base.css")
            b = os.path.join(src_dir, "style.extra.css")
            if os.path.isfile(a) and os.path.isfile(b):
                v["css"] = sha8(open(a, "rb").read() + open(b, "rb").read())
    missing = [k for k in ("logo", "fav", "touch", "home", "css") if not v.get(k)]
    if missing:
        raise SystemExit(f"could not hash assets: {missing} (pass --site-root or explicit versions)")
    return v


def atomic_write(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".llm-", suffix=".tmp", dir=os.path.dirname(os.path.abspath(path)) or ".")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def assert_clean(html_out: str, src: str) -> None:
    # Flag leaks that are not already in the source document (we never add them).
    for m in LEAK.finditer(html_out):
        if m.group(0) not in src:
            raise SystemExit(f"refusing to write: leak {m.group(0)!r} in generated HTML")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="path to llm.txt (read-only)")
    ap.add_argument("--out", required=True, help="path to write llm.html")
    ap.add_argument("--site-root", default="", help="built site dir (www/ or /var/www/sn50-site) for asset hashes")
    ap.add_argument("--src-dir", default="", help="optional src/ dir for hashing unbuilt assets")
    ap.add_argument("--css-ver", default="")
    ap.add_argument("--logo-ver", default="")
    ap.add_argument("--fav-ver", default="")
    ap.add_argument("--touch-ver", default="")
    ap.add_argument("--home-ver", default="")
    ap.add_argument("--stdout", action="store_true", help="print HTML instead of writing --out")
    args = ap.parse_args(argv)

    src = open(args.src, "r", encoding="utf-8").read()
    if not src.strip():
        raise SystemExit("llm.txt is empty")
    body, info = render_body(src)
    vers = versions_from(
        args.site_root,
        args.src_dir or None,
        {
            "css": args.css_ver,
            "logo": args.logo_ver,
            "fav": args.fav_ver,
            "touch": args.touch_ver,
            "home": args.home_ver,
        },
    )
    page = chrome(body, info, vers)
    assert_clean(page, src)
    data = page.encode("utf-8")
    if args.stdout:
        sys.stdout.buffer.write(data)
    else:
        atomic_write(args.out, data)
        print(
            f"wrote {args.out} {len(data)} bytes from {args.src} "
            f"({len(src)} bytes, version {info.get('version', '?')}, "
            f"generated_utc {info.get('generated_utc', '?')})",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
