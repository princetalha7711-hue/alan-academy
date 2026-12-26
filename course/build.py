import re, html, json, sys, os
sys.path.insert(0, 'shared')

def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", lambda m: "<code>" + m[1].replace("*", "&#42;") + "</code>", t)   # a * inside code is never bold or italic
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?!\w)", r"<i>\1</i>", t)
    return t

def md(block):
    out, lines, i = [], block.split("\n"), 0
    while i < len(lines):
        l = lines[i]
        if l.startswith("```"):
            lang = l[3:].strip(); j = i + 1; code = []
            while not lines[j].startswith("```"): code.append(lines[j]); j += 1
            src = html.escape("\n".join(code))
            if lang == "python":
                rows = len(code) + 1   # room for a sideways scrollbar on long lines
                out.append(f'<div class="ex"><div class="exbar"><span>Python · you can edit this</span><span class="exb"><button class="reset2" hidden>Undo my changes</button><button class="run">Run</button></span></div><textarea class="code" rows="{rows}" spellcheck="false" autocapitalize="off" aria-label="Example code you can edit and run">{src}</textarea><pre class="out" hidden></pre></div>')
            elif lang.startswith("figure"):
                import base64, io as _io, matplotlib
                matplotlib.use("Agg"); import matplotlib.pyplot as plt
                plt.close("all"); plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
                exec("import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\n" + "\n".join(code), {})
                buf = _io.BytesIO(); plt.gcf().savefig(buf, format="png", bbox_inches="tight"); plt.close("all")
                cap = inline(lang[6:].strip())
                out.append(f'<figure class="fig"><img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}" alt="{html.escape(lang[6:].strip())}"><figcaption>{cap}</figcaption></figure>')
            elif lang.startswith("anim"):
                import animlib
                data = html.escape(animlib.build(lang[4:].strip(), "\n".join(code)), quote=True)
                out.append(f'<figure class="anim" data-a="{data}"></figure>')
            elif lang == "python norun":
                out.append(f'<div class="ex plainex"><div class="exbar"><span>Not code to run: just showing the idea</span></div><pre class="code">{src}</pre></div>')
            else: out.append(f'<pre class="code plain">{src}</pre>')
            i = j + 1; continue
        if l.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"): rows.append(lines[i]); i += 1
            cells = [[c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))] for r in rows if not re.match(r"^\|[-| ]+\|$", r)]  # \| is a literal pipe
            h = "".join(f"<th>{inline(c)}</th>" for c in cells[0]); b = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in cells[1:])
            out.append(f'<div class="tbl"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'); continue
        if re.match(r"^(- |\d+\. )", l):
            tag = "ol" if l[0].isdigit() else "ul"; items = []
            while i < len(lines) and re.match(r"^(- |\d+\. )", lines[i]): items.append(re.sub(r"^(- |\d+\. )", "", lines[i])); i += 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>"); continue
        if l.startswith("?check |"):
            p = [x.strip() for x in l.split("|")][1:]
            q, opts, ans, why = p[0], p[1:5], int(p[5]), p[6]
            data = html.escape(json.dumps({"q": q, "o": opts, "a": ans, "why": why}), quote=True)
            out.append(f'<div class="quiz" data-q="{data}"></div>'); i += 1; continue
        if l.startswith("!def "):
            term, txt = [x.strip() for x in l[5:].split("|", 1)]
            out.append(f'<div class="def"><div class="dl">Definition</div><div class="dt">{inline(term)}</div><div class="dd">{inline(txt)}</div></div>'); i += 1; continue
        if l.startswith("exam |"):
            out.append('<div class="exam"></div>'); i += 1; continue
        if l.startswith("project |"):
            out.append('<div class="project"></div>'); i += 1; continue
        if l.startswith("drill |"):
            out.append(f'<div class="drill" data-drill="{l.split("|")[1].strip()}"></div>'); i += 1; continue
        if l.strip():
            para = []
            while i < len(lines) and lines[i].strip() and not re.match(r"^(```|\||- |\d+\. |\?check|drill \||project \||exam \||!def |---$)", lines[i]): para.append(lines[i]); i += 1
            out.append(f"<p>{inline(' '.join(para))}</p>"); continue
        i += 1
    return "\n".join(out)

def sections(path, paged=True, subs=()):
    s = re.sub(r"<!--.*?-->", "", open(path).read()); res = []
    for part in re.split(r"^=== ", s, flags=re.M)[1:]:
        head, body = part.split("\n", 1); sid, title = [x.strip() for x in head.split("|")]
        raw = [p for p in re.split(r"^---$", body, flags=re.M) if p.strip()] if paged else [body]
        merged = []
        for p in raw:   # join very short parts to the part before them
            words = len(re.sub(r"```.*?```", "", p, flags=re.S).split())
            if merged and words < 45 and not re.search(r"^(drill|project|exam) \|", p, flags=re.M) and not re.search(r"^(drill|project|exam) \|", merged[-1], flags=re.M):
                merged[-1] += "\n" + p
            else: merged.append(p)
        pages = [md(p) for p in merged]
        if sid in subs: pages.append(f'<div class="subtest" data-sub="{sid}"></div>')
        res.append((sid, title, pages))
    return res


COURSES = json.load(open("courses.json"))
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
os.makedirs(OUT, exist_ok=True)
qlib = open("shared/qlib.py").read().split('if __name__ == "__main__":')[0]
tpl0 = open("shared/page.html").read().replace('<script src="lesson.js"></script>', '<script src="pf-lesson.js"></script>')
open(f"{OUT}/pf-lesson.js", "w").write(open("shared/lesson.js").read())
for cid, C in COURSES.items():
    allL = [l for lv in C["levels"] for l in lv["lessons"]]
    built = [s for _, _, s in allL if os.path.exists(f"lessons/{s}/meta.json")]
    plan = sections(C["plan"], False) if os.path.exists(C["plan"]) else []
    planb = "".join(f'<section><h2>{html.escape(t)}</h2>{pages[0]}</section>' for sid, t, pages in plan)
    def road(cur):
        out = '<h2 style="margin:0 0 12px">Roadmap</h2><div class="road">'
        for lv in C["levels"]:
            out += f'<div class="lv"><h3>{html.escape(lv["name"])}</h3><p>{html.escape(lv["about"])}</p>'
            for n, t, s in lv["lessons"]:
                if s in built: out += f'<a href="{s}.html" data-slug="{s}" class="{"cur" if s == cur else ""}"><span class="n">{n}</span>{html.escape(t)}</a>'
                else: out += f'<span class="rs"><span class="n">{n}</span>{html.escape(t)}<small>being written</small></span>'
            out += '</div>'
        return out + '</div>'
    for slug in built:
        d = f"lessons/{slug}"; m = json.load(open(f"{d}/meta.json")); m["course"] = cid; m["num"] = next(n for n, _, s2 in allL if s2 == slug)
        lesson = sections(f"{d}/content.md", True, m["subs"])
        ns = {}; exec(open(f"{d}/project.py").read().split("if __name__")[0], ns)
        py_src = qlib + "\n" + open(f"{d}/questions.py").read().split('if __name__ == "__main__":')[0]
        course = ""
        for n, t, s in allL:
            if s == slug: course += f'<button class="lsn cur" data-open=1 data-slug="{s}" aria-current="true" aria-label="Lesson {n}, {html.escape(t)}, in progress"><span class="ln">{n}</span><span>{html.escape(t)}</span></button>'
            elif s in built: course += f'<a class="lsn" href="{s}.html" data-slug="{s}" aria-label="Lesson {n}, {html.escape(t)}"><span class="ln">{n}</span><span>{html.escape(t)}</span></a>'
            else: course += f'<button class="lsn" data-locked=1 aria-label="Lesson {n}, {html.escape(t)}, being written"><span class="ln">{n}</span><span>{html.escape(t)}</span><small>Being written</small></button>'
        nav = "".join(f'<a href="#{sid}" data-sec="{sid}"><span class="tick"></span>{html.escape(t)}</a>' for sid, t, _ in lesson)
        body = "".join(f'<section id="{sid}" data-title="{html.escape(t)}" hidden><h2>{html.escape(t)}</h2>' + "".join(f'<div class="page" hidden>{p}</div>' for p in pages) + '</section>' for sid, t, pages in lesson)
        data = f'const PY_SRC={json.dumps(py_src)}, TESTS_PY={json.dumps(ns["PROJECT_TESTS"])}, STARTER={json.dumps(ns["STARTER"])}, SUBS={json.dumps(m["subs"])}, LMETA={json.dumps(m)};'
        out = (tpl0.replace("__NAV__", nav).replace("__BODY__", body).replace("__PLAN__", planb).replace("__ROADMAP__", road(slug)).replace("__COURSE__", course)
               .replace("__CNAME__", html.escape(C["name"])).replace("__CTOTAL__", str(len(allL))).replace("__CDESC__", html.escape(C["desc"]))
               .replace("__TITLE__", html.escape(m["title"])).replace("__NUM__", str(m["num"])).replace("__LEARN__", html.escape(m["learn"])).replace("__H1__", html.escape(m["h1"]))
               .replace('<script src="pf-lesson.js">', f'<script src="{slug}-data.js"></script><script src="pf-lesson.js">', 1))
        open(f"{OUT}/{slug}-data.js", "w").write(data)
        open(f"{OUT}/{slug}.html", "w").write(out); print(cid, slug, len(out))
