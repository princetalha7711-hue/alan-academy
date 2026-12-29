import re, html, json, sys, os
sys.path.insert(0, 'shared')

def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", lambda m: "<code>" + m[1].replace("*", "&#42;") + "</code>", t)   # a * inside code is never bold or italic
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?!\w)", r"<i>\1</i>", t)
    return re.sub(r"\[([^\]]+)\]\((https://[^\s)]+)\)", r'<a href="\2" target="_blank" rel="noopener">\1</a>', t)

BOX = {"key": "Key point", "formula": "Formula", "warn": "Common mistake", "real": "In the real world"}   # !key Title | text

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
                out.append(f'<div class="ex lab"><div class="bar-top"><span class="dots"><i></i><i></i><i></i></span>example.py<span style="margin-left:auto">Python in your browser · you can edit this</span></div><textarea class="editor code" rows="{rows}" spellcheck="false" autocapitalize="off" aria-label="Example code you can edit and run">{src}</textarea><div class="actions"><button class="btn amber sm run">Run</button><button class="btn sm ghost reset2" hidden>Undo my changes</button></div><pre class="out" hidden></pre></div>')
            elif lang.startswith("figure"):
                import base64, io as _io, matplotlib
                matplotlib.use("Agg"); import matplotlib.pyplot as plt
                plt.close("all"); plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
                exec("import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\n" + "\n".join(code), {})
                buf = _io.BytesIO(); plt.gcf().savefig(buf, format="png", bbox_inches="tight"); plt.close("all")
                cap = inline(lang[6:].strip())
                out.append(f'<figure class="figure"><img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}" alt="{html.escape(lang[6:].strip())}"><figcaption>{cap}</figcaption></figure>')
            elif lang.startswith("anim"):
                import animlib
                data = html.escape(animlib.build(lang[4:].strip(), "\n".join(code)), quote=True)
                out.append(f'<figure class="anim" data-a="{data}"></figure>')
            elif lang == "python norun":
                out.append(f'<div class="lab plainex"><div class="bar-top"><span class="dots"><i></i><i></i><i></i></span>Not code to run: just showing the idea</div><pre>{src}</pre></div>')
            else: out.append(f'<pre>{src}</pre>')
            i = j + 1; continue
        if l.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"): rows.append(lines[i]); i += 1
            cells = [[c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))] for r in rows if not re.match(r"^\|[-| ]+\|$", r)]  # \| is a literal pipe
            h = "".join(f"<th>{inline(c)}</th>" for c in cells[0]); b = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in cells[1:])
            out.append(f'<div class="tablewrap"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'); continue
        if re.match(r"^(- |\d+\. )", l):
            tag = "ol" if l[0].isdigit() else "ul"; items = []
            while i < len(lines) and re.match(r"^(- |\d+\. )", lines[i]): items.append(re.sub(r"^(- |\d+\. )", "", lines[i])); i += 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>"); continue
        if l.startswith("?check |"):
            p = [x.strip() for x in l.split("|")][1:]
            q, opts, ans, why = p[0], p[1:5], int(p[5]), p[6]
            data = html.escape(json.dumps({"q": q, "o": opts, "a": ans, "why": why}), quote=True)
            out.append(f'<div class="quiz check" data-q="{data}"></div>'); i += 1; continue
        if l.startswith(">"):   # a quoted text, such as a sample summary
            q = []
            while i < len(lines) and lines[i].startswith(">"): q.append(lines[i][1:].strip()); i += 1
            out.append("<blockquote>" + "".join(f"<p>{inline(p)}</p>" for p in "\n".join(q).split("\n\n") if p.strip()) + "</blockquote>"); continue
        if l.startswith("!def "):
            term, txt = [x.strip() for x in l[5:].split("|", 1)]
            out.append(f'<div class="callout term"><div class="eyebrow">Definition</div><b>{inline(term)}</b><p>{inline(txt)}</p></div>'); i += 1; continue
        b = re.match(r"!(key|formula|warn|real) ([^|]+)\|(.+)", l)
        if b:
            out.append(f'<div class="callout box-{b[1]}"><div class="eyebrow">{BOX[b[1]]}</div><b>{inline(b[2].strip())}</b><p>{inline(b[3].strip())}</p></div>'); i += 1; continue
        if l.startswith("?write |"):   # written exam practice: question, then a model answer to open
            q, a = [x.strip() for x in l[8:].split("|", 1)]
            out.append(f'<details class="written"><summary>{inline(q)}</summary><p>{inline(a)}</p></details>'); i += 1; continue
        if l.startswith("exam |"):
            out.append('<div class="exam"></div>'); i += 1; continue
        if l.startswith("project |"):
            out.append('<div class="project"></div>'); i += 1; continue
        if l.startswith("drill |"):
            out.append(f'<div class="drill" data-drill="{l.split("|")[1].strip()}"></div>'); i += 1; continue
        if l.strip():
            para = []
            while i < len(lines) and lines[i].strip() and not re.match(r"^(```|\||- |\d+\. |\?check|drill \||project \||exam \||!def |!key |!formula |!warn |!real |\?write|---$)", lines[i]): para.append(lines[i]); i += 1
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
page = open("shared/page.html").read()
open(f"{OUT}/pf-lesson.js", "w").write(open("shared/lesson.js").read())
index = {}   # preview/courses.json: what the app needs for the course page, search and the next-lesson button
for cid, C in COURSES.items():
    allL = [l for lv in C["levels"] for l in lv["lessons"]]
    built = [s for _, _, s in allL if all(os.path.exists(f"lessons/{s}/{f}") for f in ("meta.json", "questions.py", "project.py")) and not json.load(open(f"lessons/{s}/meta.json")).get("draft")]   # drafts are left out
    if not built: continue   # a new course appears on the site with its first finished lesson
    index[cid] = {"name": C["name"], "desc": C["desc"], "levels": [{"name": lv["name"], "about": lv["about"], "lessons": [[n, t, s, s in built] for n, t, s in lv["lessons"]]} for lv in C["levels"]]}
    for slug in built:
        d = f"lessons/{slug}"; m = json.load(open(f"{d}/meta.json")); m["course"] = cid; m["num"] = next(n for n, _, s2 in allL if s2 == slug)
        lesson = sections(f"{d}/content.md", True, m["subs"])
        ns = {}; exec(open(f"{d}/project.py").read().split("if __name__")[0], ns)
        py_src = qlib + "\n" + open(f"{d}/questions.py").read().split('if __name__ == "__main__":')[0]
        body = "".join(f'<section class="step prose" id="{sid}" data-title="{html.escape(t)}" hidden><h2><span class="sn">Part {i}</span>{html.escape(t)}</h2>' + "".join(f'<div class="page" hidden>{p}</div>' for p in pages) + '</section>' for i, (sid, t, pages) in enumerate(lesson, 1))
        data = f'const PY_SRC={json.dumps(py_src)}, TESTS_PY={json.dumps(ns["PROJECT_TESTS"])}, STARTER={json.dumps(ns["STARTER"])}, SUBS={json.dumps(m["subs"])}, LMETA={json.dumps(m)};'
        open(f"{OUT}/{slug}-data.js", "w").write(data)
        out = page.replace("__SLUG__", slug).replace("__TITLE__", html.escape(m["title"])).replace("__BODY__", body)
        open(f"{OUT}/{slug}.html", "w").write(out); print(cid, slug, len(out))
if os.path.exists("deep/release.json"):   # the Deep Learning course has its own source format, see shared/deep.py
    import deep; index["dl"] = deep.build(OUT)
json.dump(index, open(f"{OUT}/courses.json", "w"), ensure_ascii=False)
