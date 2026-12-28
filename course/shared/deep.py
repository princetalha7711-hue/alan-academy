"""Builds the Deep Learning course into the app's lesson pages. Called by build.py.
Source: course/deep/  (plan.json, sources/*.md, section-S/module-M/topic-T.md + JSON question banks + images). Needs: pip install markdown
A lesson becomes the same sections, boxes, code labs and tests as every other lesson. Its tests draw from fixed, checked question banks (BANKS)."""
import re, json, html, os, shutil, glob, markdown
SRC = "deep"
BOX = dict(definition="Definition", key="Key point", formula="Formula", example="Example", warning="Common mistake", realworld="In the real world")
CLS = dict(definition="term", key="box-key", formula="box-formula", example="box-example", warning="box-warn", realworld="box-real")
INTRO = "Questions are drawn from a checked bank, easy to hard. You do not see a question twice until you have seen them all."
md = lambda s: markdown.markdown(s, extensions=["tables", "fenced_code", "sane_lists"])
line = lambda s: re.sub(r"^<p>|</p>$", "", md(re.sub(r"^(\d+)\.", r"\1\\.", s.strip())))

def sources():
    rows = {}
    for f in sorted(glob.glob(f"{SRC}/sources/*.md")):
        for l in open(f, encoding="utf8"):
            m = re.match(r"\| (S\d+) \|", l)
            if m: rows[m[1]] = [c.strip() for c in re.split(r"(?<!\\)\|", l.strip().strip("|"))]
    return rows

def render(text, M, runnable=False, st=None):
    """markdown of the course -> the app's HTML"""
    st = st if st is not None else {"n": 0}; keep = []
    def hold(h): keep.append(h); return f"\n\nKEEP{len(keep) - 1}KEEP\n\n"
    def code(m):
        lang, src = m[1], m[2].rstrip("\n"); esc = html.escape(src)
        if lang == "python" and runnable:
            k = st["n"]; st["n"] += 1
            return hold(f'<div class="ex lab" data-k="{k}"{" data-err" if "# error" in src else ""}><div class="bar-top"><span class="dots"><i></i><i></i><i></i></span>example.py<span style="margin-left:auto">Python in your browser · you can edit this</span></div><textarea class="editor code" rows="{src.count(chr(10)) + 2}" spellcheck="false" autocapitalize="off" aria-label="Example code you can edit and run">{esc}</textarea><div class="actions"><button class="btn amber sm run">Run</button><button class="btn sm ghost reset2" hidden>Undo my changes</button></div><pre class="out" hidden></pre></div>')
        if lang == "python": return hold(f'<div class="lab plainex"><div class="bar-top"><span class="dots"><i></i><i></i><i></i></span>Python code to read, or to run on your own computer</div><pre>{esc}</pre></div>')
        return hold(f"<pre>{esc}</pre>")
    text = re.sub(r"^```(\w*)[^\n]*\n(.*?)^```[ \t]*$", code, text, flags=re.S | re.M)
    text = re.sub(r"^Output:\s*$", '<p class="muted small outlabel">Output</p>', text, flags=re.M)
    def box(m): return hold(f'<div class="callout {CLS[m[1]]}"><div class="eyebrow">{BOX[m[1]]}</div><b>{line(m[2])}</b>{md(m[3])}</div>')
    text = re.sub(r"^:::(\w+) ([^\n]*)\n(.*?)^:::[ \t]*$", box, text, flags=re.S | re.M); assert ":::" not in text, "a box was not drawn"
    text = re.sub(r"^!\[(.*?)\]\(images/(\S+?)\)\s*\n+\*(What to notice.*?)\*\s*$", lambda m: hold(f'<figure class="figure"><img src="/preview/dl/m{M}/{m[2]}" alt="{html.escape(m[1])}" loading="lazy"><figcaption>{line(m[3])}</figcaption></figure>'), text, flags=re.M | re.S)
    text = re.sub(r"!\[(.*?)\]\(images/(\S+?)\)", lambda m: f'<img src="/preview/dl/m{M}/{m[2]}" alt="{html.escape(m[1])}" loading="lazy">', text)
    h = md(text)
    for _ in range(4): h = re.sub(r"(?:<p>)?KEEP(\d+)KEEP(?:</p>)?", lambda m: keep[int(m[1])], h)
    assert "KEEP" not in h
    h = re.sub(r"(<table>.*?</table>)", r'<div class="tablewrap">\1</div>', h, flags=re.S)
    h = re.sub(r"<li>\s*(?:<p>)?((?:(?!<li>).)*?)(?:</p>)?\s*<p><strong>Model answer:?</strong>:?(.*?)</li>", r'<li class="wq"><details class="written"><summary>\1</summary><p>\2</details></li>', h, flags=re.S)
    h = re.sub(r"((?:\[S\d+\](?:,? (?:and )?)?)+)", lambda m: '<span class="src">' + m[1].strip() + "</span>" + (" " if m[1].endswith(" ") else ""), h)
    return re.sub(r'<a href="(https?://[^"]+)"', r'<a target="_blank" rel="noopener" href="\1"', re.sub(r"(?<![\"'>=/])(https://[^\s<)\]]+[^\s<)\].,;:])", r'<a href="\1">\1</a>', h))

def question(q, M):
    text = q["question"]; m = re.search(r"```python\n(.*?)```", text, re.S); code = m[1].rstrip() if m else ""
    if m: text = (text[:m.start()] + text[m.end():]).strip()
    o = q["options"]
    return dict(id=q["id"], k="code" if q["type"] == "code" else "mcq", d=q["difficulty"][0], q=text, code=code, o=o, a=o.index(q["answer"]), why=q["explanation"],
                w=[q["why_others_are_wrong"].get(x, "") for x in o], **({"img": f"/preview/dl/m{(re.search(r'module-(\d+)', q['image']) or [0, M])[1]}/{os.path.basename(q['image'])}"} if q.get("image") else {}))
def bank(path, M): return [question(q, M) for q in json.load(open(path, encoding="utf8"))]

def checks(qs):   # the review questions of a topic become quick checks, five on a page
    pages = [qs[i:i + 5] for i in range(0, len(qs), 5)]; out = []
    for p in pages:
        out.append("".join(f'<div class="quiz check" data-q="{html.escape(json.dumps({k: q[k] for k in ("q", "code", "o", "a", "why", "w")}), quote=True)}"></div>' for q in p))
    return out

def page(OUT, slug, title, secs, meta, banks, tpl):
    body = "".join(f'<section class="step prose" id="{i}" data-title="{html.escape(t)}" hidden><h2><span class="sn">Part {n}</span>{html.escape(t)}</h2>' + "".join(f'<div class="page" hidden>{p}</div>' for p in pages) + "</section>" for n, (i, t, pages) in enumerate(secs, 1))
    meta = dict(meta, slug=slug, title=title, course="dl", deep=1)
    open(f"{OUT}/{slug}-data.js", "w", encoding="utf8").write(f'const PY_SRC="", TESTS_PY="", STARTER="", SUBS={json.dumps(meta["subs"])}, LMETA={json.dumps(meta)};\nconst BANKS={json.dumps(banks, ensure_ascii=False)};')
    open(f"{OUT}/{slug}.html", "w", encoding="utf8").write(tpl.replace("__SLUG__", slug).replace("__TITLE__", html.escape(title)).replace("__BODY__", body))

def split(body, words=0):
    """### headings start a new page"""
    return [p for p in re.split(r"^(?=### )", re.sub(r"^\s*---\s*$", "", body, flags=re.M), flags=re.M) if p.strip()]

def topic(OUT, m, t, S, tpl):
    M, T = m["n"], t["n"]; d = f"{SRC}/section-{m['section']}/module-{M}/"; raw = open(f"{d}topic-{T}.md", encoding="utf8").read()
    prose = re.sub(r"^```.*?^```", lambda x: x[0].replace("\n## ", "\n\x02"), raw, flags=re.S | re.M)
    parts = [(a.strip(), b.replace("\x02", "## ")) for a, b in zip(*[iter(re.split(r"^## (.+)$", prose, flags=re.M)[1:])] * 2)]
    run = bool(t.get("has_code")) and not re.search(r"\b(import|from) torch", raw); st = {"n": 0}; secs = []
    for name, body in parts:
        if name == "Sources":
            used = sorted(set(re.findall(r"\[(S\d+)\]", raw)), key=lambda x: int(x[1:])); li = ""
            for s in used: r = S[s]; li += f'<li><b>{s}</b> {line(r[1])}. <a target="_blank" rel="noopener" href="{html.escape(r[2].strip("<>"))}">Open the source</a></li>'
            secs.append(("sources", "Sources", [f"<p>The marks such as [S1] in this lesson point to this list.</p><ul>{li}</ul>"])); continue
        note = '<p class="muted small">Run the boxes from the top. Each box can use what the boxes before it made. The printed output comes from an ordinary computer: in the browser you may see <code>int32</code> in place of <code>int64</code>, and the last digits of very small numbers can differ.</p>' if name == "Code" and run else '<p class="muted small">This code uses PyTorch, which does not run in the browser. The output under each box is real. To run it yourself, use your own computer or a free notebook such as Google Colab.</p>' if name == "Code" else ""
        pages = [render(p, M, run, st) for p in split(body)]; pages[0] = note + pages[0]
        secs.append((re.sub(r"\W+", "-", name.lower()), name, pages))
    q = bank(f"{d}topic-{T}-test.json", M); secs.insert(-1, ("review", "Quick review", checks(bank(f"{d}topic-{T}-review.json", M)))); secs.append(("test", "Topic test", ['<div class="subtest" data-sub="test"></div>']))
    learn = [re.sub(r"[*`]", "", x) for x in re.findall(r"^- (.+)$", parts[0][1], re.M)][:3]
    pk = [p for p, w in (("pandas", "pandas"), ("matplotlib", "matplotlib"), ("scikit-learn", "sklearn")) if run and w in raw]
    page(OUT, f"dl-m{M}-t{T}", t["title"], secs, dict(subs=["test"], packages=pk, run=run, learn="About 2 to 3 hours with practice. You will learn to " + "; ".join(x.rstrip(".;") for x in learn) + ".",
         tests=dict(test=dict(title="Topic test: " + t["title"], wait="sub", counts=[10, 20, 30] if len(q) >= 60 else [10], intro=INTRO))), dict(test=q), tpl)

def end(OUT, m, S, tpl):
    M, s = m["n"], m["section"]; d = f"{SRC}/section-{s}/module-{M}/"; last = M % 2 == 0
    doc = lambda f: [render(re.sub(r"^## ", "### ", p, flags=re.M), M) for p in re.split(r"^(?=## )", re.sub(r"^## Sources\s*\n.*", "", re.sub(r"^# .*\n", "", re.sub(r"^\s*---\s*$", "", open(f, encoding="utf8").read(), flags=re.M)), flags=re.S | re.M), flags=re.M) if p.strip()]
    pj = [re.sub(r"(<strong>Hint ladder.*?</strong>.*?<ol>)(.*?)(</ol>)", lambda x: x[1] + re.sub(r"<li>\s*(?:<p>)?<strong>(.*?)</strong>(.*?)</li>", r'<li class="wq"><details class="written"><summary>\1</summary><p>\2</details></li>', x[2], flags=re.S) + x[3], p, flags=re.S) for p in doc(d + "projects.md")]
    secs = [("projects", "Module projects", pj), ("mtest", "Module test", ['<div class="subtest" data-sub="mtest"></div>'])]; banks = dict(mtest=bank(d + "module-test.json", M)); subs = ["mtest"]
    tests = dict(mtest=dict(title=f"Module {M} test", wait="exam", mixed=1, counts=[20], intro="Theory and code together, from every lesson of this module."))
    if last:
        secs += [("papers", "Research papers", doc(f"{SRC}/section-{s}/papers.md")), ("stest", "Section test", ['<div class="subtest" data-sub="stest"></div>'])]; banks["stest"] = bank(f"{SRC}/section-{s}/section-test.json", M); subs.append("stest")
        tests["stest"] = dict(title=f"Section {s} test", wait="exam", mixed=1, counts=[20], intro="Theory and code from this section" + (" and from earlier sections." if s > 1 else "."))
    text = open(d + "projects.md", encoding="utf8").read() + (open(f"{SRC}/section-{s}/papers.md", encoding="utf8").read() if last else "")
    used = [x for x in sorted(set(re.findall(r"\[(S\d+)\]", text)), key=lambda x: int(x[1:]))]
    if used: secs.append(("sources", "Sources", ["<ul>" + "".join(f'<li><b>{x}</b> {line(S[x][1])}. <a target="_blank" rel="noopener" href="{html.escape(S[x][2].strip("<>"))}">Open the source</a></li>' for x in used) + "</ul>"]))
    page(OUT, f"dl-m{M}-end", f"Module {M}: projects and test" + (f", section {s} test" if last else ""), secs, dict(subs=subs, packages=[], run=False, tests=tests,
         learn="About 1 to 3 weeks with practice. Three projects from different fields, then a test on the whole module" + (", research papers to read, and the test for the section." if last else ".")), banks, tpl)

def placement(OUT, tpl, plan):
    q = bank(f"{SRC}/placement-test.json", 1); assert len(q) == 80
    secs = [("how", "How it works", ["<p>Do you know some deep learning already? This test finds the right place for you to start. It is <b>optional</b>: a beginner goes straight to the first lesson.</p><ul><li>There are four parts, one for each of Modules 1 to 4, with 20 questions each.</li><li>The pass mark is 80%. If you pass a part, you can skip that module and go on to the next part.</li><li>Stop at the first part that you do not pass. That module is your place to start. This is a starting point and never a failure.</li><li>You have one try for each part.</li><li>Modules you skip stay open to read. Modules 5 to 10 cannot be skipped, because you prove them with projects.</li></ul>"])]
    secs += [(f"p{k}", f"Part {k}: Module {k}", [f'<div class="subtest" data-sub="p{k}"></div>']) for k in (1, 2, 3, 4)]
    page(OUT, "dl-start", "Placement test (optional)", secs, dict(subs=["p1", "p2", "p3", "p4"], place=1, packages=[], run=False, learn="About 20 to 100 minutes. Find out which module is the right place for you to start.",
         tests={f"p{k}": dict(title=f"Part {k}: {plan[k - 1]['title']}", wait="exam", mixed=1, place=k, counts=[20], intro=f"This part covers Module {k}.") for k in (1, 2, 3, 4)}), {f"p{k}": q[20 * k - 20:20 * k] for k in (1, 2, 3, 4)}, tpl)

def build(OUT):
    """returns the course entry for courses.json. A lesson is shown as ready only when release.json lists its module and all its files exist"""
    plan = json.load(open(f"{SRC}/plan.json", encoding="utf8"))["modules"]; ready = json.load(open(f"{SRC}/release.json"))["modules"]; S = sources(); tpl = open("shared/page.html").read(); n = 0; levels = []
    names = ["", "Foundations", "Intermediate", "Practitioner", "Advanced", "Mastery"]
    for m in plan:
        d = f"{SRC}/section-{m['section']}/module-{m['n']}"; les = []; on = m["n"] in ready
        if on:
            os.makedirs(f"{OUT}/dl/m{m['n']}", exist_ok=True)
            for f in glob.glob(f"{d}/images/*.svg"): shutil.copy(f, f"{OUT}/dl/m{m['n']}/")
        if m["n"] == 1 and os.path.exists(f"{SRC}/placement-test.json"): placement(OUT, tpl, plan); les.append([0, "Placement test (optional)", "dl-start", True])
        for t in m["topics"]:
            n += 1; les.append([n, t["title"], f"dl-m{m['n']}-t{t['n']}", on])
            if on: topic(OUT, m, t, S, tpl)
        # the closing page needs its projects and tests; without them it is listed as "Being written"
        s = f"{SRC}/section-{m['section']}"; fin = on and all(os.path.exists(x) for x in [f"{d}/projects.md", f"{d}/module-test.json"] + ([f"{s}/papers.md", f"{s}/section-test.json"] if m["n"] % 2 == 0 else []))
        n += 1; les.append([n, f"Module {m['n']}: projects and test", f"dl-m{m['n']}-end", fin])
        if fin: end(OUT, m, S, tpl)
        if on: print("dl module", m["n"], len(les), "pages")
        levels.append(dict(name=f"Level {m['n']} · {m['title']}", about=f"Section {m['section']}, {names[m['section']]}. " + ", ".join(t["title"] for t in m["topics"][:3]) + " and more.", lessons=les))
    return dict(name="Deep Learning", desc="10 modules and 54 lessons, from the first neuron to research papers: networks by hand, PyTorch, images, language, generative models and real products.", levels=levels)

if __name__ == "__main__":   # only this course: cd course && python3 shared/deep.py ../preview
    import sys
    OUT = sys.argv[1]; shutil.copy("shared/lesson.js", f"{OUT}/pf-lesson.js"); idx = json.load(open(f"{OUT}/courses.json", encoding="utf8")); idx["dl"] = build(OUT)
    json.dump(idx, open(f"{OUT}/courses.json", "w"), ensure_ascii=False)
