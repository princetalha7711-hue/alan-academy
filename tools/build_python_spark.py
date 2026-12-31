#!/usr/bin/env python3
"""Build the Python, Apache Spark, ML Engineering, Data Science, Artificial Intelligence and Machine Learning courses into full-lesson pages,
the same display as Deep Learning (course/shared/deep.py).

Source: ~/workspace/courses/{python,apache-spark,ml-engineering,data-science,ai,ml} (expert-course-studio format:
plan.json, overview.md, glossary.md, sources.md,
section-S/module-M/topic-T.md + projects.md, section-S/papers.md, images/*.svg).
Output: preview/<course>-*.html + -data.js, preview/<course>/m<M>/*.svg
(lesson figures), preview/<course>/img/*.svg (quiz pictures, flat),
and that course's entry of preview/courses.json. Other courses'
entries and files are left untouched.

Question banks are NOT read or written here: they stay encrypted on the server
(api/course.js). Lesson data carries only bank ids; the lesson engine fetches
a shuffled sitting from /api/course and the server scores it.

Usage: python3 tools/build_python_spark.py [preview-dir] [course ...]
       python3 tools/build_mle.py [preview-dir]   (ML Engineering only)
       python3 tools/build_ds.py [preview-dir]    (Data Science only)
       python3 tools/build_ai.py [preview-dir]    (Artificial Intelligence only)
       python3 tools/build_ml.py [preview-dir]    (Machine Learning only)
       (needs: pip install markdown)
"""
import glob
import html
import json
import os
import re
import shutil
import sys

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_ROOT = os.path.expanduser(os.environ.get("COURSES_SRC", "~/workspace/courses"))

COURSES = {
    "python": dict(
        src="python", title="Python",
        blurb="Python from your first program to CPython internals: 10 modules, 40 topics, 30 projects, tests at every step.",
        sections=["Foundations", "Intermediate", "Practitioner", "Advanced", "Mastery"],
        modules=["First programs", "Decisions, loops and functions", "Data structures and files",
                 "Modules, errors and testing", "Classes and Pythonic tools", "Standard library, typing and APIs",
                 "Async and performance", "Packaging, databases and web APIs", "CPython internals",
                 "Design, contributing and capstone"],
        plain_label="Python code to read, or to run on your own computer",
        code_note="This code is shown with its real output. Run it on your own computer with Python 3.12, as the lesson explains.",
    ),
    "spark": dict(
        src="apache-spark", title="Apache Spark",
        blurb="Apache Spark with PySpark 4.3.0 from first principles to large-system design: 10 modules, 40 topics, 30 projects.",
        sections=["Foundations", "Working with DataFrames", "How Spark runs", "Streaming, ML and production",
                  "Internals and mastery"],
        modules=["What Spark is", "First DataFrames", "Expressions and aggregation", "Joins, windows and SQL",
                 "Lazy execution and shuffle", "Partitioning, skew and tuning", "Streaming and MLlib",
                 "Deployment, security and testing", "Catalyst, Tungsten and RDDs", "Design, cost and capstone"],
        plain_label="PySpark code to read, or to run on your own computer",
        code_note="Spark does not run in the browser. The output under each box is real; to run the code yourself, use your own computer with PySpark 4.3.0, as the lesson explains.",
    ),
    "mle": dict(
        src="ml-engineering", title="ML Engineering",
        blurb="ML Engineering from reproducible runs and trusted data to serving, monitoring, rollouts, responsible ML and a capstone production service.",
        sections=["Foundations", "Intermediate", "Practitioner", "Advanced", "Mastery"],
        modules=["Foundations of ML engineering", "Data and features you can trust",
                 "Experiments and model artefacts", "Serving and testing",
                 "Delivery and monitoring", "Retraining, rollouts, speed and cost",
                 "Feature stores and responsible ML", "Language models and system design",
                 "Scale and reliability", "Capstone: a production ML service"],
        plain_label="Python code to read, or to run on your own computer",
        code_note="This code is shown with its real output. Run it on your own computer with Python 3.12, NumPy, pandas, SciPy and scikit-learn, as the lesson explains. Tools that cannot run in a browser (Docker, CI, FastAPI, LLM APIs) are plain code to read, never a broken Run button.",
    ),
    "ds": dict(
        src="data-science", title="Data Science",
        blurb="Data Science from answerable questions, tidy tables and honest charts to SQL, experiments, regression, forecasting, causal inference and a decision capstone.",
        sections=["Foundations", "Intermediate", "Practitioner", "Advanced", "Mastery"],
        modules=["Questions, workflow and tables", "Cleaning, exploring and charting data",
                 "Probability, distributions and sampling", "SQL for data analysis",
                 "Hypothesis testing and experiment design", "Regression and explaining relationships",
                 "Time series analysis and forecasting", "Causal inference for business and health",
                 "Analytics in practice", "Storytelling, decisions, delivery and capstone"],
        plain_label="Python code to read, or to run on your own computer",
        code_note="This code is shown with its real output. Run it on your own computer with Python 3.12, NumPy, pandas, SciPy, Matplotlib and scikit-learn, as the lesson explains; SQL runs through Python's built-in sqlite3.",
        hide_marks=True,  # [S..] reviewer marks are hidden in the student view (overview.md)
    ),
    "ai": dict(
        src="ai", title="Artificial Intelligence",
        blurb="Artificial Intelligence from agents, search, logic and reasoning under uncertainty to reinforcement learning, language models, retrieval, tool-using agents, evaluation, safety and a complete-assistant capstone.",
        sections=["Foundations", "Intermediate", "Practitioner", "Advanced", "Mastery"],
        modules=["What AI is and choosing the right tool", "Search, games and optimisation",
                 "Logic, knowledge and knowledge graphs", "Uncertainty, planning and decisions",
                 "Reinforcement learning", "Text, embeddings and language models",
                 "Prompts, retrieval and RAG", "Agents, tools and composite systems",
                 "Evaluation, safety and responsible AI", "Multimodal AI, production and mastery"],
        plain_label="Python code to read, or to run on your own computer",
        code_note="This code is shown with its real output. Run it on your own computer with Python 3.12 and NumPy (scikit-learn for the TF-IDF lesson), as the lesson explains. No API key, paid account or model download is needed: language-model parts use tiny local models and labelled mocks.",
        hide_marks=True,  # [S..] reviewer marks are hidden in the student view (overview.md)
    ),
    "ml": dict(
        src="ml", title="Machine Learning",
        blurb="Machine Learning from first models and honest measurement to trees, boosting, tuning, clustering, recommenders, forecasting, explanation, Bayesian models and a capstone study.",
        sections=["Foundations", "Intermediate", "Practitioner", "Advanced", "Mastery"],
        modules=["First models and honest measurement", "Probabilities, preparation and generalisation",
                 "Distance, probability and margin models", "Trees and forests",
                 "Boosting and strong tabular models", "Tuning, imbalance and trustworthy probabilities",
                 "Clustering and maps of data", "Anomalies, recommenders and few labels",
                 "Forecasting, survival, explanation and Bayesian models", "Theory, optimisation and capstone"],
        plain_label="Python code to read, or to run on your own computer",
        code_note="This code is shown with its real output. Run it on your own computer with Python 3.12, NumPy, pandas, SciPy and scikit-learn, as the lesson explains. Libraries outside the browser set (XGBoost, LightGBM, CatBoost, UMAP, SHAP) are code to read, never a broken Run button.",
        hide_marks=True,  # [S..] reviewer marks are hidden in the student view (overview.md)
        # overview.md: placement cut scores are not yet defined by the owner,
        # so the placement lesson must present the result as advisory only.
        placement_advisory=True,
    ),
}

# Python topics whose every code box was verified safe to run in the browser
# (shared namespace, in order). Everything else is code-to-read with output,
# like Deep Learning's PyTorch lessons. Filled from the runnable-code audit.
RUNNABLE = {
    # audited 2026-12-29: every code box executes in order in one namespace,
    # no input/network/filesystem/threads/async; deliberate-error boxes are
    # followed by Output showing that error (marked data-err at build time).
    # python-m3-t1 excluded: one demo's printed NameError does not occur in a
    # shared namespace, so its lab would contradict the lesson.
    "python-m1-t1", "python-m1-t2", "python-m1-t4",
    "python-m2-t1", "python-m2-t2", "python-m2-t3", "python-m2-t4",
    "python-m3-t2",
    "python-m5-t1", "python-m5-t2", "python-m5-t4",
    "python-m6-t2", "python-m7-t3",
    "python-m9-t1", "python-m9-t2", "python-m9-t3",
    "python-m10-t1", "python-m10-t2", "python-m10-t3", "python-m10-t4",
    # ML Engineering audited 2026-12-29: all 45 Python boxes in the 40 topics
    # execute in order in one shared namespace (Python 3.12 + numpy/pandas/
    # scipy/scikit-learn; outputs match the printed Output, version strings
    # aside). Docker/CI/FastAPI/pytest/LLM/distributed snippets are fenced
    # text/yaml/dockerfile in the source, so they render as plain code to
    # read with no Run button. Packages are derived from imports in topic().
    *(f"mle-m{m}-t{t}" for m in range(1, 11) for t in range(1, 5)),
    # Data Science audited 2026-12-30: all 96 Python boxes in the 40 topics
    # execute in order in one shared namespace per topic (pandas/numpy/scipy/
    # matplotlib/sqlite3 locally; the 7 scikit-learn boxes use the Pyodide
    # scikit-learn package, as MLE). No input/network/filesystem boxes.
    *(f"ds-m{m}-t{t}" for m in range(1, 11) for t in range(1, 5)),
    # Artificial Intelligence audited 2026-12-30: all 72 Python boxes in the
    # 38 code topics execute in order in one shared namespace per topic
    # (stdlib + NumPy locally; the one scikit-learn box, ai-m6-t1, uses the
    # Pyodide scikit-learn package, as MLE/DS). No input/network/filesystem
    # boxes; language-model parts are tiny local models and labelled mocks,
    # never a real API. ai-m1-t1 and ai-m10-t3 are theory-only (no boxes).
    # One printed output (ai-m5-t1) shows np.float64(...) under NumPy 2,
    # where older NumPy prints the bare number; the values are identical.
    *(f"ai-m{m}-t{t}" for m in range(1, 11) for t in range(1, 5)),
    # Machine Learning audited 2026-12-30: 94 of the 95 Python boxes in the
    # 40 topics execute in order in one shared namespace per topic
    # (NumPy/pandas/SciPy/scikit-learn, pinned set); the one remaining box
    # (ml-m7-t4 UMAP) is marked code-to-read in the source and renders plain
    # with no Run button (see Renderer). XGBoost/LightGBM/CatBoost/SHAP are
    # prose or hand-reimplemented, never runnable imports. Slow search
    # topics are labelled in the lesson (SLOW below), not made read-only.
    *(f"ml-m{m}-t{t}" for m in range(1, 11) for t in range(1, 5)),
}

# Topics whose runnable search boxes are slow even natively single-threaded
# (audited 2026-12-30: ml-m6-t2 box 1 ~60s, ml-m6-t1 ~24s+8s, ml-m10-t3
# ~22s, ml-m10-t4 ~11s; everything else <=6s per box). Pyodide is slower
# and the lesson engine has no run timeout, so these lessons warn the
# student before the Code part; the printed output stays the real output.
SLOW = {"ml-m6-t1", "ml-m6-t2", "ml-m10-t3", "ml-m10-t4"}

BOX = dict(definition="Definition", key="Key point", formula="Formula", example="Example",
           warning="Common mistake", realworld="In the real world")
CLS = dict(definition="term", key="box-key", formula="box-formula", example="box-example",
           warning="box-warn", realworld="box-real")
INTRO = ("Questions are drawn from a checked bank and shuffled by the server every sitting, "
         "questions and options alike. Answers and explanations appear only after you submit.")
md = lambda s: markdown.markdown(s, extensions=["tables", "fenced_code", "sane_lists"])
line = lambda s: re.sub(r"^<p>|</p>$", "", md(re.sub(r"^(\d+)\.", r"\1\\.", s.strip())))


def sources(src):
    """sources.md entries, in the shapes the three courses use:
    [S#] Title ... https://... Type: ... Supports: ...   (Python/Spark)
    - [S#] / - **[S#]** prose ... Link: https://...      (ML Engineering)
    ## S#  with "- Title:" / "- Link:" bullet fields     (ML Engineering m2/m3)
    """
    rows = {}
    text = open(os.path.join(src, "sources.md"), encoding="utf8").read()
    starts = list(re.finditer(r"(?m)^(?:- (?:\*\*)?\[|## \[?|\[)(S\d+)\]?(?:\*\*)?[ \n]", text))
    for i, m in enumerate(starts):
        sid = m.group(1)
        # Later notes that start with a citation are not the entry, but a real
        # "- [S#]" bullet entry replaces a bare "[S#]" prose mention that
        # started a wrapped line earlier (AI sources.md preamble, S1000: its
        # "title" is a lowercase sentence fragment, "range). The same work...").
        if sid in rows and not (m.group(0).startswith("- ") and not rows[sid][2]
                                and rows[sid][0][:1].islower()):
            continue
        body = text[m.end(): starts[i + 1].start() if i + 1 < len(starts) else len(text)]
        body = re.split(r"(?m)^(?:<!-- module|# |## (?!S\d+))", body)[0]
        url = re.search(r"https?://[^\s)]+", body)
        title_m = re.search(r"(?m)^- Title:\s*(.+)$", body)
        if not title_m and re.match(r"[^\n]+\n\n- (?:Authors?|Year):", body):
            # Data Science shape: "## [S1] Title" then "- Author:"/"- Year:" fields
            title = body.split("\n", 1)[0].strip()
            author = re.search(r"(?m)^- Authors?:\s*(.+)$", body)
            year = re.search(r"(?m)^- Year:\s*(\d{4})", body)
            extra = [x.group(1).strip() for x in (author, year) if x]
            if extra:
                title += ", " + ", ".join(extra)
            rows[sid] = (title, url.group(0).rstrip(".,") if url else "", m.group(0).startswith("- "))
            continue
        if title_m:
            title = title_m.group(1).strip()
            author = re.search(r"(?m)^- Authors?:\s*(.+)$", body)
            year = re.search(r"(?m)^- Year:\s*(\d{4})", body)
            extra = [x.group(1).strip() for x in (author, year) if x]
            if extra:
                title += ", " + ", ".join(extra)
        else:
            title = body[: url.start()] if url else body
            title = re.split(
                r"\b(?:Type|Supports|Read|Link|Evidence|Institution|Year|DOI|Licence|"
                r"Date checked|Versioned URL|Listed at|Dataset link):", title)[0]
            title = re.sub(r"\s+", " ", title).strip(" .,:;")
            # drop trailing provenance phrases that are not part of the title
            title = re.sub(r"\s+(Versioned URL|Verified|Dated|Read)[: ].*$", "", title, flags=re.I)
        rows[sid] = (title, url.group(0).rstrip(".,") if url else "", m.group(0).startswith("- "))
    return {sid: (title, url) for sid, (title, url, _bullet) in rows.items()}


def source_list(used, S, hide_marks=False):
    li = ""
    for s in used:
        title, url = S.get(s, ("", ""))
        if hide_marks:
            title = re.sub(r"\s*\[S\d+\]", "", title)
        link = f' <a target="_blank" rel="noopener" href="{html.escape(url)}">Open the source</a>' if url else ""
        label = "" if hide_marks else f"<b>{s}</b> "
        li += f"<li>{label}{line(title) if title else 'See the course source list.'}.{link}</li>"
    return f"<ul>{li}</ul>"


class Renderer:
    def __init__(self, cid, M):
        self.cid, self.M = cid, M
        self.C = COURSES[cid]

    def render(self, text, runnable=False, st=None):
        # a closing fence with prose on the same line (ds m6t3) still closes the box
        text = re.sub(r"(?m)^``` (?=\S)", "```\n\n", text)
        if self.C.get("hide_marks"):
            # reviewer marks, incl. link-reference style "[S1008]:" and "[S904 in sources-m9.md]"
            text = re.sub(r"\s*\[(?:S\d+(?: in\s[^\]]+)?|S\.\.)\]", "", text)
        st = st if st is not None else {"n": 0}
        keep = []
        # python boxes whose following Output shows an error are deliberate
        # error demos: mark them so later boxes do not re-run them first
        err_srcs = set()
        for m in re.finditer(r"^```python[^\n]*\n(.*?)```[ \t]*\n+Output:\s*\n+```[^\n]*\n(.*?)```",
                             text, flags=re.S | re.M):
            if re.search(r"(Traceback|\b\w*Error\b)", m[2]):
                err_srcs.add(m[1].rstrip("\n"))

        def hold(h):
            keep.append(h)
            return f"\n\nKEEP{len(keep) - 1}KEEP\n\n"

        def code(m):
            lang, src = m[1], m[2].rstrip("\n")
            esc = html.escape(src)
            if lang == "python" and runnable and "code-to-read only" not in src.lower():
                # a box the source marks code-to-read (e.g. ML UMAP) stays plain
                # even in a runnable topic: no Run button, no shared-namespace slot
                k = st["n"]; st["n"] += 1
                err = " data-err" if "# error" in src or src in err_srcs else ""
                return hold(f'<div class="ex lab" data-k="{k}"{err}><div class="bar-top"><span class="dots"><i></i><i></i><i></i></span>example.py<span style="margin-left:auto">Python in your browser · you can edit this</span></div><textarea class="editor code" rows="{src.count(chr(10)) + 2}" spellcheck="false" autocapitalize="off" aria-label="Example code you can edit and run">{esc}</textarea><div class="actions"><button class="btn amber sm run">Run</button><button class="btn sm ghost reset2" hidden>Undo my changes</button></div><pre class="out" hidden></pre></div>')
            if lang == "python":
                return hold(f'<div class="lab plainex"><div class="bar-top"><span class="dots"><i></i><i></i><i></i></span>{self.C["plain_label"]}</div><pre>{esc}</pre></div>')
            return hold(f"<pre>{esc}</pre>")

        text = re.sub(r"^```(\w*)[^\n]*\n(.*?)^```[ \t]*$", code, text, flags=re.S | re.M)
        text = re.sub(r"^Output:\s*$", '<p class="muted small outlabel">Output</p>', text, flags=re.M)

        def box(m):
            title = f"<b>{line(m[2])}</b>" if m[2].strip() else ""
            return hold(f'<div class="callout {CLS[m[1]]}"><div class="eyebrow">{BOX[m[1]]}</div>{title}{md(m[3])}</div>')

        text = re.sub(r"^:{3,}(\w+)(?: ([^\n]*))?\n(.*?)^:{3,}[ \t]*$",
                      lambda m: box((m[0], m[1], m[2] or "", m[3])), text, flags=re.S | re.M)
        assert not re.search(r"(?m)^:{3,}\w", text), f"a box was not drawn ({self.cid} m{self.M})"
        def figure(m):
            cap = m[3].strip()
            if cap.startswith("*") and cap.endswith("*"):
                cap = cap[1:-1]
            return hold(f'<figure class="figure"><img src="/preview/{self.cid}/m{self.M}/{m[2]}" alt="{html.escape(m[1])}" loading="lazy"><figcaption>{line(cap)}</figcaption></figure>')
        # caption paragraph after a diagram: *Caption: ...*, *What to notice ...*,
        # or a plain "Notice that ..." paragraph (later Spark modules)
        text = re.sub(
            r"^!\[(.*?)\]\(images/(\S+?)\)\s*\n+((?:\*(?:Caption:|What to notice|Notice that).*?\*)|(?:Notice [^\n]*(?:\n[^\n]+)*))\s*$",
            figure, text, flags=re.M)
        text = re.sub(r"!\[(.*?)\]\(images/(\S+?)\)",
                      lambda m: f'<img src="/preview/{self.cid}/m{self.M}/{m[2]}" alt="{html.escape(m[1])}" loading="lazy">', text)
        h = md(text)
        for _ in range(4):
            h = re.sub(r"(?:<p>)?KEEP(\d+)KEEP(?:</p>)?", lambda m: keep[int(m[1])], h)
        assert "KEEP" not in h
        h = re.sub(r"(<table>.*?</table>)", r'<div class="tablewrap">\1</div>', h, flags=re.S)
        # written exam practice, list form (Deep Learning) and paragraph form (these courses)
        h = re.sub(r"<li>\s*(?:<p>)?((?:(?!<li>).)*?)(?:</p>)?\s*<p><strong>Model answer:?</strong>:?(.*?)</li>",
                   r'<li class="wq"><details class="written"><summary>\1</summary><p>\2</details></li>', h, flags=re.S)
        h = re.sub(r"<li>\s*((?:(?!<li>).)*?)\s*<em>Model answer(?: outline)?:</em>\s*(.*?)</li>",
                   r'<li class="wq"><details class="written"><summary>\1</summary><p>\2</p></details></li>', h, flags=re.S)
        marker = r"(?:<em>Model answer(?: outline)?[.:]</em>|<strong>Model answer(?: outline)?[.:]</strong>|Model answer(?: outline)?:)"
        # question and answer in one paragraph, or answer in the next paragraph;
        # question labels vary (Short question 1. / Question 1. / Long question.)
        h = re.sub(r"<p>((?:(?!</p>).)*?)" + marker + r"\s*((?:(?!</p>).)*?)</p>",
                   r'<details class="written"><summary>\1</summary><p>\2</p></details>', h, flags=re.S)
        h = re.sub(r"<p>((?:(?!</p>).)*?)</p>\s*<p>" + marker + r"\s*((?:(?!</p>).)*?)</p>",
                   r'<details class="written"><summary>\1</summary><p>\2</p></details>', h, flags=re.S)
        # project hint ladders become a closed details block
        h = re.sub(r"<p><strong>Hint ladder\.?</strong>\s*(.*?)</p>",
                   r'<details class="written"><summary>Hint ladder</summary><p>\1</p></details>', h, flags=re.S)
        if self.C.get("hide_marks"):
            h = re.sub(r"\s*(?:\[(?:S\d+|S\.\.)\](?:,? (?:and )?)?)+", "", h)
        else:
            h = re.sub(r"((?:\[S\d+\](?:,? (?:and )?)?)+)",
                       lambda m: '<span class="src">' + m[1].strip() + "</span>" + (" " if m[1].endswith(" ") else ""), h)
        return re.sub(r'<a href="(https?://[^"]+)"', r'<a target="_blank" rel="noopener" href="\1"',
                      re.sub(r"(?<![\"'>=/])(https?://[^\s<)\]]+[^\s<)\].,;:])", r'<a href="\1">\1</a>', h))  # linkified so .study .prose a overflow-wrap can break long URLs on phones


def split(body):
    """### headings start a new page (as in Deep Learning)."""
    return [p for p in re.split(r"^(?=### )", re.sub(r"^\s*---\s*$", "", body, flags=re.M), flags=re.M) if p.strip()]


def parts_of(raw):
    prose = re.sub(r"^```.*?^```", lambda x: x[0].replace("\n## ", "\n\x02"), raw, flags=re.S | re.M)
    return [(a.strip(), b.replace("\x02", "## "))
            for a, b in zip(*[iter(re.split(r"^## (.+)$", prose, flags=re.M)[1:])] * 2)]


def page(OUT, cid, slug, title, secs, meta, tpl):
    body = "".join(
        f'<section class="step prose" id="{i}" data-title="{html.escape(t)}" hidden>'
        f'<h2><span class="sn">Part {n}</span>{html.escape(t)}</h2>'
        + "".join(f'<div class="page" hidden>{p}</div>' for p in pages) + "</section>"
        for n, (i, t, pages) in enumerate(secs, 1))
    meta = dict(meta, slug=slug, title=title, course=cid, deep=1, server=1,
                imgBase=f"/preview/{cid}/img/")
    data = (f'const PY_SRC="", TESTS_PY="", STARTER="", SUBS={json.dumps(meta["subs"])}, '
            f'LMETA={json.dumps(meta, ensure_ascii=False)};\nconst BANKS={{}};')
    assert "correct_answer" not in data and "why_others" not in data  # bank ids only, never keys
    open(os.path.join(OUT, f"{slug}-data.js"), "w", encoding="utf8").write(data)
    open(os.path.join(OUT, f"{slug}.html"), "w", encoding="utf8").write(
        tpl.replace("__SLUG__", slug).replace("__TITLE__", html.escape(title)).replace("__BODY__", body))


def doc_pages(cid, M, path, split_long=False):
    """projects.md / papers.md / overview.md -> rendered pages, ## starts a page."""
    raw = open(path, encoding="utf8").read()
    raw = re.sub(r"^# .*\n", "", raw)
    raw = re.sub(r"^## Sources\s*\n.*", "", raw, flags=re.S | re.M)
    # implementer-only delivery requirements in overview.md ("students can skip this")
    raw = re.sub(r"^## For the website[^\n]*\n.*?(?=^## |\Z)", "", raw, flags=re.S | re.M)
    chunks = [p for p in re.split(r"^(?=## )", re.sub(r"^\s*---\s*$", "", raw, flags=re.M), flags=re.M) if p.strip()]
    # very long documents (research papers) also page at ### headings,
    # so no single page is a long scroll; short ones keep DL's shape
    paged = []
    for p in chunks:
        if split_long and len(p) > 6000:
            paged += [q for q in re.split(r"^(?=### )", p, flags=re.M) if q.strip()]
        else:
            paged.append(p)
    r = Renderer(cid, M)
    return [r.render(re.sub(r"^## ", "### ", p, flags=re.M)) for p in paged]


def topic(OUT, cid, src, m, t, S, tpl):
    M, T = m["n"], t["n"]
    d = os.path.join(src, f"section-{m['section']}", f"module-{M}")
    raw = open(os.path.join(d, f"topic-{T}.md"), encoding="utf8").read()
    parts = parts_of(raw)
    run = f"{cid}-m{M}-t{T}" in RUNNABLE
    st = {"n": 0}
    r = Renderer(cid, M)
    secs = []
    for name, body in parts:
        if name == "Sources":
            used = sorted(set(re.findall(r"\[(S\d+)\]", raw)), key=lambda x: int(x[1:]))
            intro = ("<p>The sources behind this lesson.</p>" if COURSES[cid].get("hide_marks")
                     else "<p>The marks such as [S1] in this lesson point to this list.</p>")
            secs.append(("sources", "Sources",
                         [intro + source_list(used, S, COURSES[cid].get("hide_marks", False))]))
            continue
        note = ""
        if name == "Code":
            slow = ('<p class="muted small"><b>Slow in the browser:</b> the search boxes in this lesson '
                    'can take a minute or more to run here and the page may pause while they work. '
                    'The printed output under each box is real, so reading it is enough; '
                    'running the same code on your own computer is faster.</p>'
                    if f"{cid}-m{M}-t{T}" in SLOW else "")
            note = (slow + '<p class="muted small">Run the boxes from the top. Each box can use what the boxes before it made. '
                    'The printed output comes from an ordinary computer.</p>' if run
                    else f'<p class="muted small">{COURSES[cid]["code_note"]}</p>')
        pages = [r.render(p, run, st) for p in split(body)]
        if pages:
            pages[0] = note + pages[0]
        secs.append((re.sub(r"\W+", "-", name.lower()), name, pages))
    # Quick review before Sources, topic test last: the Deep Learning order.
    review = ("review", "Quick review", ['<div class="subtest" data-sub="review"></div>'])
    at = next((i for i, s in enumerate(secs) if s[0] == "sources"), len(secs))
    secs.insert(at, review)
    secs.append(("test", "Topic test", ['<div class="subtest" data-sub="test"></div>']))
    first = re.sub(r"(?ms)^:{3,}\w+[^\n]*\n.*?^:{3,}[ \t]*$", "", parts[0][1])  # callout boxes are not lede text
    if COURSES[cid].get("hide_marks"):
        first = re.sub(r"\s*\[(?:S\d+(?: in\s[^\]]+)?|S\.\.)\]", "", first)
    first = re.sub(r"[*`]", "", first).strip()
    first = re.sub(r"\s+", " ", first)
    learn = "About 2 to 3 hours with practice. " + (first if first.endswith(".") else first + ".")
    tests = {
        "review": dict(title=f"Quick review: {t['title']}", wait="sub", counts=[15],
                       bank=f"{cid}:m{M}:t{T}:review", intro=INTRO),
        "test": dict(title=f"Topic test: {t['title']}", wait="sub", counts=[10, 20, 30],
                     bank=f"{cid}:m{M}:t{T}:test", intro=INTRO),
    }
    # Browser packages from the runnable code's imports (Pyodide names);
    # stdlib-only topics need none. Non-runnable topics load nothing.
    pkg_of = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy",
              "matplotlib": "matplotlib", "sklearn": "scikit-learn", "joblib": "joblib"}
    imports = set(re.findall(r"(?m)^(?:import|from)\s+([a-z_]+)", raw)) if run else set()
    packages = [pkg_of[k] for k in ("numpy", "pandas", "scipy", "matplotlib", "sklearn", "joblib")
                if k in imports]
    page(OUT, cid, f"{cid}-m{M}-t{T}", t["title"], secs,
         dict(subs=["review", "test"], packages=packages, run=bool(run), learn=learn, tests=tests), tpl)


def end(OUT, cid, src, m, S, tpl):
    M, s = m["n"], m["section"]
    d = os.path.join(src, f"section-{s}", f"module-{M}")
    last = M % 2 == 0
    secs = [("projects", "Module projects", doc_pages(cid, M, os.path.join(d, "projects.md"))),
            ("mtest", "Module test", ['<div class="subtest" data-sub="mtest"></div>'])]
    subs = ["mtest"]
    tests = {"mtest": dict(title=f"Module {M} test", wait="exam", mixed=1, counts=[20],
                           bank=f"{cid}:m{M}:module",
                           intro="Theory and code together, from every lesson of this module. " + INTRO)}
    text = open(os.path.join(d, "projects.md"), encoding="utf8").read()
    if last:
        papers = os.path.join(src, f"section-{s}", "papers.md")
        secs += [("papers", "Research papers", doc_pages(cid, M, papers, split_long=True)),
                 ("stest", "Section test", ['<div class="subtest" data-sub="stest"></div>'])]
        subs.append("stest")
        tests["stest"] = dict(title=f"Section {s} test", wait="exam", mixed=1, counts=[20],
                              bank=f"{cid}:s{s}:section",
                              intro="Theory and code from this section" + (" and from earlier sections. " if s > 1 else ". ") + INTRO)
        text += open(papers, encoding="utf8").read()
    used = sorted(set(re.findall(r"\[(S\d+)\]", text)), key=lambda x: int(x[1:]))
    if used:
        secs.append(("sources", "Sources", [source_list(used, S, COURSES[cid].get("hide_marks", False))]))
    page(OUT, cid, f"{cid}-m{M}-end",
         f"Module {M}: projects and test" + (f", section {s} test" if last else ""), secs,
         dict(subs=subs, packages=[], run=False, tests=tests,
              learn="About 1 to 3 weeks with practice. Three projects from different fields, then a test on the whole module"
                    + (", research papers to read, and the test for the section." if last else ".")), tpl)


def placement(OUT, cid, src, plan, S, tpl):
    C = COURSES[cid]
    overview = doc_pages(cid, 1, os.path.join(src, "overview.md"), split_long=True)
    advisory = ("<p><b>Advisory only for now:</b> the exact placement cut scores for this course "
                "have not been set by the owner yet, so treat any result as a guide, not a ruling. "
                "If you are unsure, start at Module 1.</p>" if C.get("placement_advisory") else "")
    how = (advisory + f"<p>Do you know some {C['title']} already? This test finds the right place for you to start. "
           "It is <b>optional</b>: a beginner goes straight to the first lesson.</p><ul>"
           "<li>There are four parts, one for each of Modules 1 to 4, with 20 questions each.</li>"
           "<li>The pass mark is 80%. If you pass a part, you can skip that module and go on to the next part.</li>"
           "<li>Stop at the first part that you do not pass. That module is your place to start. "
           "This is a starting point and never a failure.</li>"
           "<li>You have one try for each part.</li>"
           "<li>Modules you skip stay open to read. Modules 5 to 10 cannot be skipped, "
           "because you prove them with projects.</li></ul>"
           "<p><b>Honest status:</b> this is a new course. It has not yet had its final owner review "
           "or a pilot run with real students, so some wording and questions may still change. "
           "It makes no promise of a job or a certificate.</p>")
    secs = [("how", "How it works", [how]), ("about", "About this course", overview)]
    secs += [(f"p{k}", f"Part {k}: Module {k}", [f'<div class="subtest" data-sub="p{k}"></div>'])
             for k in (1, 2, 3, 4)]
    raw = open(os.path.join(src, "overview.md"), encoding="utf8").read()
    used = sorted(set(re.findall(r"\[(S\d+)\]", raw)), key=lambda x: int(x[1:]))
    if used:
        secs.append(("sources", "Sources", [source_list(used, S, COURSES[cid].get("hide_marks", False))]))
    tests = {f"p{k}": dict(title=f"Part {k}: {C['modules'][k - 1]}", wait="exam", mixed=1, place=k,
                           counts=[20], bank=f"{cid}:placement:part{k}",
                           intro=f"This part covers Module {k}. " + INTRO) for k in (1, 2, 3, 4)}
    page(OUT, cid, f"{cid}-start", "Placement test (optional)", secs,
         dict(subs=["p1", "p2", "p3", "p4"], place=1, packages=[], run=False, tests=tests,
              learn="About 20 to 100 minutes. Find out which module is the right place for you to start, "
                    "and read what the course covers and how much work it is."), tpl)


def glossary(OUT, cid, src, tpl):
    raw = open(os.path.join(src, "glossary.md"), encoding="utf8").read()
    intro = re.search(r"^# [^\n]*\n\n(.*?)\n\n", raw, flags=re.S)  # [^\n]*: with re.S, .* would swallow the whole glossary into the intro
    terms = re.findall(r"(?m)^- \*\*(.+?)\*\* — (.+)$", raw)
    if not terms:  # Machine Learning glossary shape: - **term** (Module N): definition
        terms = [(a, f"{b}: {c}") for a, b, c in
                 re.findall(r"(?m)^- \*\*(.+?)\*\* (\(Module [^)]+\)): (.+)$", raw)]
    if not terms:  # Spark glossary shape: **Term.** definition
        terms = [(a.rstrip("."), b) for a, b in re.findall(r"(?m)^\*\*(.+?)\*\* (.+)$", raw)]
    assert terms, f"no glossary terms parsed for {cid}"
    groups = {}
    for term, definition in terms:
        groups.setdefault(term[0].upper(), []).append((term, definition))
    secs = []
    r = Renderer(cid, 1)
    letters = sorted(groups)
    # group letters into a handful of parts, like lesson parts
    chunks, cur, count = [], [], 0
    for letter in letters:
        cur.append(letter); count += len(groups[letter])
        if count >= 45:
            chunks.append(cur); cur, count = [], 0
    if cur:
        chunks.append(cur)
    for chunk in chunks:
        pages = []
        for letter in chunk:
            items = "\n".join(f"- **{t}** — {d}" for t, d in groups[letter])
            pages.append(r.render(f"### {letter}\n\n{items}"))
        title = f"Terms {chunk[0]}" + (f" to {chunk[-1]}" if len(chunk) > 1 else "")
        secs.append((f"terms-{chunk[0].lower()}", title, pages))
    if intro:
        secs[0][2].insert(0, r.render(intro.group(1)))
    page(OUT, cid, f"{cid}-glossary", f"{COURSES[cid]['title']} glossary", secs,
         dict(subs=[], packages=[], run=False, tests={},
              learn=f"About 10 minutes. Every term the {COURSES[cid]['title']} course defines, "
                    "in alphabetical order, each with the module where it is taught."), tpl)
    return len(terms)


def build_course(OUT, cid, tpl):
    C = COURSES[cid]
    src = os.path.join(SRC_ROOT, C["src"])
    plan = json.load(open(os.path.join(src, "plan.json"), encoding="utf8"))["modules"]
    assert len(plan) == 10 and sum(len(m["topics"]) for m in plan) == 40, f"{cid}: plan must be 10 modules / 40 topics"
    S = sources(src)
    # every [S..] mark in the rendered documents must resolve to a source entry,
    # and every figure a topic references must exist beside it
    docs = [os.path.join(src, "overview.md")]
    for m in plan:
        d = os.path.join(src, f"section-{m['section']}", f"module-{m['n']}")
        docs += [os.path.join(d, "projects.md")]
        if m["n"] % 2 == 0:
            docs.append(os.path.join(src, f"section-{m['section']}", "papers.md"))
        for t in m["topics"]:
            tp = os.path.join(d, f"topic-{t['n']}.md")
            docs.append(tp)
            for img in re.findall(r"\]\(images/(\S+?)\)", open(tp, encoding="utf8").read()):
                assert os.path.exists(os.path.join(d, "images", img)), f"{cid} m{m['n']}t{t['n']}: missing figure {img}"
    used = set()
    for dpath in docs:
        used |= set(re.findall(r"\[(S\d+)\]", open(dpath, encoding="utf8").read()))
    missing = sorted(used - set(S), key=lambda x: int(x[1:]))
    assert not missing, f"{cid}: source marks with no sources.md entry: {missing}"
    print(cid, "sources", len(S), "entries,", len(used), "cited")
    # figures: per-module (lesson pages) and flat (quiz pictures)
    for m in plan:
        d = os.path.join(src, f"section-{m['section']}", f"module-{m['n']}", "images")
        for dest in (os.path.join(OUT, cid, f"m{m['n']}"), os.path.join(OUT, cid, "img")):
            os.makedirs(dest, exist_ok=True)
            for f in glob.glob(os.path.join(d, "*.svg")):
                shutil.copy(f, dest)
    levels, n = [], 0
    for m in plan:
        les = []
        if m["n"] == 1:
            placement(OUT, cid, src, plan, S, tpl)
            les.append([0, "Placement test (optional)", f"{cid}-start", True])
        for t in m["topics"]:
            n += 1
            les.append([n, t["title"], f"{cid}-m{m['n']}-t{t['n']}", True])
            topic(OUT, cid, src, m, t, S, tpl)
        n += 1
        les.append([n, f"Module {m['n']}: projects and test", f"{cid}-m{m['n']}-end", True])
        end(OUT, cid, src, m, S, tpl)
        if m["n"] == 10:
            n += 1
            les.append([n, f"{C['title']} glossary", f"{cid}-glossary", True])
            print(cid, "glossary terms", glossary(OUT, cid, src, tpl))
        levels.append(dict(
            name=f"Level {m['n']} · {C['modules'][m['n'] - 1]}",
            about=f"Section {m['section']}, {C['sections'][m['section'] - 1]}. "
                  + ", ".join(t["title"] for t in m["topics"][:3]) + " and more.",
            lessons=les))
        print(cid, "module", m["n"], len(les), "lessons")
    desc = (C["blurb"] + " 10 modules and 40 lessons, with projects, papers and tests at every step. "
            "New course: final owner review and a real-student pilot are still pending, "
            "so wording and questions may change; no job or certificate is promised.")
    return dict(name=C["title"], desc=desc, levels=levels)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    OUT = argv[0] if argv else os.path.join(ROOT, "preview")
    only = argv[1:] or list(COURSES)
    assert all(c in COURSES for c in only), f"unknown course in {only}; known: {list(COURSES)}"
    os.makedirs(OUT, exist_ok=True)
    tpl = open(os.path.join(ROOT, "course/shared/page.html"), encoding="utf8").read()
    shutil.copy(os.path.join(ROOT, "course/shared/lesson.js"), os.path.join(OUT, "pf-lesson.js"))
    index_path = os.path.join(OUT, "courses.json")
    idx = json.load(open(index_path, encoding="utf8")) if os.path.exists(index_path) else {}
    for cid in only:  # other courses' entries/files are left untouched
        idx[cid] = build_course(OUT, cid, tpl)
    json.dump(idx, open(index_path, "w", encoding="utf8"), ensure_ascii=False)
    print("courses.json:", {k: sum(len(l["lessons"]) for l in v["levels"]) for k, v in idx.items()})


if __name__ == "__main__":
    main()
