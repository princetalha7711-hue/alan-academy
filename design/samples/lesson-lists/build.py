import re, html, json, sys
sys.path.insert(0, '.')

def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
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
            if lang == "python": out.append(f'<div class="ex"><div class="exbar"><span>Python</span><button class="run">Run</button></div><pre class="code">{src}</pre><pre class="out" hidden></pre></div>')
            else: out.append(f'<pre class="code plain">{src}</pre>')
            i = j + 1; continue
        if l.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"): rows.append(lines[i]); i += 1
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows if not re.match(r"^\|[-| ]+\|$", r)]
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

SUBS = ["create", "index", "slice", "change", "add", "remove", "search", "sort", "copy", "loop", "nested"]
def sections(path, paged=True):
    s = open(path).read(); res = []
    for part in re.split(r"^=== ", s, flags=re.M)[1:]:
        head, body = part.split("\n", 1); sid, title = [x.strip() for x in head.split("|")]
        pages = [md(p) for p in re.split(r"^---$", body, flags=re.M) if p.strip()] if paged else [md(body)]
        if sid in SUBS: pages.append(f'<div class="subtest" data-sub="{sid}"></div>')
        res.append((sid, title, pages))
    return res

lesson = sections("content.md"); plan = sections("plan.md", False)
from project import PROJECT_TESTS
drills_src = open("drills.py").read().split('if __name__ == "__main__":')[0] + "\n" + open("questions.py").read().split('if __name__ == "__main__":')[0]
tpl = open("page.html").read()
nav = "".join(f'<a href="#{sid}" data-sec="{sid}"><span class="tick"></span>{html.escape(t)}</a>' for sid, t, _ in lesson)
body = "".join(f'<section id="{sid}" data-title="{html.escape(t)}" hidden><h2>{html.escape(t)}</h2>' + "".join(f'<div class="page" hidden>{p}</div>' for p in pages) + '</section>' for sid, t, pages in lesson)
planb = "".join(f'<section><h2>{html.escape(t)}</h2>{pages[0]}</section>' for sid, t, pages in plan)
starter = '''def arrive(queue, name):
    pass

def urgent(queue, name):
    pass

def call_next(queue):
    pass

def leave(queue, name):
    pass

def position(queue, name):
    pass

def busiest_hour(arrivals):
    pass
'''
tpl = tpl.replace('<script src="lesson.js"></script>', '<script>' + open("lesson.js").read() + '</script>')
out = (tpl.replace("__NAV__", nav).replace("__BODY__", body).replace("__PLAN__", planb)
       .replace("__DRILLS__", json.dumps(drills_src)).replace("__TESTS__", json.dumps(PROJECT_TESTS)).replace("__STARTER__", json.dumps(starter)))
open("index.html", "w").write(out); print(len(out))
