# Builds api/_bookdata.js: short passages from openly licensed books that Alan may quote with credit.
import json, re, glob, os, sys
SRC = '/home/claude/booksrc'  # clones of d2l-ai/d2l-en, harvard-edge/cs249r_book, AllenDowney/ThinkPython, AllenDowney/ThinkStats, jakevdp/PythonDataScienceHandbook, nltk/nltk_book, apache/spark (docs)
OUT = os.path.join(os.path.dirname(__file__), '..', 'api', '_bookdata.js')
MAX = 1500  # characters per passage

def clean(t):
    t = re.sub(r'```.*?```', ' ', t, flags=re.S)                 # code blocks
    t = re.sub(r'~~~.*?~~~', ' ', t, flags=re.S)
    t = re.sub(r'<!--.*?-->', ' ', t, flags=re.S)
    t = re.sub(r'!\[[^\]]*\]\([^)]*\)(\{[^}]*\})?', ' ', t)          # images
    t = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', t)                   # links -> text
    t = re.sub(r'\{%.*?%\}|\{\{.*?\}\}', ' ', t, flags=re.S)        # liquid
    t = re.sub(r':(label|eqlabel|numref|cite|ref|width|begin_tab|end_tab)[^\s]*', ' ', t)
    t = re.sub(r'<[^>]+>', ' ', t)                                  # html
    t = re.sub(r'\[\*\*(.*?)\*\*\]', r'\1', t)                         # d2l [**bold**] marks
    t = re.sub(r'^:::.*$', '', t, flags=re.M)                       # quarto divs
    t = re.sub(r'\{[#.][^}]*\}', '', t)                             # quarto attrs
    t = re.sub(r'@(fig|tbl|sec|eq|lst)-[\w-]+', '', t)
    t = re.sub(r'[ \t]+', ' ', t)
    t = re.sub(r'\n{3,}', '\n\n', t)
    return t.strip()

def split(text, heading_re):
    """Yield (heading, body) blocks split at headings."""
    head, buf = '', []
    for line in text.split('\n'):
        m = heading_re.match(line)
        if m:
            if buf: yield head, '\n'.join(buf)
            head, buf = re.sub(r'\[\*\*(.*?)\*\*\]', r'\1', re.sub(r'\s*\{[#.][^}]*\}', '', m.group(1))).strip(), []
        else: buf.append(line)
    if buf: yield head, '\n'.join(buf)

def chunks(book, chapter, url, text, heading_re=re.compile(r'^#{1,4}\s+(.*)')):
    out = []
    text = re.sub(r'(?ms)^\s*(```|~~~).*?^\s*\1\s*$', ' ', text)                  # code first, so '# comments' are not headings
    text = '\n'.join(l for l in text.split('\n') if not re.search(r'[│└┌─┐┘├]{2}', l))   # box drawings
    for head, body in split(text, heading_re):
        body = clean(body)
        paras = [p.strip() for p in body.split('\n\n') if len(p.strip()) > 40]
        cur = ''
        for p in paras:
            if len(cur) + len(p) > MAX and cur:
                out.append({'b': book, 'c': chapter, 's': head, 'u': url, 't': cur}); cur = ''
            cur = (cur + '\n\n' + p).strip()[:MAX * 2]
        if len(cur) > 200: out.append({'b': book, 'c': chapter, 's': head, 'u': url, 't': cur})
    return out

def nb_text(path):
    nb = json.load(open(path))
    return '\n\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'markdown')

def title_of(text, fallback):
    m = re.search(r'^#\s+(.*)', text, flags=re.M)
    return clean(m.group(1)) if m else fallback

P = []
# Dive into Deep Learning (CC BY-SA 4.0)
for f in sorted(glob.glob(f'{SRC}/d2l-en/chapter_*/*.md')):
    if 'installation' in f: continue
    t = open(f).read(); rel = os.path.relpath(f, f'{SRC}/d2l-en')[:-3]
    P += chunks('d2l', title_of(t, rel), f'https://d2l.ai/{rel}.html', t)
# Machine Learning Systems, volume I (text CC BY-NC-ND 4.0)
for f in sorted(glob.glob(f'{SRC}/cs249r_book/books/vol1/[0-9]*/[0-9]*.qmd')):
    t = open(f).read(); t = re.sub(r'^---.*?---', '', t, flags=re.S)
    P += chunks('mlsys', title_of(t, os.path.basename(f)), 'https://mlsysbook.ai/vol1/', t)
# Think Python 3e and Think Stats 3e (text CC BY-NC-SA 4.0)
for book, d, site in [('thinkpython', 'ThinkPython/chapters', 'ThinkPython'), ('thinkstats', 'ThinkStats/nb', 'ThinkStats')]:
    for f in sorted(glob.glob(f'{SRC}/{d}/chap[0-9]*.ipynb')):
        t = nb_text(f); n = os.path.basename(f)[:-6]
        P += chunks(book, title_of(t, n), f'https://allendowney.github.io/{site}/{n}.html', t)
# Python Data Science Handbook (text CC BY-NC-ND 3.0)
for f in sorted(glob.glob(f'{SRC}/PythonDataScienceHandbook/notebooks/[0-9]*.ipynb')):
    t = nb_text(f); n = os.path.basename(f)[:-6]
    if n.endswith('-Preface') or n.endswith('Index'): continue
    P += chunks('pdsh', title_of(t, n), f'https://jakevdp.github.io/PythonDataScienceHandbook/{n}.html', t)
# Natural Language Processing with Python (CC BY-NC-ND 3.0 US); reStructuredText headings are underlined
NLTK = dict(ch01='Language Processing and Python', ch02='Accessing Text Corpora and Lexical Resources', ch03='Processing Raw Text', ch04='Writing Structured Programs', ch05='Categorizing and Tagging Words', ch06='Learning to Classify Text', ch07='Extracting Information from Text', ch08='Analyzing Sentence Structure', ch09='Building Feature Based Grammars', ch10='Analyzing the Meaning of Sentences', ch11='Managing Linguistic Data', ch12='Afterword')
rst_head = re.compile(r'^(?!\s)([A-Z0-9][^\n]{3,80})$')
for f in sorted(glob.glob(f'{SRC}/nltk_book/book/ch[0-9][0-9].rst')):
    raw = open(f).read()
    raw = re.sub(r'^\.\. .*$', '', raw, flags=re.M)                    # directives
    raw = re.sub(r'^\s*>>>.*$|^\s*\.\.\..*$', '', raw, flags=re.M)    # doctest code
    raw = re.sub(r'(\n[^\n]+)\n[=\-~^`]{4,}\n', lambda m: '\n## ' + m.group(1).strip() + '\n', raw)
    raw = re.sub(r'`([^`]+)`_?', r'\1', raw)
    n = os.path.basename(f)[:-4]
    if n not in NLTK: continue
    P += chunks('nltk', NLTK[n], f'https://www.nltk.org/book/{n}.html', raw)
# Apache Spark documentation (Apache 2.0): the guides students need
for f in sorted(glob.glob(f'{SRC}/spark/docs/*.md')):
    n = os.path.basename(f)[:-3]
    if not re.match(r'(rdd-programming|sql-|ml-|mllib-|structured-streaming|tuning|cluster-overview|configuration|quick-start|job-scheduling|submitting)', n): continue
    t = open(f).read(); t = re.sub(r'^---.*?---', '', t, flags=re.S)
    P += chunks('spark', title_of(t, n.replace('-', ' ')), f'https://spark.apache.org/docs/latest/{n}.html', t)

P = [p for p in P if len(re.findall(r'[A-Za-z]{3,}', p['t'])) > 30]
from collections import Counter
print(len(P), 'passages', Counter(p['b'] for p in P), sum(len(p['t']) for p in P) // 1000, 'k chars', file=sys.stderr)
with open(OUT, 'w') as fh:
    fh.write('// Generated by the book builder: passages from openly licensed books that Alan may quote with credit.\n')
    fh.write('// Sources and licences: see BOOK_SOURCES in api/_booksearch.js. Do not edit by hand.\n')
    fh.write('export default ' + json.dumps(P, ensure_ascii=False, separators=(',', ':')) + ';\n')
