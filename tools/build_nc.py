#!/usr/bin/env python3
"""Build site content for the new Python/Spark courses from ~/workspace/courses.
Output: content/nc/<course>/{index,module-1..10,glossary}.json, img/nc/<course>/*.svg
No question banks here (answers stay out of the public repo; see tools/upload_banks.py).
"""
import json, os, re, shutil, sys

SRC = os.path.expanduser('~/workspace/courses')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

COURSES = {
    'python': dict(src='python', title='Python',
        blurb='Python from your first program to CPython internals: 10 modules, 40 topics, 30 projects, tests at every step.',
        sections=['Foundations', 'Intermediate', 'Practitioner', 'Advanced', 'Mastery'],
        modules=['First programs', 'Decisions, loops and functions', 'Data structures and files',
                 'Modules, errors and testing', 'Classes and Pythonic tools', 'Standard library, typing and APIs',
                 'Async and performance', 'Packaging, databases and web APIs', 'CPython internals',
                 'Design, contributing and capstone']),
    'spark': dict(src='apache-spark', title='Apache Spark',
        blurb='Apache Spark with PySpark 4.3.0 from first principles to large-system design: 10 modules, 40 topics, 30 projects.',
        sections=['Foundations', 'Working with DataFrames', 'How Spark runs', 'Streaming, ML and production',
                  'Internals and mastery'],
        modules=['What Spark is', 'First DataFrames', 'Expressions and aggregation', 'Joins, windows and SQL',
                 'Lazy execution and shuffle', 'Partitioning, skew and tuning', 'Streaming and MLlib',
                 'Deployment, security and testing', 'Catalyst, Tungsten and RDDs', 'Design, cost and capstone']),
}

def read(p):
    with open(p, encoding='utf-8') as f:
        return f.read()

def glossary(path):
    out = []
    for line in read(path).splitlines():
        m = re.match(r'- \*\*(.+?)\*\* — (.+)', line.strip()) or \
            re.match(r'\*\*(.+?)\.\*\* (.+)', line.strip())
        if m:
            out.append({'term': m.group(1), 'def': m.group(2)})
    return out

def main():
    for cid, C in COURSES.items():
        src = os.path.join(SRC, C['src'])
        plan = json.load(open(os.path.join(src, 'plan.json')))
        outdir = os.path.join(ROOT, 'content', 'nc', cid)
        imgdir = os.path.join(ROOT, 'img', 'nc', cid)
        os.makedirs(outdir, exist_ok=True)
        os.makedirs(imgdir, exist_ok=True)
        sections = []
        imgs = 0
        for s in range(1, 6):
            mods = []
            for m in plan['modules']:
                if m['section'] != s:
                    continue
                n = m['n']
                mdir = os.path.join(src, f'section-{s}', f'module-{n}')
                topics = []
                for t in m['topics']:
                    md = re.sub(r'^# [^\n]*\n+', '', read(os.path.join(mdir, f"topic-{t['n']}.md")), count=1)
                    topics.append({'n': t['n'], 'title': t['title'], 'md': md})
                projects = read(os.path.join(mdir, 'projects.md'))
                json.dump({'n': n, 'title': C['modules'][n - 1], 'topics': topics,
                           'projects_md': projects},
                          open(os.path.join(outdir, f'module-{n}.json'), 'w'),
                          ensure_ascii=False)
                mods.append({'n': n, 'title': C['modules'][n - 1],
                             'topics': [{'n': t['n'], 'title': t['title']} for t in m['topics']]})
                idir = os.path.join(mdir, 'images')
                if os.path.isdir(idir):
                    for f in os.listdir(idir):
                        if f.endswith('.svg'):
                            shutil.copy(os.path.join(idir, f), os.path.join(imgdir, f))
                            imgs += 1
            papers = read(os.path.join(src, f'section-{s}', 'papers.md'))
            sections.append({'n': s, 'title': C['sections'][s - 1], 'modules': mods,
                             'papers_md': papers})
        index = {'id': cid, 'title': C['title'], 'blurb': C['blurb'],
                 'overview_md': read(os.path.join(src, 'overview.md')), 'sections': sections}
        json.dump(index, open(os.path.join(outdir, 'index.json'), 'w'), ensure_ascii=False)
        g = glossary(os.path.join(src, 'glossary.md'))
        json.dump(g, open(os.path.join(outdir, 'glossary.json'), 'w'), ensure_ascii=False)
        print(cid, 'sections', len(sections), 'glossary', len(g), 'svgs', imgs)

if __name__ == '__main__':
    main()
