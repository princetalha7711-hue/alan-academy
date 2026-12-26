"""Walk every page of full lessons inside the real app, on a phone and a laptop, signed in as a sample student.
usage: walk.py [phone|laptop] [slug ...]   (no slug = all lessons). Build into preview/ first: cd course && python3 build.py ../preview"""
import json, pathlib, sys
R = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'tests'))
from appmock import app
idx = json.loads((R / 'preview/courses.json').read_text()); args = sys.argv[1:]; only = args.pop(0) if args[:1] in (['phone'], ['laptop']) else None; slugs = args or [x[2] for c in idx.values() for l in c['levels'] for x in l['lessons'] if x[3]]
bad = 0
for w, h in [x for x, k in (((390, 800), 'phone'), ((1366, 768), 'laptop')) if only in (None, k)]:
    with app(w, h) as pg:
        for slug in slugs:
            pg.goto(f'{pg.base}/#/study/{slug}'); pg.reload(); pg.wait_for_selector('#study .pager'); issues, n = [], 0
            while True:
                i = pg.evaluate("""()=>{const pageEl=[...document.querySelectorAll('#study .page')].find(p=>p.offsetParent),vw=document.documentElement.clientWidth;
                  const wide=[...pageEl.querySelectorAll('*')].filter(e=>{const r=e.getBoundingClientRect();return r.width>0&&r.right>vw+1&&!e.closest('pre,.tablewrap,.stage,.data,.out,.figure')}).map(e=>e.tagName+'.'+e.className);
                  const small=[...document.querySelectorAll('#study button')].filter(e=>e.offsetParent&&e.offsetHeight<36).map(e=>e.textContent.trim().slice(0,20));
                  return {sec:pageEl.closest('section').id,side:document.documentElement.scrollWidth>vw,wide:wide.slice(0,3),small:small.slice(0,3),raw:/\\*\\*\\S[^*]*\\S\\*\\*|```|\\|---/.test([...pageEl.querySelectorAll('p,li,td,.q')].map(e=>[...e.childNodes].filter(c=>c.nodeType===3).map(c=>c.data).join('')).join(' '))}}""")
                n += 1; probs = [k for k in ('side', 'wide', 'small', 'raw') if i[k]]
                if probs: issues.append((i['sec'], n, {k: i[k] for k in probs}))
                nx = pg.locator('section:not([hidden]) .pager .nx')
                if not nx.count(): break
                nx.evaluate('b=>b.click()')   # no wait for the scroll animation
            if not pg.locator('#nextlesson').is_visible(): issues.append('no next-lesson button')
            bad += bool(issues or pg.errs); print(w, slug, n, 'pages', issues[:4] or 'ok', pg.errs[:3] or '', flush=True); pg.errs.clear()
print('ALL GOOD' if not bad else f'{bad} lessons with problems'); sys.exit(bool(bad))
