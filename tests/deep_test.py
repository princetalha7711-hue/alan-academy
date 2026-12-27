"""Deep Learning lessons inside the real app: runs every code box in order, answers the quick checks and passes each test. usage: deep_test.py [slug ...]"""
import json, pathlib, sys
from appmock import app, ROOT
idx = json.loads((ROOT / 'preview/courses.json').read_text())['dl']; slugs = sys.argv[1:] or [x[2] for l in idx['levels'] for x in l['lessons'] if x[3]]; bad = 0
with app(1280, 900) as pg:
    for s in slugs:
        pg.goto(f'{pg.base}/#/study/{s}'); pg.evaluate('localStorage.clear()'); pg.reload(); pg.wait_for_selector('#study .pager'); note = []
        n = pg.locator('.ex[data-k]').count()
        for k in range(n):
            pg.evaluate("k=>document.querySelectorAll('.ex[data-k]')[k].querySelector('.run').click()", k)
            pg.wait_for_function("k=>{const e=document.querySelectorAll('.ex[data-k]')[k];return !e.querySelector('.run').disabled}", arg=k, timeout=180000)
            r = pg.evaluate("k=>{const e=document.querySelectorAll('.ex[data-k]')[k],o=e.querySelector('.out'),l=e.nextElementSibling,w=l&&l.classList.contains('outlabel')?l.nextElementSibling.textContent:null;return [o.textContent,w,'err' in e.dataset]}", k)
            f = lambda t: ' '.join(' '.join(x for x in (t or '').split('\n') if 'RuntimeWarning' not in x).split())
            if r[1] is not None and f(r[0]) != f(r[1]): note.append((k, r[0][-160:], r[1][-160:]))
        q = pg.evaluate("()=>{let w=0;document.querySelectorAll('#study .quiz').forEach(e=>{const d=JSON.parse(e.dataset.q);e.querySelector(`.opt[data-i=\"${d.a}\"]`).click();if(!e.querySelector('.why').textContent.startsWith('Right'))w++});return [document.querySelectorAll('#study .quiz').length,w]}")
        res = []
        for t in pg.evaluate("()=>[...document.querySelectorAll('.subtest')].map(e=>e.dataset.sub)"):
            seen = set()
            for rnd in range(3):
                pg.evaluate("t=>document.querySelector(`.subtest[data-sub=${t}] .go`).click()", t); qs = pg.evaluate('()=>window.__lastTest')
                if len({x['key'] for x in qs} | seen) != len(seen) + len(qs): note.append(f'{t}: a question came back in try {rnd + 1}')
                seen |= {x['key'] for x in qs}
                for x in qs: pg.evaluate("([t,a])=>{const r=document.querySelector(`.subtest[data-sub=${t}]`);r.querySelector(`.choice[data-j=\"${a}\"]`).click();r.querySelector('.nextq').click()}", [t, x['a']])
                pg.wait_for_function("t=>document.querySelector(`.subtest[data-sub=${t}] .score`)", arg=t); res.append(pg.evaluate("t=>document.querySelector(`.subtest[data-sub=${t}] .score`).textContent", t)); pg.evaluate("t=>document.querySelector(`.subtest[data-sub=${t}] .done`).click()", t)
        im = pg.evaluate("async()=>{let b=[];for(const i of document.querySelectorAll('#study img')){i.loading='eager';try{await i.decode()}catch(e){b.push(i.src)}}return b}")
        if any(x != '100%' for x in res) or q[1] or im or pg.errs: note.append((res, q, im, pg.errs))
        bad += bool(note); print(s, n, 'boxes', q[0], 'checks', res, note or 'ok', flush=True); pg.errs.clear()
print('ALL GOOD' if not bad else f'{bad} lessons with problems'); sys.exit(bool(bad))
