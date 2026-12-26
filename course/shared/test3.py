"""Sit one topic test, both exams and check the saved progress, inside the real app. usage: test3.py <slug> <topic>"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tests'))
from appmock import app
slug, sub = sys.argv[1:3]
with app(1280, 900) as pg:
    def answer(root):
        pg.wait_for_selector(f'{root} .nextq', timeout=60000); qs = pg.evaluate('()=>window.__lastTest')
        for q in qs:
            if q['kind'] == 'mcq': pg.locator(f'{root} .choice[data-j="{q["a"]}"]').click()
            else: pg.locator(f'{root} .card .ed').fill(q['solution'])
            pg.click(f'{root} .nextq'); pg.wait_for_timeout(60)
        pg.wait_for_selector(f'{root} .score', timeout=60000); s = pg.locator(f'{root} .score').inner_text(); print(root, s); return s == '100%'
    def goto(sec):
        pg.click(f'.outline a[data-sec="{sec}"]'); pg.wait_for_timeout(150)
    pg.goto(f'{pg.base}/#/study/{slug}'); pg.wait_for_selector('#study .pager'); goto(sub)
    while not pg.locator(f'#{sub} .subtest:visible').count(): pg.click(f'#{sub} .nx')
    pg.click(f'#{sub} .subtest input[value="10"]'); pg.click(f'#{sub} .subtest .go'); ok = answer(f'#{sub} .subtest')
    goto('exam'); pg.click('.exA input[value="15"]'); pg.click('.exA .go'); ok &= answer('.exA'); pg.click('.exB .go'); ok &= answer('.exB')
    green = pg.locator('.outline a.read').count(); print('green parts:', green, '|', pg.locator('#readtxt').inner_text(), '| errors', pg.errs)
    sys.exit(not (ok and green >= 2 and not pg.errs))
