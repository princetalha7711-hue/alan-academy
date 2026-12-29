"""Open every screen of the app as a sample student; fails on any script error. Run before each release: python3 tests/app_test.py"""
import json, sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from appmock import app
with app() as pg:
    go = lambda h, sel='#main > *': (pg.goto(pg.base + '/#/' + h), pg.wait_for_selector(sel), pg.wait_for_timeout(250))
    for h in 'home courses course/python course/ds course/ml course/mle projects library library/books news video lab progress profile lesson/ds-1-1 lesson/ml-1-3 lesson/mle-2-1 nosuch study/nosuch'.split(): go(h)
    assert 'not found' in pg.locator('#main').inner_text().lower()
    # original lessons: still there, one tap away, and still move part by part
    go('course/ds'); pg.click('[data-ed=short]'); assert pg.locator('a[href="#/lesson/ds-1-1"]').last.is_visible()
    go('lesson/ds-1-1', '.stepper'); pg.click('.step:not([hidden]) [data-go="1"]'); assert 'Part 2' in pg.locator('#stepname').inner_text()
    # full lesson: pages, browser Back, code, then straight on to the next lesson without a reload
    go('study/ds-sql', '#study .pager'); pg.click('.nx:visible'); assert 'Page 2' in pg.locator('.pageno:visible').inner_text(); pg.go_back(); pg.wait_for_timeout(300); assert 'Page 1' in pg.locator('.pageno:visible').inner_text()
    pg.click('.run:visible'); pg.wait_for_function("()=>document.querySelector('#why .out').textContent.includes('metformin')")
    pg.click('.outline a[data-sec=project]'); pg.click('#nextlesson a'); pg.wait_for_function("()=>document.querySelector('#study h1')?.textContent==='Principal component analysis'"); pg.wait_for_selector('#study .pager')
    pg.click('.run:visible'); pg.wait_for_function("()=>document.querySelector('#why .out').textContent.includes('share of variation')")
    # a finished lesson is saved to the account and shown green on the course page
    st = {'quiz': {f'q{i}': 1 for i in range(40)}, 'project': True, 'read': {s: [1] * 20 for s in ('why', 'mistakes', 'summary')}, 'tests': {k: {'passed': True, 'attempts': [], 'fails': 0, 'lockUntil': 0} for k in ('cov', 'directions', 'compute', 'choose', 'read', 'examA', 'examB')}}
    pg.evaluate("s=>localStorage.setItem('aa-ds-ds-pca',s)", json.dumps(st)); pg.reload(); pg.wait_for_selector('#study .pager'); pg.wait_for_timeout(400)
    assert '100' in pg.locator('#readpct').inner_text(), pg.locator('#readtxt').inner_text()
    assert any(r['lesson_id'] == 'study:ds-pca' and r['status'] == 'completed' for r in json.loads(pg.evaluate("localStorage.getItem('mockprog')")))
    go('course/ds'); assert pg.locator('a[href="#/study/ds-pca"] .ix.done').count()
    pg.keyboard.press('/'); pg.fill('#q', 'principal component'); assert pg.locator('#qr a[href="#/study/ds-pca"]').count(); pg.keyboard.press('Escape')
    pg.goto(pg.base + '/preview/ds-viz.html'); pg.wait_for_selector('#study .pager'); assert pg.url.endswith('/#/study/ds-viz')   # old links lead into the app
    assert not pg.errs, pg.errs; print('all screens fine')
