"""Open every screen of the app as a sample student; fails on any script error. Run before each release: python3 tests/app_test.py"""
import json, sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from appmock import app
with app() as pg:
    go = lambda h, sel='#main > *': (pg.goto(pg.base + '/#/' + h), pg.wait_for_selector(sel), pg.wait_for_timeout(250))
    for h in 'home courses course/python course/ds course/ai course/ml course/mle projects library library/books news video lab progress profile lesson/ds-1-1 lesson/ml-1-3 lesson/mle-2-1 nosuch study/nosuch'.split(): go(h)
    assert 'not found' in pg.locator('#main').inner_text().lower()
    # original lessons: still there, one tap away, and still move part by part
    go('course/ml'); assert 'Placement test' in pg.locator('#main').inner_text() and 'Short lessons' not in pg.locator('#main').inner_text()  # new ML full course, like DS/AI
    go('lesson/ds-1-1', '.stepper'); pg.click('.step:not([hidden]) [data-go="1"]'); assert 'Part 2' in pg.locator('#stepname').inner_text()
    # new Data Science full lessons (Deep Learning display, server banks): pages, browser Back, code, next lesson
    go('course/ds'); assert 'Placement test' in pg.locator('#main').inner_text() and 'Short lessons' not in pg.locator('#main').inner_text()
    go('study/ds-sql', '#study .pager'); pg.wait_for_timeout(300); assert 'ds-m4-t1' in pg.url  # old slug redirects to nearest new lesson
    pg.click('.outline a[data-sec=how-it-works]'); pg.wait_for_timeout(300)
    pg.click('.nx:visible'); assert 'Page 2' in pg.locator('.pageno:visible').inner_text(); pg.go_back(); pg.wait_for_timeout(300); assert 'Page 1' in pg.locator('.pageno:visible').inner_text()
    go('study/ds-m1-t1', '#study .pager'); pg.click('.outline a[data-sec=code]'); pg.wait_for_timeout(300)
    pg.click('.run:visible'); pg.wait_for_function("()=>[...document.querySelectorAll('.out')].some(o=>o.textContent.includes('mean wait: 19.0'))", timeout=30000)
    pg.click('.outline a[data-sec=test]'); pg.click('#nextlesson a'); pg.wait_for_function("()=>document.querySelector('#study h1')?.textContent==='From a request to an answerable question'"); pg.wait_for_selector('#study .pager')
    pg.goto(pg.base + '/preview/ds-m1-t1.html'); pg.wait_for_selector('#study .pager'); assert pg.url.endswith('/#/study/ds-m1-t1')   # direct links lead into the app
    # new Artificial Intelligence full lessons (Deep Learning display, server banks, no old slugs)
    go('course/ai'); assert 'Placement test' in pg.locator('#main').inner_text() and 'Short lessons' not in pg.locator('#main').inner_text()
    assert 'owner review' in pg.locator('#main').inner_text() and 'pilot' in pg.locator('#main').inner_text()
    go('study/ai-m1-t2', '#study .pager'); pg.click('.outline a[data-sec=code]'); pg.wait_for_timeout(300)
    assert pg.locator('.run:visible').count() >= 1, 'ai code should be runnable'
    pg.goto(pg.base + '/preview/ai-m1-t1.html'); pg.wait_for_selector('#study .pager'); assert pg.url.endswith('/#/study/ai-m1-t1')
    # new Machine Learning full lessons (Deep Learning display, server banks, old slugs redirect)
    go('course/ml'); assert 'owner review' in pg.locator('#main').inner_text() and 'pilot' in pg.locator('#main').inner_text()
    go('study/ml-tree', '#study .pager'); pg.wait_for_timeout(300); assert 'ml-m4-t1' in pg.url  # old slug redirects to nearest new lesson
    go('study/ml-m1-t1', '#study .pager'); pg.click('.outline a[data-sec=code]'); pg.wait_for_timeout(300)
    assert pg.locator('.ex.lab .run').count() >= 3, 'ml code should be runnable'  # boxes sit on later Code pages, not the first
    pg.goto(pg.base + '/preview/ml-m1-t1.html'); pg.wait_for_selector('#study .pager'); assert pg.url.endswith('/#/study/ml-m1-t1')
    assert not pg.errs, pg.errs; print('all screens fine')
