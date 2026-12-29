"""Walk the Python/Spark full lessons (the Deep Learning display) as a sample student.

Run: python3 tests/nc_test.py  (needs playwright + chromium, like app_test.py)
The quiz API is faked here; api/course.js itself is tested by tests/course_api_test.mjs.
Checks: catalogue, DL-style course pages, placement/topic/module-end/glossary
lessons, server-test start/submit inside a lesson, old #/ncourse redirects,
old nc: progress recognised, no raw markers / broken images / phone overflow,
and that a Deep Learning lesson still loads after the shared-engine change.
"""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from appmock import app

IMG = {'python': 'async-foundations.svg', 'spark': 'aqe-replan-loop.svg'}
starts = []

def fake_api(route):
    body = json.loads(route.request.post_data or '{}')
    if body.get('action') == 'start':
        starts.append(body)
        n = body.get('count') or 3
        course = (body.get('bank') or 'python').split(':')[0]
        qs = [{'id': f'q{i}', 'question': f'Question {i}: what does this print?\n\n```python\nx = {i}\nprint(x)\n```',
               'options': ['one', 'two', 'three', 'four'],
               'image': IMG.get(course) if i == 0 else None} for i in range(n)]
        route.fulfill(json={'sitting': 'fake', 'bank': body.get('bank'), 'title': 'Test',
                            'pass_pct': 80, 'total': n, 'questions': qs})
    else:
        n = len(body.get('answers') or {})
        route.fulfill(json={'score': n, 'total': n, 'pct': 100, 'passed': True,
                            'results': [{'id': f'q{i}', 'correct': True, 'correct_answer': 'one',
                                         'explanation': 'Because.', 'why_others_are_wrong': 'No.'}
                                        for i in range(n)]})

def overflow(pg):
    return pg.evaluate("()=>document.documentElement.scrollWidth - document.documentElement.clientWidth")

def walk(width, height, scheme='light'):
    with app(width=width, height=height) as pg:
        pg.emulate_media(color_scheme=scheme)
        pg.route('**/api/course', fake_api)
        pg.goto(pg.base + '/#/home')
        pg.evaluate("""()=>localStorage.setItem('mockprog', JSON.stringify([
          {lesson_id:'nc:python:m1:t1',status:'completed',score:100,updated_at:'2026-12-29'},
          {lesson_id:'nc:python:m1:t1:test',status:'completed',score:90,updated_at:'2026-12-29'},
          {lesson_id:'nc:spark:m2:module',status:'completed',score:85,updated_at:'2026-12-29'}]))""")
        pg.reload(); pg.wait_for_timeout(600)
        go = lambda h: (pg.goto(pg.base + '/#/' + h), pg.wait_for_selector('#main > *'), pg.wait_for_timeout(500))
        go('courses'); assert 'Python' in pg.locator('#main').inner_text()
        assert 'Python Foundations' not in pg.locator('#main').inner_text()
        for course in ('python', 'spark'):
            go(f'course/{course}')
            txt = pg.locator('#main').inner_text()
            assert 'Full lesson' in txt and 'Placement test' in txt and 'Glossary' in txt, course
            assert 'owner review' in txt and 'pilot' in txt, ('honest status', course)
            assert 'Short lessons' not in txt, course
            assert overflow(pg) <= 1, ('course page overflow', course, width)
            go(f'study/{course}-start')
            assert pg.locator('.subtest').count() == 4
            assert 'About this course' in pg.locator('#main').inner_text()
            go(f'study/{course}-m1-t1')
            txt = pg.locator('#main').inner_text()
            assert ':::' not in txt and 'What you will learn' in txt
            assert pg.locator('#study .callout').count() >= 3
            assert pg.locator('#study figure.figure img').count() >= 1
            assert pg.locator('.subtest[data-sub=review]').count() == 1
            assert pg.locator('.subtest[data-sub=test]').count() == 1
            assert pg.locator('a[href$="-glossary"]').count() >= 1
            broken = pg.evaluate("""async()=>{let b=[];for(const i of document.querySelectorAll('#study img')){
              i.loading='eager';try{await i.decode()}catch(e){b.push(i.src)}}return b}""")
            assert not broken, broken
            assert overflow(pg) <= 1, ('topic overflow', course, width)
            go(f'study/{course}-m2-end')
            assert pg.locator('.subtest[data-sub=mtest]').count() == 1
            assert pg.locator('.subtest[data-sub=stest]').count() == 1
            assert 'Module projects' in pg.locator('#main').inner_text()
            go(f'study/{course}-glossary')
            assert pg.locator('#study li').count() > 50, 'glossary terms missing'
        go('course/python')
        assert '1 of 40' in pg.locator('#main').inner_text(), pg.locator('#main').inner_text()[:600]
        go('study/python-m1-t1')
        assert 'Completed' in pg.locator('#main').inner_text()
        pg.evaluate("()=>document.querySelector('.outline a[data-sec=test]').click()")
        pg.wait_for_timeout(300)
        pg.locator('.subtest[data-sub=test] .go').click()
        pg.wait_for_selector('.subtest[data-sub=test] .choice')
        assert starts and starts[-1].get('bank') == 'python:m1:t1:test' and starts[-1].get('count') == 10, starts[-1:]
        assert pg.locator('.subtest[data-sub=test] pre.data').count() >= 1, 'code fence not drawn'
        for _ in range(10):
            pg.locator('.subtest[data-sub=test] .choice').first.click()
            pg.locator('.subtest[data-sub=test] .nextq').click()
            pg.wait_for_timeout(120)
        pg.wait_for_selector('.subtest[data-sub=test] .score')
        assert '100%' in pg.locator('.subtest[data-sub=test]').inner_text()
        assert 'Right answer' in pg.locator('.subtest[data-sub=test]').inner_text()
        for old, want in [('ncourse/python', 'course/python'),
                          ('ncourse/spark/topic/2/3', 'study/spark-m2-t3'),
                          ('ncourse/python/glossary', 'study/python-glossary'),
                          ('ncourse/spark/placement', 'study/spark-start'),
                          ('ncourse/python/quiz/python:m2:module', 'study/python-m2-end'),
                          ('ncourse/spark/quiz/spark:s1:section', 'study/spark-m2-end')]:
            go(old); pg.wait_for_timeout(300)
            assert want in pg.url, (old, pg.url)
        go('study/dl-m1-t1')
        assert pg.locator('.subtest').count() >= 1
        assert not pg.errs, pg.errs
        print(f'python/spark full lessons fine at {width}px {scheme}')

walk(390, 844)
walk(390, 844, 'dark')
walk(1366, 768)
print('ALL GOOD')
