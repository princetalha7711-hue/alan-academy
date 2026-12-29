"""Walk the new Python/Spark course screens (js/ncourse.js) as a sample student.
Run: python3 tests/nc_test.py  (needs playwright + chromium, like app_test.py)
The quiz API is faked here; api/course.js itself is tested by tests/course_api_test.mjs."""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from appmock import app

def fake_api(route):
    body = json.loads(route.request.post_data or '{}')
    if body.get('action') == 'start':
        qs = [{'id': f'q{i}', 'question': f'Question {i}: what is `x`?',
               'options': ['one', 'two', 'three', 'four']} for i in range(3)]
        route.fulfill(json={'sitting': 'fake', 'bank': body.get('bank'), 'title': 'Test',
                            'pass_pct': 80, 'questions': qs})
    else:
        route.fulfill(json={'score': 3, 'total': 3, 'pct': 100, 'passed': True,
                            'results': [{'id': f'q{i}', 'correct': True, 'correct_answer': 'one',
                                         'explanation': 'Because.', 'why_others_are_wrong': 'No.'}
                                        for i in range(3)]})

with app(width=390, height=844) as pg:  # phone width
    pg.route('**/api/course', fake_api)
    go = lambda h: (pg.goto(pg.base + '/#/' + h), pg.wait_for_selector('#main > *'), pg.wait_for_timeout(400))
    go('courses'); assert 'Python' in pg.locator('#main').inner_text()
    assert 'Python Foundations' not in pg.locator('#main').inner_text()
    for course in ('python', 'spark'):
        go(f'course/{course}')
        txt = pg.locator('#main').inner_text()
        assert 'Module 10' in txt and 'placement' in txt.lower(), course
        go(f'ncourse/{course}/topic/1/1')
        txt = pg.locator('#main').inner_text()
        assert ':::' not in txt, 'raw box marker visible'
        assert '[S' not in txt.split('Sources')[0], 'source mark visible'
        assert pg.locator('#main img').count() >= 1, 'diagram missing'
        assert pg.locator('a[href*="glossary"]').count() >= 1, 'glossary link missing'
        go(f'ncourse/{course}/glossary')
        assert pg.locator('#main').inner_text().count('\n') > 20
        go(f'ncourse/{course}/quiz/{course}:m1:t1:test')
        pg.wait_for_selector('input[type=radio]')
        for i in range(3):
            pg.locator(f'input[name=nc-q-{i}]').first.check()
        pg.locator('button:has-text("Submit")').first.click()
        pg.wait_for_timeout(600)
        assert '100' in pg.locator('#main').inner_text(), pg.locator('#main').inner_text()[:400]
    go('ncourse/python/placement')
    pg.wait_for_timeout(600)
    assert 'placement' in pg.locator('#main').inner_text().lower()
    go('course/ds'); assert 'Data Science' in pg.locator('#main').inner_text()
    assert not pg.errs, pg.errs
    print('new course screens fine')
