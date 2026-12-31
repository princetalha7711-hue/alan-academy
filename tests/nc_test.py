"""Walk the Python/Spark/ML Engineering/Data Science/Artificial Intelligence/Machine Learning full lessons (the Deep Learning display) as a sample student.

Run: python3 tests/nc_test.py  (needs playwright + chromium, like app_test.py)
The quiz API is faked here; api/course.js itself is tested by tests/course_api_test.mjs.
Checks: catalogue, DL-style course pages, placement/topic/module-end/glossary
lessons, server-test start/submit inside a lesson, old #/ncourse redirects,
old nc: progress recognised, no raw markers / broken images / phone overflow,
and that a Deep Learning lesson still loads after the shared-engine change.
"""
import json, re, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from appmock import app

IMG = {'python': 'async-foundations.svg', 'spark': 'aqe-replan-loop.svg', 'mle': 'ml-lifecycle.svg', 'ds': 'workflow.svg', 'ai': 'bandit-regret.svg', 'ml': 'workflow.svg'}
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
          {lesson_id:'nc:spark:m2:module',status:'completed',score:85,updated_at:'2026-12-29'},
          {lesson_id:'study:mle-lifecycle',status:'completed',score:100,updated_at:'2026-12-29'},
          {lesson_id:'study:ds-workflow',status:'completed',score:100,updated_at:'2026-12-29'},
          {lesson_id:'study:ml-intro',status:'completed',score:100,updated_at:'2026-12-29'}]))""")
        pg.reload(); pg.wait_for_timeout(600)
        go = lambda h: (pg.goto(pg.base + '/#/' + h), pg.wait_for_selector('#main > *'), pg.wait_for_timeout(500))
        go('courses'); assert 'Python' in pg.locator('#main').inner_text()
        assert 'Python Foundations' not in pg.locator('#main').inner_text()
        for course in ('python', 'spark', 'mle', 'ds', 'ai', 'ml'):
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
            if course in ('ds', 'ai', 'ml'): assert '[S' not in txt, 'reviewer source marks must be hidden'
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
        go('course/mle')  # old mle-lifecycle progress counts towards the new course
        assert '1 of 40' in pg.locator('#main').inner_text(), pg.locator('#main').inner_text()[:600]
        go('study/mle-m1-t1')
        assert 'Completed' in pg.locator('#main').inner_text()
        go('course/ds')  # old ds-workflow progress counts towards the new course
        assert '1 of 40' in pg.locator('#main').inner_text(), pg.locator('#main').inner_text()[:600]
        go('study/ds-m1-t1')
        assert 'Completed' in pg.locator('#main').inner_text()
        assert pg.locator('.ex.lab .run').count() >= 1, 'ds code should be runnable'
        go('course/ai')  # new course, no old slugs: full course only, honest status
        txt = pg.locator('#main').inner_text()
        assert 'Artificial Intelligence' in txt and '0 of 40' in txt, txt[:600]
        go('study/ai-m1-t1')  # theory-only topic: no Run button, tests still there
        assert pg.locator('.ex.lab .run').count() == 0
        assert pg.locator('.subtest[data-sub=test]').count() == 1
        go('study/ai-m2-t2')
        assert pg.locator('.ex.lab .run').count() >= 1, 'ai code should be runnable'
        go('course/ml')  # old ml-intro progress counts towards the new course
        assert '1 of 40' in pg.locator('#main').inner_text(), pg.locator('#main').inner_text()[:600]
        go('study/ml-m1-t1')
        assert 'Completed' in pg.locator('#main').inner_text()
        assert pg.locator('.ex.lab .run').count() >= 1, 'ml code should be runnable'
        go('study/ml-m7-t4')  # UMAP is code to read: plain box, no Run on it
        assert pg.locator('.plainex').count() == 1 and 'Code-to-read only' in pg.locator('.plainex').inner_text()
        assert pg.locator('.ex.lab .run').count() == 3
        go('study/ml-m6-t2')  # slow search topic is labelled before the Code part
        assert 'Slow in the browser' in pg.locator('#main').text_content()  # Code part starts hidden
        go('study/ml-start')  # placement cut scores undefined: advisory only
        assert 'Advisory only' in pg.locator('#main').inner_text()
        go('study/mle-m1-t1')
        assert pg.locator('.ex.lab .run').count() >= 1, 'mle code should be runnable'
        go('study/mle-m5-t2')  # Docker/YAML are code to read: no Run on those boxes
        assert 'Dockerfile' in pg.locator('#main').inner_text() or 'container' in pg.locator('#main').inner_text().lower()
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
                          ('ncourse/spark/quiz/spark:s1:section', 'study/spark-m2-end'),
                          ('ncourse/mle/topic/2/3', 'study/mle-m2-t3'),
                          ('ncourse/mle/glossary', 'study/mle-glossary'),
                          ('ncourse/mle/placement', 'study/mle-start'),
                          ('ncourse/mle/quiz/mle:m2:module', 'study/mle-m2-end'),
                          ('ncourse/mle/quiz/mle:s1:section', 'study/mle-m2-end'),
                          # old 17-lesson MLE roadmap slugs -> nearest new lesson
                          ('study/mle-lifecycle', 'study/mle-m1-t1'),
                          ('study/mle-repro', 'study/mle-m1-t3'),
                          ('study/mle-data', 'study/mle-m2-t1'),
                          ('study/mle-pipelines', 'study/mle-m2-t3'),
                          ('study/mle-experiments', 'study/mle-m3-t1'),
                          ('study/mle-packaging', 'study/mle-m3-t3'),
                          ('study/mle-serving', 'study/mle-m4-t1'),
                          ('study/mle-testing', 'study/mle-m4-t3'),
                          ('study/mle-cicd', 'study/mle-m5-t1'),
                          ('study/mle-monitoring', 'study/mle-m5-t3'),
                          ('study/mle-rollouts', 'study/mle-m6-t2'),
                          ('study/mle-performance', 'study/mle-m6-t3'),
                          ('study/mle-features', 'study/mle-m7-t1'),
                          ('study/mle-responsible', 'study/mle-m7-t3'),
                          ('study/mle-llmops', 'study/mle-m8-t1'),
                          ('study/mle-design', 'study/mle-m8-t3'),
                          ('study/mle-capstone', 'study/mle-m10-t1'),
                          # old 22-lesson Data Science slugs -> nearest new lesson
                          ('study/ds-workflow', 'study/ds-m1-t1'),
                          ('study/ds-sql', 'study/ds-m4-t1'),
                          ('study/ds-capstone', 'study/ds-m10-t4'),
                          ('ncourse/ds/topic/2/3', 'study/ds-m2-t3'),
                          ('ncourse/ds/quiz/ds:s1:section', 'study/ds-m2-end'),
                          ('ncourse/ai/topic/2/3', 'study/ai-m2-t3'),
                          ('ncourse/ai/glossary', 'study/ai-glossary'),
                          ('ncourse/ai/placement', 'study/ai-start'),
                          ('ncourse/ai/quiz/ai:m2:module', 'study/ai-m2-end'),
                          ('ncourse/ai/quiz/ai:s1:section', 'study/ai-m2-end'),
                          # old 25-lesson Machine Learning slugs -> nearest new lesson
                          ('study/ml-intro', 'study/ml-m1-t1'),
                          ('study/ml-linear', 'study/ml-m1-t2'),
                          ('study/ml-logistic', 'study/ml-m2-t1'),
                          ('study/ml-tree', 'study/ml-m4-t1'),
                          ('study/ml-boost', 'study/ml-m5-t1'),
                          ('study/ml-tuning', 'study/ml-m6-t1'),
                          ('study/ml-maps', 'study/ml-m7-t4'),
                          ('study/ml-recommend', 'study/ml-m8-t2'),
                          ('study/ml-bayesian', 'study/ml-m9-t4'),
                          ('study/ml-capstone', 'study/ml-m10-t4'),
                          ('ncourse/ml/topic/2/3', 'study/ml-m2-t3'),
                          ('ncourse/ml/glossary', 'study/ml-glossary'),
                          ('ncourse/ml/placement', 'study/ml-start'),
                          ('ncourse/ml/quiz/ml:m2:module', 'study/ml-m2-end'),
                          ('ncourse/ml/quiz/ml:s1:section', 'study/ml-m2-end')]:
            go(old); pg.wait_for_timeout(300)
            assert want in pg.url, (old, pg.url)
        go('study/dl-m1-t1')
        assert pg.locator('.subtest').count() >= 1
        assert not pg.errs, pg.errs
        print(f'python/spark/mle/ds/ai/ml full lessons fine at {width}px {scheme}')

# OLD_ML must cover every old 25-lesson slug exactly once.
_app = pathlib.Path(__file__).parent.parent.joinpath('js/app.js').read_text()
_old_ml = re.findall(r"'(ml-[a-z]+)': '(ml-m\d+-t\d+)'", _app.split('const OLD_ML =')[1].split('};')[0])
assert len(_old_ml) == 25 and len({o for o, _ in _old_ml}) == 25, _old_ml

walk(390, 844)
walk(390, 844, 'dark')
walk(1366, 768)
print('ALL GOOD')
