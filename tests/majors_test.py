"""The five major projects, inside the real app with a pretend Alan: python3 tests/majors_test.py (needs pandas, matplotlib, python-docx)"""
import io, json, pathlib, subprocess, sys, tempfile, contextlib, os
R = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(R / 'tests')); from appmock import app
M = json.loads(subprocess.run(['node', '-e', "import('./content/majors.js').then(m=>console.log(JSON.stringify([m.MAJORS,m.RUBRIC])))"], cwd=R, capture_output=True, text=True, check=True).stdout); MAJORS, RUB = M
# 1. every worked solution passes its check on the real data, and every starter fails
os.chdir(R / 'data')
def ok(src):
    try:
        with contextlib.redirect_stdout(io.StringIO()): exec(src, {})
        return True
    except (Exception, SyntaxError): return False
for s in MAJORS[0]['steps']:
    if s.get('code'): assert ok(s['solution'] + '\n' + s['tests']), s['h']; assert not ok(s['starter'] + '\n' + s['tests']), s['h']
# 2. the numbers the text quotes
import pandas as pd
m = pd.read_csv('measles.csv', parse_dates=['date']); r = m[m.date > '2026-11-27'].groupby('place').cases.sum(); t = m.groupby('place').cases.sum(); by = m.groupby(m.date.dt.to_period('M')).cases.sum()
assert t.idxmax() == 'Spartanburg, South Carolina' and t.max() == 940 and 'Spartanburg, South Carolina' not in r and r.nlargest(3).to_dict() == {'Monroe, Wisconsin': 456, 'Lafayette, Wisconsin': 321, 'Grant, Wisconsin': 268} and str(by.idxmax()) == '2026-12' and len(m) == 2680
a = pd.read_csv('ai_prices.csv'); assert (len(a), a.provider.nunique(), (a.input_usd == 0).sum(), a.input_usd.isna().sum(), (a.retires_on < '2026-12-26').sum()) == (4955, 120, 99, 227, 415)
# 3. the student's way through all five
FF = os.environ.get('FFLATE'); calls = []
def alan(route):
    b = json.loads(route.request.post_data); calls.append(b); n = b.get('project')
    if b['mode'] == 'coach': d = {'ready': sum(m['role'] == 'user' for m in b['messages']) > 1, 'reply': 'What would the owner do with that?'}
    else:
        lv = 'met' if 'IMPROVED' in b['report'] else 'partly'; d = {'score': 100 if lv == 'met' else 50, 'points': {i: {'level': lv, 'why': 'You wrote this in part 2.', 'fix': 'Add the count of rows.' if lv == 'partly' else ''} for i, _ in RUB[str(n)]}, 'mistakes': [{'where': 'line 3', 'what': 'The total hides old outbreaks.', 'fix': 'Use the last four weeks.'}], 'good': ['Clear first sentence.'], 'next': ['Compare recent weeks.'], 'pursue': 'with changes', 'pursue_why': 'A real need.', 'effort': 'fair', 'effort_why': 'Two charts and a cleaning log.'}
    route.fulfill(json={'data': d})
def shot(pg, name):
    if len(sys.argv) > 1: pg.screenshot(path=f'{sys.argv[1]}/{name}.png', full_page=True)
with app() as pg:
    pg.context.route('**/api/alan', alan)
    if FF: pg.context.route('**/npm/fflate*/**', lambda r: r.fulfill(path=FF, content_type='application/javascript', headers={'Access-Control-Allow-Origin': '*'}))
    go = lambda h: (pg.goto(f'{pg.base}/#/{h}'), pg.wait_for_selector('#main > *'), pg.wait_for_timeout(300))
    part = lambda i: (pg.click(f'.outline a[data-to="{i}"]'), pg.wait_for_timeout(80))
    done = lambda n: any(x['lesson_id'] == f'major:{n}' and x['status'] == 'completed' for x in json.loads(pg.evaluate("localStorage.getItem('mockprog')") or '[]'))
    go('lesson/ds-1-1'); assert not pg.locator('dialog[open]').count()          # nobody is nagged before starting Python
    go('course/python'); assert pg.locator('a[href^="#/major/"]').count() == 5
    go('major/1'); shot(pg, 'm1'); part(1)
    for i, s in enumerate(MAJORS[0]['steps']):
        part(i + 1)
        if s.get('code'):
            pg.click(f'#c{i}-run'); pg.wait_for_function(f"()=>document.querySelector('#c{i}-out').classList.contains('err')"); assert not pg.locator(f'#m{i}').is_visible()
            pg.fill(f'#c{i}', s['solution']); pg.click(f'#c{i}-run'); pg.wait_for_selector(f'#m{i}', state='visible'); 
            if i == 5: shot(pg, 'm1code')
        else:
            pg.click(f'[data-cmp="{i}"]'); assert not pg.locator(f'#m{i}').is_visible()   # own answer first
            pg.fill(f'#a{i}', 'The owner decides which three countries to study, and a wrong pick costs money.'); pg.click(f'[data-cmp="{i}"]'); assert pg.locator(f'#m{i}').is_visible()
    pg.wait_for_timeout(300); assert done(1)
    go('lesson/ds-1-1'); assert pg.locator('dialog[open]').count(); shot(pg, 'nag'); pg.click('#mlater'); go('home'); assert 'Which AI should' in pg.locator('#main').inner_text(); shot(pg, 'home')
    go('major/2')
    for i, s in enumerate(MAJORS[1]['steps']):
        part(i + 1)
        if s.get('code'): pg.click(f'#c{i}-run'); pg.wait_for_function(f"()=>/norun|ran/.test(document.querySelector('#c{i}-out').textContent)")
        for k in range(2): pg.fill(f'#a{i}', 'I would compare the monthly bill for each model that can read images.'); pg.click(f'[data-say="{i}"]'); pg.wait_for_function(f"n=>document.querySelectorAll('#talk{i} .al').length>=n", arg=k + 1)
        if i == 0: shot(pg, 'm2')
    pg.wait_for_timeout(300); assert done(2)
    def fill(txt): part(3 if pg.locator('#ptitle').count() else 2); [pg.fill(f'#r{k}', f'{txt} Send teams to five counties, because cases there rose in the last four weeks.') for k in ('answer', 'data', 'found', 'limits')]
    CODE = 'import pandas as pd\nimport matplotlib.pyplot as plt\ndf = pd.read_csv("FILE")\nprint(len(df))\ndf.iloc[:, -1].plot(title="All reports")\nplt.show()'
    go('major/3'); part(1); pg.fill('#work', 'x = 1\nprint(y)'); pg.click('#work-run'); pg.wait_for_function("()=>document.querySelector('#work-out').textContent.includes('line 2')")   # line numbers are the student's own
    pg.fill('#work', CODE.replace('FILE', 'measles.csv')); pg.click('#work-run'); pg.wait_for_selector('img.plot'); assert '2680' in pg.locator('#work-out').inner_text() and '#@@' not in pg.locator('#work-out').inner_text()
    fill('First try.'); part(3); pg.click('#submit'); pg.wait_for_selector('.mpoint'); shot(pg, 'm3'); assert '50' in pg.locator('#readpct').inner_text() and not done(3) and calls[-1]['charts'] == 1 and '2680' in calls[-1]['output']
    k = len(calls); pg.click('#submit'); pg.wait_for_timeout(300); assert len(calls) == k                                     # nothing changed: not marked again
    fill('IMPROVED.'); part(3); pg.click('#submit'); pg.wait_for_function("()=>document.querySelector('#readpct').textContent.includes('100')"); pg.wait_for_timeout(300); assert done(3)
    go('major/4'); part(1); pg.fill('#ptitle', 'Clinic hours'); pg.fill('#psource', 'When should it open? Own data'); pg.select_option('#pdata', 'mine'); pg.set_input_files('#pfile', files=[{'name': 'my clinic.csv', 'mimeType': 'text/csv', 'buffer': b'day,visits\nMon,5\nTue,9\n'}]); pg.wait_for_function("()=>document.querySelector('#pfinfo').textContent.includes('my_clinic.csv')")
    part(2); pg.fill('#work', CODE.replace('FILE', 'my_clinic.csv')); pg.click('#work-run'); pg.wait_for_selector('img.plot'); fill('IMPROVED.'); part(4); pg.click('#submit'); pg.wait_for_selector('.mpoint'); pg.wait_for_timeout(300); assert done(4)
    go('home'); assert 'Finish this first' not in pg.locator('#main').inner_text()
    import docx; d = docx.Document(); d.add_heading('Water in my street'); [d.add_paragraph('IMPROVED. I counted the days without water in my street and compared two months. ' * 3) for _ in range(4)]; T = d.add_table(1, 2); T.cell(0, 0).text = 'June'; T.cell(0, 1).text = '11 days'; w = pathlib.Path(tempfile.mkdtemp()) / 'Report.docx'; d.save(w)
    nb = {'cells': [{'cell_type': 'markdown', 'source': ['# hi']}, {'cell_type': 'code', 'source': ['import pandas as pd\n', 'df = pd.read_csv("water.csv")\n', 'print(df.shape, df.head())'], 'outputs': [{'text': ['(61, 2)\n']}, {'data': {'image/png': 'x', 'text/plain': ['<Figure>']}}]}]}
    go('major/5'); part(1); pg.fill('#ptitle', 'Water'); pg.set_input_files('#frep', files=[{'name': 'old.doc', 'mimeType': 'x', 'buffer': b'x'}]); pg.wait_for_selector('.toast'); pg.set_input_files('#frep', str(w)); pg.wait_for_function("()=>document.querySelector('#irep').textContent.includes('Report.docx')")
    pg.set_input_files('#fcode', files=[{'name': 'water.ipynb', 'mimeType': 'x', 'buffer': json.dumps(nb).encode()}]); pg.wait_for_function("()=>document.querySelector('#icode').textContent.includes('water.ipynb')"); part(2); pg.click('#submit'); pg.wait_for_selector('.mpoint'); shot(pg, 'm5')
    c = calls[-1]; assert 'Water in my street' in c['report'] and '11 days' in c['report'] and '# --- cell 1' in c['code'] and '(61, 2)' in c['output'] and 'chart' in c['output']; pg.wait_for_timeout(300); assert done(5)
    pg.reload(); pg.wait_for_selector('.mpoint', state='attached'); assert not pg.errs, pg.errs                              # everything is still there
with app(390, 800) as pg:
    pg.context.route('**/api/alan', alan)
    for n in range(1, 6):
        pg.goto(f'{pg.base}/#/major/{n}'); pg.wait_for_selector('.stepper'); pg.wait_for_timeout(300)
        for i in range(pg.locator('#partsel option').count()):
            pg.select_option('#partsel', str(i)); wide = pg.evaluate("()=>document.documentElement.scrollWidth>document.documentElement.clientWidth"); assert not wide, (n, i)
        if n == 2: pg.select_option('#partsel', '1'); shot(pg, 'p2')
    assert not pg.errs, pg.errs
print('all five projects work')
