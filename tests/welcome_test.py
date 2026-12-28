"""The front page (welcome.html) and the way into the app, with the live site's security rules. usage: welcome_test.py [folder for screenshots]"""
import sys
from appmock import app
out = sys.argv[1] if len(sys.argv) > 1 else None
for w, h in ((1366, 768), (390, 780)):
    with app(w, h, signed_in=False) as pg:
        csp = []; pg.on('console', lambda m: csp.append(m.text) if 'Content Security' in m.text and 'fonts' not in m.text else None)
        pg.goto(pg.base + '/'); pg.wait_for_url('**/welcome.html'); pg.wait_for_selector('#world.up', timeout=60000); pg.wait_for_timeout(2500)
        assert pg.evaluate('document.documentElement.scrollWidth') <= w, 'wider than the screen'
        if out: pg.screenshot(path=f'{out}/w{w}-0.png')
        H = pg.evaluate('document.documentElement.scrollHeight')
        for i, f in enumerate((.12, .3, .55, .68, .8, .9, 1), 1):
            pg.evaluate('y => scrollTo({top: y, behavior: "instant"})', (H - h) * f); pg.wait_for_timeout(1800)
            if out: pg.screenshot(path=f'{out}/w{w}-{i}.png')
        pg.click('header a[data-go]'); pg.wait_for_selector('dialog.sheet #u'); assert 'Welcome back' in pg.text_content('dialog'); pg.wait_for_timeout(500)
        if out: pg.screenshot(path=f'{out}/w{w}-8.png')
        pg.click('[data-x]'); pg.wait_for_url('**/welcome.html')
        pg.goto(pg.base + '/#/signup'); pg.wait_for_selector('dialog.sheet #n'); assert 'Create your account' in pg.text_content('dialog')
        pg.goto(pg.base + '/#/course/dl'); pg.reload(); pg.wait_for_selector('dialog.sheet #u')          # a deep link asks you to sign in
        assert not pg.errs and not csp, (pg.errs, csp); print(w, 'visitor ok')
with app(1366, 768) as pg:
    pg.goto(pg.base + '/'); pg.wait_for_selector('.topnav'); assert 'welcome' not in pg.url and 'Cormandria' in pg.text_content('.topnav .brand'); pg.wait_for_timeout(800)
    if out: pg.screenshot(path=f'{out}/in.png')
    pg.goto(pg.base + '/welcome.html'); pg.wait_for_timeout(500); assert 'My lessons' in pg.text_content('header'); assert not pg.errs, pg.errs; print('signed in ok')
