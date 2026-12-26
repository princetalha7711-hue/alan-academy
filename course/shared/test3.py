import sys; PAGE=sys.argv[1]; SUB=sys.argv[2] if len(sys.argv)>2 else 'sort'
import asyncio, subprocess, time, re
from playwright.async_api import async_playwright
async def answer_all(pg, root, n):
    qs=await pg.evaluate("()=>window.__lastTest")
    for k in range(n):
        q=qs[k]
        if q['kind']=='mcq': await pg.locator(f'{root} .choice[data-j="{q["a"]}"]').click()
        else: await pg.locator(f'{root} .card .ed').fill(q['solution'])
        await pg.click(f'{root} .nextq'); await pg.wait_for_timeout(250)
    await pg.wait_for_timeout(1500)
async def main():
    srv=subprocess.Popen(['python3','-I','/home/claude/course/shared/pyserver.py']); time.sleep(1)
    try:
        async with async_playwright() as p:
            b=await p.chromium.launch(); errs=[]
            ctx=await b.new_context(viewport={'width':1280,'height':900})
            await ctx.route(re.compile(r'.*pyodide\.js$'), lambda r: r.fulfill(path='/home/claude/course/shared/mockpy.js', content_type='application/javascript'))
            pg=await ctx.new_page(); pg.on('pageerror',lambda e:errs.append(str(e)))
            await pg.goto('file:///home/claude/course/out/'+PAGE+'.html'); await pg.wait_for_timeout(500)
            await pg.click('nav.side a[data-sec="'+SUB+'"]'); await pg.wait_for_timeout(200)
            for _ in range(10):
                if await pg.locator('#'+SUB+' .subtest:visible').count(): break
                await pg.click('#'+SUB+' .nx'); await pg.wait_for_timeout(120)
            await pg.click('#'+SUB+' .subtest input[value="10"]'); await pg.click('#'+SUB+' .subtest .go'); await pg.wait_for_timeout(1500)
            await answer_all(pg,'#'+SUB+'',10); print('sort test:', await pg.locator('#'+SUB+' .score').inner_text())
            await pg.screenshot(path='t8.png',full_page=True)
            await pg.click('nav.side a[data-sec="exam"]'); await pg.wait_for_timeout(300)
            await pg.click('.exA input[value="15"]'); await pg.click('.exA .go'); await pg.wait_for_timeout(2000); await answer_all(pg,'.exA',15); print('exam A:', await pg.locator('.exA .score').inner_text())
            await pg.click('.exB .go'); await pg.wait_for_timeout(2000); await pg.screenshot(path='t9.png'); await answer_all(pg,'.exB',5); print('exam B:', await pg.locator('.exB .score').inner_text())
            print('done marks:', await pg.locator('nav a.done').count(), await pg.locator('#prog').inner_text())
            keys=await pg.evaluate("()=>Object.keys(ST.seen).length"); print('distinct templates seen:', keys)
            print('errors',errs); await b.close()
    finally: srv.terminate()
asyncio.run(main())
