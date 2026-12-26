import sys; PAGE=sys.argv[1]
import asyncio, subprocess, time, re, json, os
from playwright.async_api import async_playwright
os.makedirs('walk',exist_ok=True)
async def main():
    srv=subprocess.Popen(['python3','-I','/home/claude/course/shared/pyserver.py']); time.sleep(1)
    try:
        async with async_playwright() as p:
            b=await p.chromium.launch(); report={}
            for w,h,n in [(390,800,'m'),(1366,768,'d')]:
                ctx=await b.new_context(viewport={'width':w,'height':h}, device_scale_factor=1, has_touch=(n=='m'))
                await ctx.route(re.compile(r'.*pyodide\.js$'), lambda r: r.fulfill(path='/home/claude/course/shared/mockpy.js', content_type='application/javascript'))
                pg=await ctx.new_page(); errs=[]; pg.on('pageerror',lambda e:errs.append(str(e))); pg.on('console',lambda m: errs.append(m.text) if m.type=='error' else None)
                await pg.goto('file:///home/claude/course/out/'+PAGE+'.html'); await pg.wait_for_timeout(400)
                issues=[]; k=0
                while True:
                    info=await pg.evaluate("""()=>{const sec=[...document.querySelectorAll('#lesson main section')].find(s=>!s.hidden);const page=[...sec.querySelectorAll('.page')].find(p=>!p.hidden);
                      const vw=document.documentElement.clientWidth;const wide=[...page.querySelectorAll('*')].filter(e=>{const r=e.getBoundingClientRect();return r.width>0&&r.right>vw+1&&!e.closest('pre,.tbl,.stage')}).map(e=>e.tagName+'.'+e.className).slice(0,3);
                      const small=[...document.querySelectorAll('button:not([hidden]),a')].filter(e=>{const r=e.getBoundingClientRect();return r.width>0&&r.height>0&&(r.height<32)&&e.offsetParent}).map(e=>e.textContent.trim().slice(0,20)).slice(0,5);
                      return {sec:sec.id,page:[...sec.querySelectorAll('.page')].indexOf(page),docW:document.documentElement.scrollWidth,vw,wide,small,
                        words:page.innerText.split(/\\s+/).length, h:page.getBoundingClientRect().height}}""")
                    tag=f"{info['sec']}-{info['page']}"
                    if info['docW']>info['vw']: issues.append(f"{tag}: page scrolls sideways ({info['docW']}>{info['vw']})")
                    if info['wide']: issues.append(f"{tag}: wider than screen: {info['wide']}")
                    report.setdefault(n,[]).append((tag,info['words'],round(info['h'])))
                    if k%3==0: await pg.screenshot(path=f'walk/{n}-{k:02d}-{tag}.png',full_page=True)
                    k+=1
                    nx=pg.locator('section:not([hidden]) .pager .nx')
                    if not await nx.count(): break
                    await nx.click(); await pg.wait_for_timeout(120)
                print(n, 'pages walked:', k, 'issues:', issues[:12], 'errors:', errs[:5])
                small=await pg.evaluate("""()=>[...document.querySelectorAll('button,a')].filter(e=>{const r=e.getBoundingClientRect();return e.offsetParent&&r.height>0&&r.height<40}).map(e=>e.className+':'+e.textContent.trim().slice(0,18)+':'+Math.round(e.getBoundingClientRect().height))""")
                print(n,'small targets on last page:', small[:10])
                # browser back behaviour
                await pg.go_back(); await pg.wait_for_timeout(300); print(n,'after browser Back, url:', pg.url[-40:])
            json.dump(report,open('walk/report.json','w'))
            await b.close()
    finally: srv.terminate()
asyncio.run(main())
