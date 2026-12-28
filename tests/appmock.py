"""The real app in a browser, signed in as a sample student, with no internet: used by course/shared/walk.py and test3.py and for screenshots.
    from appmock import app
    with app(width=1366, height=768) as pg: pg.goto(pg.base + '/#/home')
Supabase, marked and Pyodide are replaced; Python runs in course/shared/pyserver.py."""
import contextlib, functools, http.server, json, os, pathlib, re, subprocess, sys, tempfile, threading, time
from playwright.sync_api import sync_playwright
ROOT = pathlib.Path(__file__).resolve().parent.parent
SB = r"""
const rows=window.__db={progress:[]};
const T={profiles:{id:'u1',username:'sample',display_name:'Sample Student',level:'beginner',role:'student'}};
function q(t){let one=false,op=null;const p=new Proxy(function(){},{get(_,k){
  if(k==='then'){const data=t==='profiles'?T.profiles:t==='progress'&&!op?JSON.parse(localStorage.getItem('mockprog')||'[]'):one?null:[];const r=Promise.resolve({data,error:null});return r.then.bind(r)}
  return (...a)=>{if(k==='single'||k==='maybeSingle')one=true;if(['insert','upsert','update','delete'].includes(k)){op=k;if(t==='progress'){const l=JSON.parse(localStorage.getItem('mockprog')||'[]').filter(x=>x.lesson_id!==a[0].lesson_id);l.push(a[0]);localStorage.setItem('mockprog',JSON.stringify(l))}}return p}}});return p}
export function createClient(){return {from:q,rpc:()=>q('rpc'),storage:{from:()=>({})},auth:{getSession:async()=>({data:{session:{user:{id:'u1'},access_token:'x'}}}),getUser:async()=>({data:{user:{id:'u1'}}}),onAuthStateChange(){},signOut:async()=>{}}}}
"""
PY = r'''export async function runPython(code){const w='import io,contextlib,json,traceback\n_o=io.StringIO()\ntry:\n    with contextlib.redirect_stdout(_o): exec(compile(SRC,"<exec>","exec"),{})\n    _r=[True,_o.getvalue()]\nexcept Exception:\n    _r=[False,_o.getvalue()+traceback.format_exc()]\njson.dumps(_r)';
 const r=await(await fetch('http://127.0.0.1:8799/',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({code:w,globals:{SRC:code}})})).json();const [ok,out]=JSON.parse(r.val);return{ok,out}}'''
CSP = json.loads((ROOT / 'vercel.json').read_text())['headers'][0]['headers'][0]['value'].replace("connect-src 'self'", "connect-src 'self' http://127.0.0.1:*")   # the live rules, plus the local Python server
class H(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
    def end_headers(self): self.send_header('Content-Security-Policy', CSP); super().end_headers()
    def do_POST(self): self.send_response(204); self.end_headers()
@contextlib.contextmanager
def app(width=1366, height=768, fonts=None, signed_in=True):
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(H, directory=str(ROOT))); threading.Thread(target=srv.serve_forever, daemon=True).start()
    py = subprocess.Popen([sys.executable, '-I', str(ROOT / 'course/shared/pyserver.py')], cwd=tempfile.mkdtemp(), env={**os.environ, 'MPLBACKEND': 'agg'}); time.sleep(1)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(); c = b.new_context(viewport={'width': width, 'height': height}, has_touch=width < 600, service_workers='block')
            js = lambda body: (lambda r: r.fulfill(body=body, content_type='application/javascript', headers={'Access-Control-Allow-Origin': '*'}))
            c.route(re.compile(r'https://.*'), lambda r: r.abort())
            c.route(re.compile(r'.*supabase-js.*'), js(SB if signed_in else SB.replace("{session:{user:{id:'u1'},access_token:'x'}}", '{session:null}'))); c.route(re.compile(r'.*/npm/marked.*'), js((ROOT / 'tests/marked.esm.js').read_text()))
            c.route(re.compile(r'.*pyodide\.js$'), js((ROOT / 'course/shared/mockpy.js').read_text()))
            c.route('**/js/py.js', js(PY))
            c.route('**/config.js', js("window.ALAN_CONFIG={supabaseUrl:'https://mock.invalid',supabaseAnonKey:'x'}"))   # nothing may reach the real database
            if fonts: c.route(re.compile(r'https://fonts\.googleapis\.com/.*'), lambda r: r.fulfill(body=fonts, content_type='text/css'))
            if signed_in: c.add_init_script("localStorage.setItem('sb-mock-auth-token', '1')")   # js/gate.js looks for it
            pg = c.new_page(); pg.base = f'http://127.0.0.1:{srv.server_port}'; pg.errs = []
            pg.on('pageerror', lambda e: pg.errs.append(str(e))); yield pg; b.close()
    finally: py.terminate(); srv.shutdown()
