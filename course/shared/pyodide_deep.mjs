// Runs every code box of the Deep Learning lessons in real Pyodide 0.27.2 and compares the output with the lesson. usage: node pyodide_deep.mjs <slug> ...   (set-up: see pyodide_check.mjs)
import {createRequire} from 'module'; import fs from 'fs'; const require=createRequire(import.meta.url);
const P=process.env.PYO||'/tmp/pyo', D=new URL('../../preview/',import.meta.url).pathname; const {loadPyodide}=require(P+'/pyodide/pyodide.js');
const py=await loadPyodide({indexURL:P+'/pyodide/'}); py.setStderr({batched:()=>{}}); await py.loadPackage(['numpy','pandas','scipy','matplotlib','scikit-learn'],{messageCallback:()=>{}});
py.runPython("import os,warnings; os.environ['MPLBACKEND']='agg'; warnings.filterwarnings('ignore')");
const un=s=>s.replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&quot;/g,'"').replace(/&#x27;/g,"'").replace(/&amp;/g,'&'), f=s=>s.replace(/\s+/g,' ').trim(); let bad=0;
for(const s of process.argv.slice(2)){const h=fs.readFileSync(D+s+'.html','utf8'); const bl=[...h.matchAll(/<textarea class="editor code"[^>]*>([\s\S]*?)<\/textarea>[\s\S]*?<\/pre><\/div>\s*(?:<p class="muted small outlabel">Output<\/p>\s*<pre>([\s\S]*?)<\/pre>)?/g)];
 py.runPython('_ns={}'); const t0=Date.now(), out=[]; let slow=0;
 bl.forEach((m,k)=>{py.globals.set('_s',un(m[1])); const a=Date.now(); const got=py.runPython(`import io,contextlib
_o=io.StringIO()
try:
    with contextlib.redirect_stdout(_o): exec(_s,_ns)
except Exception as e: print(f"{type(e).__name__}: {e}",file=_o)
_o.getvalue()`); slow=Math.max(slow,Date.now()-a); if(m[2]!==undefined&&f(got)!==f(un(m[2])))out.push(`box ${k}\n   browser: ${f(got).slice(0,260)}\n   lesson:  ${f(un(m[2])).slice(0,260)}`)});
 bad+=out.length; console.log(s,bl.length,'boxes',((Date.now()-t0)/1000).toFixed(1)+' s, slowest box',(slow/1000).toFixed(1),out.join('\n')||'ok')}
console.log(bad?bad+' differences':'ALL GOOD');
