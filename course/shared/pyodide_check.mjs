// Run every example, project and question of lessons in real Pyodide, as the browser does. usage: node pyodide_check.mjs <slug> ...
// First unpack github.com/pyodide/pyodide releases 0.27.2 (pyodide-0.27.2.tar.bz2) into /tmp/pyo, or set PYO to its folder. Lessons that show an error on purpose are listed as problems; ds-sql needs its helper module.
import {createRequire} from 'module'; import fs from 'fs'; const require=createRequire(import.meta.url);
const P=process.env.PYO||'/tmp/pyo', C=new URL('..',import.meta.url).pathname; const {loadPyodide}=require(P+'/pyodide/pyodide.js');
const py=await loadPyodide({indexURL:P+'/pyodide/'}); py.setStdout({batched:()=>{}}); py.setStderr({batched:()=>{}});
await py.loadPackage(['numpy','pandas','scipy','matplotlib','scikit-learn','sqlite3'],{messageCallback:()=>{}});
py.FS.writeFile('/home/pyodide/qlib.py',fs.readFileSync(C+'/shared/qlib.py','utf8'));
for(const s of process.argv.slice(2)){const d=`${C}/lessons/${s}/`; for(const f of['content.md','questions.py','project.py','answers.py','meta.json'])py.FS.writeFile('/home/pyodide/'+f,fs.readFileSync(d+f,'utf8'));
 console.log(s,await py.runPythonAsync(`
import os,sys,io,re,json,time,contextlib,warnings; warnings.filterwarnings('ignore'); os.environ['MPLBACKEND']='agg'; os.chdir('/home/pyodide'); sys.modules.pop('qlib',None)
import qlib; qlib.__dict__.get('CODE',{}) 
R=[]; t=open('content.md').read(); slow=[]
for i,b in enumerate(re.findall(r'^\`\`\`python\\n(.*?)^\`\`\`',t,flags=re.M|re.S)):
    a=time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()): exec(b,{})
    except BaseException as e: R.append(f'example {i}: {type(e).__name__} {e}')
    if time.time()-a>4: slow.append((i,round(time.time()-a,1)))
p={};q={}; exec(open('project.py').read(),p); exec(open('answers.py').read(),q); ns={}
try: exec(q['REFERENCE'],ns); exec(p['PROJECT_TESTS'],ns)
except BaseException as e: R.append(f'project: {type(e).__name__} {e}')
src=open('questions.py').read(); g={'__name__':'q'}; exec(src,g)
import random; bad={}; n=0; subs=json.load(open('meta.json'))['subs']
for seed in range(40):
    for kind in ('mcq','code'):
        for x in qlib.make_test(subs,kind,12,seed):
            if x['kind']!='mcq':
                n+=1; ok,m,_=qlib.grade_code(json.loads(json.dumps(x)),x['solution'])
                if not ok: bad.setdefault(x.get('key') or x.get('title'),m)
f"{'OK' if not R and not bad else 'PROBLEM'} {R} bad={bad} graded={n} slow={slow}"
`))}
