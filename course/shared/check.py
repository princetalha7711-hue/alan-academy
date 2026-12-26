# usage: python check.py <slug> [show]. Question bank, project, every example, quick checks and missing browser packages.
# Run it with the versions Pyodide 0.27.2 uses: Python 3.12, numpy 2.0.2, pandas 2.2.3, scipy 1.14.1, matplotlib 3.8.4, scikit-learn 1.6.1.
import sys, os, re, io, json, contextlib, tempfile, subprocess, warnings
warnings.filterwarnings("ignore"); C=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); slug=sys.argv[1]; show="show" in sys.argv; d=f"{C}/lessons/{slug}"
os.environ["MPLBACKEND"]="agg"; sys.path[:0]=[C+"/shared"]
work=tempfile.mkdtemp()
r=subprocess.run([sys.executable,"-W","ignore","-c",f"import sys,json;sys.path.insert(0,{C+'/shared'!r});src=open({d+'/questions.py'!r}).read();src=src.replace('open(\"meta.json\")',{('open('+repr(d+'/meta.json')+')')!r});exec(compile(src,'questions.py','exec'),{{'__name__':'__main__'}})"],cwd=work,capture_output=True,text=True)
print(slug,"| bank:",(r.stdout.strip()[-1500:] or r.stderr[-900:]))
os.chdir(work); p={};a={};exec(open(d+"/project.py").read().split("if __name__")[0],p);exec(open(d+"/answers.py").read(),a)
def runs(src):
    ns={}
    try:
        with contextlib.redirect_stdout(io.StringIO()): exec(src,ns); exec(p["PROJECT_TESTS"],ns)
        return "pass"
    except Exception as e: return f"{type(e).__name__}: {e}"
ref,st=runs(a["REFERENCE"]),runs(p["STARTER"])
if ref!="pass" or st=="pass": print("  PROJECT PROBLEM ref:",ref,"| starter:",st)
exec(open(d+"/questions.py").read(),{"__name__":"q"})  # registers helper modules, as the page does
t=open(d+"/content.md").read(); blocks=re.findall(r"^```python\n(.*?)^```",t,flags=re.M|re.S); n=0
for i,b in enumerate(blocks):
    o=io.StringIO()
    try:
        with contextlib.redirect_stdout(o), contextlib.redirect_stderr(o): exec(b,{})
        err=""
    except Exception as e: err=f"{type(e).__name__}: {e}"; n+=1; show or print(f"  example {i} raises {err[:110]}")
    if show: print(f"--- {i}: {b.strip().splitlines()[0][:50]} | {b.strip().splitlines()[-1][:70]}\n{o.getvalue()[:1500]}{err}")
    if 'matplotlib' in sys.modules: sys.modules['matplotlib'].pyplot.close('all') if hasattr(sys.modules['matplotlib'],'pyplot') else None
r=subprocess.run([sys.executable,C+"/shared/checklen.py",d+"/content.md"],capture_output=True,text=True).stdout
if r: print(r)
pk=set(json.load(open(d+"/meta.json")).get("packages",[])); 
used=set(re.findall(r"^\s*(?:import|from) (pandas|numpy|scipy|matplotlib|sqlite3|sklearn|statsmodels)","\n".join(blocks)+"\n"+open(d+"/questions.py").read().replace('"','\n').replace("\\n","\n")+p["PROJECT_TESTS"]+p["STARTER"],flags=re.M))
need={"sklearn":"scikit-learn"}; miss={need.get(u,u) for u in used}-pk-({"numpy"} if pk&{"pandas","scipy","matplotlib","scikit-learn"} else set())
if miss: print("  MISSING PACKAGES",miss)
print("  words",len(re.sub(r"```.*?```","",t,flags=re.S).split()),"total",len(t.split()),"examples",len(blocks),"raising",n,"checks",t.count("?check |"),"anims",t.count("```anim"),"figs",t.count("```figure"))
