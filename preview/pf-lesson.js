/* The lesson engine. The app (viewStudy in js/app.js) draws the screen, then runs this file and the lesson's data as one
   function with HOST = {show, state}: calls that keep the app's stepper, outline, progress card and Alan up to date. */
const PASS=80, TRIES=3, WAIT_SUB=60*60e3, WAIT_EXAM=3*60*60e3;
const $=(s,r=document)=>r.querySelector(s), $$=(s,r=document)=>[...r.querySelectorAll(s)];
const esc=t=>String(t).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const mdl=t=>esc(t).replace(/`([^`]+)`/g,(_,c)=>'<code>'+c.replace(/\*/g,'&#42;')+'</code>').replace(/\*\*([^*]+)\*\*/g,'<b>$1</b>');
/* ---------- saved state (this browser, in the sample) ---------- */
const KEY='aa-'+(LMETA.course||'pf')+'-'+LMETA.slug;
let ST={drills:{},quiz:{},project:false,tests:{},seen:{},pos:{sec:0,page:0},read:{}};
try{ST=Object.assign(ST,JSON.parse(localStorage.getItem(KEY)||'{}'))}catch(e){}
(HOST.passed||[]).forEach(id=>{(ST.tests[id]=ST.tests[id]||{attempts:[],fails:0,lockUntil:0}).passed=true});
function save(){try{localStorage.setItem(KEY,JSON.stringify(ST))}catch(e){}paint()}
/* ---------- Python in the browser ---------- */
let pyP=null;const ps=$('#pystat');if(LMETA.deep&&!LMETA.run)ps.hidden=true;   // nothing runs in the browser in this lesson
function pyState(c,t){ps.className='pystat '+c;ps.lastElementChild.textContent=t}
function py(){if(!pyP){pyState('busy','Starting Python…');const t0=Date.now();
 pyP=new Promise((ok,no)=>{const timer=setTimeout(()=>no(new Error('Python is taking too long to start. This happens on a slow or blocked connection. Press Run to try again.')),(LMETA.packages||[]).length?150000:60000);
  const tick=setInterval(()=>pyState('busy',`Starting Python… ${Math.round((Date.now()-t0)/1000)} s (first time only)`),1000);
  const done=(f,v)=>{clearTimeout(timer);clearInterval(tick);f(v)};
  const s=document.createElement('script');s.src='https://cdn.jsdelivr.net/pyodide/v0.27.2/full/pyodide.js';
  s.onload=async()=>{try{const p=window.__pyo||(window.__pyo=await loadPyodide());if(LMETA.packages&&LMETA.packages.length){pyState('busy','Loading '+LMETA.packages.join(', ')+'… (first time only)');await p.loadPackage(LMETA.packages)}p.runPython("import os\nos.environ['MPLBACKEND']='agg'\n"+PY_SRC);pyState('ok','Python ready');done(ok,p)}catch(e){done(no,e)}};
  s.onerror=()=>done(no,new Error('Python could not load. Check the internet connection and press Run again.'));window.__pyo?s.onload():document.head.append(s)});
 pyP.catch(e=>{pyP=null;pyState('err','Python did not start')})}
 return pyP}
setTimeout(()=>secs[0].isConnected&&(!LMETA.deep||LMETA.run)&&py().catch(()=>{}),800);   // start loading Python while the student reads
async function pyJSON(code,vars){const p=await py();for(const k in vars)p.globals.set(k,vars[k]);return JSON.parse(p.runPython('import json\n'+code))}
/* Deep Learning lessons: the boxes of a lesson share their variables, so boxes not run yet are run first, without showing their output */
let RUNNS=null;const ran=new Set();
async function runShared(ex){for(const e of $$('.ex[data-k]')){if(e===ex)break;if(!ran.has(e)&&!('err' in e.dataset)){const[ok,m]=await runCode($('textarea.code',e).value,true);if(!ok)return[false,'An earlier box stopped with an error. Undo your changes there first.\n'+m,[]];ran.add(e)}}
 const res=await runCode($('textarea.code',ex).value,true);if(res[0])ran.add(ex);return res}
async function runCode(code,shared){const p=await py();p.globals.set('_src',code);
 if(shared&&RUNNS!==p){RUNNS=p;p.runPython('_deepns={}')}
 return p.runPython(`import io,contextlib,sys\n_o=io.StringIO()\ntry:\n    with contextlib.redirect_stdout(_o), contextlib.redirect_stderr(_o): exec(_src,${shared?'_deepns':'{}'})\n    _r=[True,_o.getvalue()]\nexcept Exception as _e:\n    _r=[False,_o.getvalue()+type(_e).__name__+': '+str(_e)]\n_imgs=[]\nif 'matplotlib.pyplot' in sys.modules:\n    import matplotlib.pyplot as _plt, base64 as _b64\n    for _n in _plt.get_fignums():\n        _buf=io.BytesIO(); _plt.figure(_n).savefig(_buf,format='png',dpi=90,bbox_inches='tight'); _imgs.append(_b64.b64encode(_buf.getvalue()).decode())\n    _plt.close('all')\n_r.append(_imgs)\n_r`).toJs()}
function showImgs(out,imgs){out.parentNode.querySelectorAll('img.plot').forEach(i=>i.remove());(imgs||[]).forEach(b=>{const im=new Image();im.className='plot';im.alt='Chart drawn by your code';im.src='data:image/png;base64,'+b;out.after(im)})}
function tabKeys(ed){ed.addEventListener('keydown',e=>{if(e.key==='Tab'&&!e.shiftKey){e.preventDefault();const s=ed.selectionStart;ed.value=ed.value.slice(0,s)+'    '+ed.value.slice(ed.selectionEnd);ed.selectionStart=ed.selectionEnd=s+4}})}
/* ---------- one part at a time ---------- */
const secs=$$('#study section[data-title]');
function show(si,pi,scroll=true){si=Math.max(0,Math.min(secs.length-1,si));const sec=secs[si],pages=$$('.page',sec);pi=Math.max(0,Math.min(pages.length-1,pi));
 secs.forEach((s,i)=>s.hidden=i!==si);pages.forEach((p,i)=>p.hidden=i!==pi);
 ST.pos={sec:si,page:pi};(ST.read[sec.id]=ST.read[sec.id]||[])[pi]=1;
 let pg=$('.pager',sec);if(!pg){pg=document.createElement('div');pg.className='pager';sec.append(pg);
  const no=document.createElement('div');no.className='pageno muted small';sec.querySelector('h2').after(no)}
 const last=si===secs.length-1&&pi===pages.length-1, nextTitle=pi<pages.length-1?'Next':`Next: ${secs[si+1]?.dataset.title||''}`;
 pg.innerHTML=`<button class="btn line bk" ${si===0&&pi===0?'disabled':''}>Back</button><span class="pd">${pages.map((_,i)=>`<i class="${i===pi?'on':ST.read[sec.id]?.[i]?'seen':''}"></i>`).join('')}</span>${last?'':`<button class="btn nx">${esc(nextTitle)}</button>`}`;
 $('.pageno',sec).textContent=pages.length>1?`Page ${pi+1} of ${pages.length}`:'';
 $('.bk',pg).onclick=()=>pi>0?show(si,pi-1):show(si-1,999);const nx=$('.nx',pg);if(nx)nx.onclick=()=>pi<pages.length-1?show(si,pi+1):show(si+1,0);
 $$('.outline a[data-sec]').forEach(a=>a.classList.toggle('on',a.dataset.sec===sec.id));HOST.show(sec,pages[pi],si,pi,pages.length);
 const pageEl=pages[pi];pageEl.style.animation='none';void pageEl.offsetWidth;pageEl.style.animation='';
 $$('.drill',pageEl).forEach(d=>d._load&&d._load());
 if(!show._pop){const st={sec:si,page:pi};if(show._init)history.pushState(st,'');else{history.replaceState(st,'');show._init=1}}
 save();if(scroll)scrollTo({top:0,behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth'})}
$$('.outline a[data-sec]').forEach(a=>a.onclick=e=>{e.preventDefault();show(secs.findIndex(s=>s.id===a.dataset.sec),0)});
function secDone(sec){const id=sec.id;
 if(SUBS.includes(id))return !!ST.tests[id]?.passed;
 if(id==='exam')return !!(ST.tests.examA?.passed&&ST.tests.examB?.passed);
 if(id==='project')return ST.project;
 const qs=$$('.quiz',sec).every(q=>ST.quiz[q.dataset.k]);const pages=$$('.page',sec).length;
 return qs&&(ST.read[id]||[]).filter(Boolean).length>=pages}
function paint(){const done=secs.map(secDone),n=done.filter(Boolean).length,all=n===secs.length;if(ST.complete!==all){ST.complete=all;try{localStorage.setItem(KEY,JSON.stringify(ST))}catch(e){}}
 secs.forEach((s,i)=>$(`.outline a[data-sec="${s.id}"]`)?.classList.toggle('read',done[i]));HOST.state(done,n,all)}
HOST.go=i=>show(i,0);
/* ---------- example blocks ---------- */
$$('.ex').forEach(ex=>{const b=$('.run',ex),out=$('.out',ex),ta=$('textarea.code',ex),undo=$('.reset2',ex);if(!b)return;
 const orig=ta.value;const fit=()=>{ta.rows=ta.value.split('\n').length+1};tabKeys(ta);
 ta.addEventListener('input',()=>{undo.hidden=ta.value===orig;fit()});undo.onclick=()=>{ta.value=orig;undo.hidden=true;fit();out.hidden=true};
 b.onclick=async()=>{b.disabled=true;out.hidden=false;out.classList.remove('err');out.textContent=ps.classList.contains('ok')?'Running…':'Starting Python (first time only)…';b.textContent='Running…';
  try{const[ok,txt,imgs]=await('k' in ex.dataset?runShared(ex):runCode(ta.value));showImgs(out,imgs);out.textContent=txt||(imgs&&imgs.length?'(chart below)':'(it ran, with no printed output)');out.classList.toggle('err',!ok)}catch(e){out.textContent=e.message;out.classList.add('err')}
  b.disabled=false;b.textContent='Run'}});
/* ---------- quick checks inside the reading ---------- */
$$('.quiz').forEach((el,k)=>{const d=JSON.parse(el.dataset.q);el.dataset.k='q'+k;const order=[0,1,2,3].sort(()=>Math.random()-.5);
 el.innerHTML=`<div class="eyebrow">Check your understanding</div><div class="q">${mdl(d.q)}</div>${d.code?`<pre class="data">${esc(d.code)}</pre>`:''}<div class="opts">${order.map((i,k)=>`<button class="opt" data-i="${i}"><span class="k">${'ABCD'[k]}</span><span>${mdl(d.o[i])}</span></button>`).join('')}</div><div class="why" role="status"></div>`;
 $$('button',el).forEach(b=>b.onclick=()=>{const ok=+b.dataset.i===d.a;b.classList.add(ok?'right':'wrong');$('.why',el).textContent=(ok?'Right. ':'Not quite. ')+(!ok&&d.w?d.w[+b.dataset.i]:d.why);if(ok){ST.quiz['q'+k]=1;save()}})});
/* ---------- practice drills: a new example every time ---------- */
$$('.drill').forEach(el=>{const name=el.dataset.drill;let ex=null,tries=0,loaded=false;
 const rec=()=>ST.drills[name]||(ST.drills[name]={solved:0,seed:Math.floor(Math.random()*1e9)});
 el.innerHTML=`<div class="dh"><span class="pill accent">Practice</span><b class="ti">Practice</b><span class="count"></span></div><div class="prompt"></div><div class="data"></div>
  <textarea class="editor ed" spellcheck="false" aria-label="Your code"></textarea><div class="row"><button class="btn chk">Run and check</button><button class="btn line hint">Hint</button><button class="btn line ans" hidden>Show the answer</button></div><div class="fb" role="status"></div>`;
 const q=s=>$(s,el),msg=(c,h)=>{const m=q('.fb');m.className='fb '+c;m.innerHTML=h};tabKeys(q('.ed'));
 const count=()=>{const s=rec().solved;q('.count').innerHTML=`Solved ${s}<span class="dots">${[0,1,2,3,4].map(i=>`<i class="${i<s?'on':''}"></i>`).join('')}</span>`};
 async function load(){loaded=true;q('.ti').textContent='Loading Python…';try{ex=await pyJSON('json.dumps(make(_n,_s))',{_n:name,_s:rec().seed});tries=0;
  q('.ti').textContent=ex.title;q('.prompt').innerHTML=mdl(ex.prompt);q('.data').textContent=ex.setup;q('.ed').value=ex.starter;q('.ans').hidden=true;q('.fb').className='fb';count()}
  catch(e){q('.ti').textContent='Practice';msg('bad',esc(e.message))}}
 el._load=()=>{if(!loaded)load()};
 q('.chk').onclick=async()=>{if(!ex)return load();const b=q('.chk');b.disabled=true;b.textContent='Checking…';
  try{const[ok,m,out]=await pyJSON('json.dumps(grade(json.loads(_ex),_code))',{_ex:JSON.stringify(ex),_code:q('.ed').value});const o=out?`<pre>${esc(out)}</pre>`:'';
   if(ok){rec().solved++;rec().seed=Math.floor(Math.random()*1e9);save();count();
    msg('good',`<b>Correct!</b> Try another example with new data, or move on when you are sure.${o}<div class="row"><button class="btn nx2">Next example</button></div>`);q('.nx2').onclick=load}
   else{tries++;msg('bad',esc(m)+o);if(tries>=2)q('.ans').hidden=false}}catch(e){msg('bad',esc(e.message))}b.disabled=false;b.textContent='Run and check'};
 q('.hint').onclick=()=>ex&&msg('info','<b>Hint.</b> '+mdl(ex.hint));
 q('.ans').onclick=()=>{q('.ed').value=ex.solution;msg('info','Here is one answer. Read it and run it, then press <b>Next example</b> to try a fresh one yourself.<div class="row"><button class="btn nx2">Next example</button></div>');q('.nx2').onclick=()=>{rec().seed=Math.floor(Math.random()*1e9);save();load()}}});
/* ---------- tests: fresh questions, 80% to pass, three tries, then a wait ---------- */
/* a test from a fixed bank: questions not seen before come first, the three levels take turns, nothing appears twice */
function bankTest(id,kind,n){const mix=a=>{for(let i=a.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a},B=BANKS[id];
 const take=(pool,n)=>{const by={e:[],i:[],h:[]};mix([...pool]).sort((a,b)=>(ST.seen[a.id]||0)-(ST.seen[b.id]||0)).forEach(q=>by[q.d].push(q));const low=Math.min(...pool.map(q=>ST.seen[q.id]||0)),out=[];
  while(out.length<n&&pool.length>out.length){const c=['e','i','h'].filter(d=>by[d].length),fresh=c.filter(d=>(ST.seen[by[d][0].id]||0)===low),use=fresh.length?fresh:c;let k=0;for(const d of use){if(out.length<n){out.push(by[d].shift());k++}}if(!k)break}return out};
 const qs=kind==='both'?[...take(B.filter(q=>q.k==='mcq'),Math.ceil(n/2)),...take(B.filter(q=>q.k==='code'),Math.floor(n/2))]:kind==='any'?take(B,n):take(B.filter(q=>q.k===kind),n);
 return mix(qs).map(q=>{const o=mix([0,1,2,3]);return{key:q.id,kind:'mcq',q:q.q,code:q.code,img:q.img,o:o.map(i=>q.o[i]),w:o.map(i=>q.w[i]),a:o.indexOf(q.a),why:q.why}})}
const fmtT=ms=>{const m=Math.ceil(ms/60e3);return m>=60?`${Math.floor(m/60)} h ${m%60} min`:`${m} min`};
function testRec(id){return ST.tests[id]||(ST.tests[id]={attempts:[],fails:0,lockUntil:0,passed:false})}
/* Server-bank tests (Python / Apache Spark): questions and scoring stay on the
   server (api/course.js). The lesson data holds only the bank id; a sitting is
   shuffled by the server and answers arrive only in the submit response. */
async function courseApi(body){const tok=HOST.token?await HOST.token():'';
 const r=await fetch('/api/course',{method:'POST',headers:{'Content-Type':'application/json',Authorization:'Bearer '+tok},body:JSON.stringify(body)});
 const d=await r.json().catch(()=>({}));
 if(!r.ok)throw new Error(d.error==='sign in required'?'Sign in to take this test.':'The test could not load. Check your connection and try again.');
 return d}
function serverQs(d){return d.questions.map(q=>{let text=q.question,code='';
  const m=text.match(/```\w*\n([\s\S]*?)```/);if(m){code=m[1].replace(/\n$/,'');text=text.replace(m[0],'').trim()}
  return{key:q.id,kind:'mcq',q:text,code,img:q.image?(LMETA.imgBase||'')+String(q.image).split('/').pop():'',o:q.options}})}
function mountTest(el,cfg){ // cfg: {id,title,subs,wait,fixed:{kind,n}|null,counts:[...],intro}
 const R=testRec(cfg.id);
 function home(){const now=Date.now();if(R.lockUntil&&now>=R.lockUntil){R.lockUntil=0;R.fails=0;save()}
  if(cfg.place){ // placement test: one try for each part, and a part opens when the one before it is passed
   const k=cfg.place,ok=k===1||testRec('p'+(k-1)).passed,done=R.attempts[0];
   el.innerHTML=`<div class="card"><h3>${esc(cfg.title)}</h3><p class="sub">${cfg.intro}</p>${done?`<div class="fb ${R.passed?'good':''}" style="display:block"><b>${done.score}%.</b> ${R.passed?(k<4?`You know Module ${k}. Go on to the next part.`:'You know Modules 1 to 4. Start with Module 5.'):`Your place to start is Module ${k}.`}</div>`:ok?`<p class="sub">20 questions, theory and code. You have one try.</p><div class="row"><button class="btn go">Start this part</button></div>`:`<p class="sub">This part opens when you pass the part before it.</p>`}</div>`;
   const go=$('.go',el);if(go)go.onclick=()=>start('any',20);return}
  const best=R.attempts.length?Math.max(...R.attempts.map(a=>a.score)):null;
  const hist=R.attempts.length?`<div class="hist">Your attempts: ${R.attempts.slice(-6).map(a=>`<b>${a.score}%</b> (${a.kind==='both'||a.kind==='any'?'mixed':cfg.bank?(a.kind==='mcq'?'theory':'code'):a.kind==='mcq'?'multiple choice':'coding'}, ${a.n} q)`).join(' · ')}${best!==null?` · best <b>${best}%</b>`:''}</div>`:'';
  const status=R.passed?`<div class="fb good" style="display:block"><b>Passed.</b> You can take it again any time for practice; each test has new questions.</div>`:'';
  const locked=R.lockUntil>now;
  const chooser=cfg.mixed?`<p class="sub">${cfg.fixed.n} questions, theory and code together.</p>`:cfg.server?
   `<div class="olab">How many questions?</div><div class="pick">${cfg.counts.map((c,i)=>`<label><input type="radio" name="n-${cfg.id}" value="${c}" ${i===0?'checked':''}>${c}</label>`).join('')}</div>`:cfg.fixed?`<p class="sub">${cfg.fixed.n} real-world coding tasks. Write the code for each one; your answers are checked when you finish.</p>`:
   `<div class="olab">What kind of questions?</div><div class="pick" role="radiogroup">${(cfg.bank?(BANKS[cfg.id].some(q=>q.k==='code')?[['mcq','Theory'],['code','Code'],['both','Both']]:[['mcq','Theory']]):[['mcq','Multiple choice'],['code','Coding'],['both','Both']]).map(([v,l],i,a)=>`<label><input type="radio" name="k-${cfg.id}" value="${v}" ${i===a.length-1?'checked':''}>${l}</label>`).join('')}</div>
    <div class="olab">How many questions?</div><div class="pick">${cfg.counts.map((c,i)=>`<label><input type="radio" name="n-${cfg.id}" value="${c}" ${i===0?'checked':''}>${c}</label>`).join('')}</div>`;
  el.innerHTML=`<div class="card"><h3>${esc(cfg.title)}</h3><p class="sub">${cfg.intro} Pass mark ${PASS}%. ${locked?'':`Tries left: <b>${TRIES-R.fails}</b> of ${TRIES}.`}</p>${status}
   ${locked?`<div class="lock"><b>This test is locked for ${fmtT(R.lockUntil-now)}.</b> You did not reach ${PASS}% in three tries. Go back through the material above, run the examples and do the practice. The test opens again at ${new Date(R.lockUntil).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'})}.</div>`
   :`${chooser}<div class="row"><button class="btn go">Start the test</button></div>`}${hist}</div>`;
  const go=$('.go',el);if(go)go.onclick=()=>{const kind=cfg.fixed?cfg.fixed.kind:cfg.server?'any':$(`input[name="k-${cfg.id}"]:checked`,el).value,n=cfg.fixed?cfg.fixed.n:+$(`input[name="n-${cfg.id}"]:checked`,el).value;start(kind,n)}}
 el.rehome=home;
 async function start(kind,n){el.innerHTML=`<div class="card"><h3>${esc(cfg.title)}</h3><p class="sub">Building a new test…</p></div>`;
  let qs,sitting=null;try{if(cfg.server){const d=await courseApi({action:'start',bank:cfg.bankId,count:n});sitting=d.sitting;qs=serverQs(d)}
   else qs=cfg.bank?bankTest(cfg.id,kind,n):await pyJSON('json.dumps(make_test(json.loads(_subs),_k,_n,_seed,json.loads(_seen)))',{_subs:JSON.stringify(cfg.subs),_k:kind,_n:n,_seed:Math.floor(Math.random()*1e9),_seen:JSON.stringify(Object.keys(ST.seen))})}
  catch(e){el.innerHTML=`<div class="card"><h3>${esc(cfg.title)}</h3><div class="fb bad" style="display:block">${esc(e.message)}</div><div class="row"><button class="btn back">Back</button></div></div>`;$('.back',el).onclick=home;return}
  window.__lastTest=qs;qs.forEach(q=>ST.seen[q.key]=(ST.seen[q.key]||0)+1);save();
  const ans=qs.map(q=>q.kind==='mcq'?null:q.starter);let i=0;
  function render(){const q=qs[i];
   el.innerHTML=`<div class="card"><div class="qn">Question ${i+1} of ${qs.length} · ${q.kind==='mcq'?'Multiple choice':'Coding'}</div>${q.kind==='mcq'
    ?`<div class="qtext">${mdl(q.q).replace(/\n/g,'<br>')}</div>${q.img?`<img class="plot" src="${q.img}" alt="Picture for this question">`:''}${q.code?`<pre class="data">${esc(q.code)}</pre>`:''}${q.o.map((o,j)=>`<button class="choice" data-j="${j}" aria-pressed="${ans[i]===j}">${cfg.bank?(o.includes('\n')?`<pre>${esc(o)}</pre>`:mdl(o)):esc(o)}</button>`).join('')}`
    :`<div class="qtext">${mdl(q.title)}</div><div class="prompt">${mdl(q.prompt)}</div>${q.setup?`<div class="data">${esc(q.setup)}</div>`:''}<textarea class="editor ed" spellcheck="false" aria-label="Your code">${esc(ans[i]||'')}</textarea>
     <div class="row"><button class="btn line sm tryrun">Run my code</button></div><pre class="out" hidden></pre>`}
    <div class="row" style="margin-top:14px"><button class="btn line prev" ${i?'':'disabled'}>Previous</button><button class="btn nextq">${i<qs.length-1?'Next question':'Finish and mark'}</button></div></div>`;
   $$('.choice',el).forEach(b=>b.onclick=()=>{ans[i]=+b.dataset.j;$$('.choice',el).forEach(x=>x.setAttribute('aria-pressed',x===b))});
   const ed=$('.ed',el);if(ed){tabKeys(ed);ed.oninput=()=>ans[i]=ed.value;
    $('.tryrun',el).onclick=async()=>{const o=$('.out',el);o.hidden=false;o.textContent='Running…';try{const[ok,txt]=await runCode(q.setup+'\n'+ed.value);o.textContent=txt||'(it ran, with no printed output)';o.classList.toggle('err',!ok)}catch(e){o.textContent=e.message}}}
   $('.prev',el).onclick=()=>{i--;render()};
   $('.nextq',el).onclick=()=>{if(q.kind==='mcq'&&ans[i]==null){$('.nextq',el).textContent='Choose an answer first';setTimeout(()=>$('.nextq',el)&&($('.nextq',el).textContent=i<qs.length-1?'Next question':'Finish and mark'),1300);return}
    if(i<qs.length-1){i++;render()}else mark()}}
  async function mark(){el.innerHTML=`<div class="card"><h3>Marking…</h3></div>`;const res=[];let right,score,pass;
   if(cfg.server){let d;try{const answers={};qs.forEach((q,k)=>{if(ans[k]!=null)answers[q.key]=q.o[ans[k]]});
     d=await courseApi({action:'submit',sitting,answers})}catch(e){
     el.innerHTML=`<div class="card"><h3>${esc(cfg.title)}</h3><div class="fb bad" style="display:block">${esc(e.message)}</div><div class="row"><button class="btn back">Back</button></div></div>`;$('.back',el).onclick=home;return}
    const byId={};d.results.forEach(r=>byId[r.id]=r);
    qs.forEach(q=>{const r=byId[q.key]||{};res.push({ok:!!r.correct,correct:r.correct_answer,why:r.explanation,
     wrong:Array.isArray(r.why_others_are_wrong)?r.why_others_are_wrong.join(' '):r.why_others_are_wrong&&typeof r.why_others_are_wrong==='object'?Object.values(r.why_others_are_wrong).join(' '):r.why_others_are_wrong})});
    right=d.score;score=Math.round(d.pct);pass=!!d.passed;
    if(HOST.setProgress)HOST.setProgress('nc:'+cfg.bankId,pass?'completed':'started',score)}
   else{for(let k=0;k<qs.length;k++){const q=qs[k];if(q.kind==='mcq')res.push({ok:ans[k]===q.a});else{try{const[ok,m]=await pyJSON('json.dumps(grade_code(json.loads(_q),_c))',{_q:JSON.stringify(q),_c:ans[k]||''});res.push({ok,m})}catch(e){res.push({ok:false,m:e.message})}}}
    right=res.filter(r=>r.ok).length;score=Math.round(100*right/qs.length);pass=score>=PASS}
   R.attempts.push({t:Date.now(),score,kind,n:qs.length});if(pass){R.passed=true;R.fails=0}else{R.fails++;if(R.fails>=TRIES)R.lockUntil=Date.now()+cfg.wait}save();
   if(cfg.place)$$('.subtest').forEach(e=>e!==el&&e.rehome&&e.rehome());
   const left=cfg.place?0:TRIES-R.fails;
   el.innerHTML=`<div class="card"><div class="score ${pass?'pass':'fail'}">${score}%</div><p class="sub" style="margin-top:6px">${right} of ${qs.length} correct · ${pass?'<b>Passed.</b> Well done.':cfg.place?`Your place to start is Module ${cfg.place}. Have a look at the answers below.`:`<b>Not passed.</b> You need ${PASS}%.`} ${!pass&&left>0?`${left} ${left===1?'try':'tries'} left. The next test has new questions.`:''}${!pass&&left<=0&&!cfg.place?`The test is now locked for ${fmtT(cfg.wait)}. Go back over this material first.`:''}</p>
    <div class="row">${!pass&&left>0?'<button class="btn again">Try again</button>':''}<button class="btn done">${pass?'Continue':'Back to the test page'}</button></div>
    <h3 style="margin-top:18px;font-size:17px">Review your answers</h3>${qs.map((q,k)=>`<div class="rev"><span class="${res[k].ok?'ok':'no'}">${res[k].ok?'Correct':'Wrong'}</span> · <span class="rq">${mdl(q.kind==='mcq'?q.q:q.title)}</span>
     ${q.kind==='mcq'&&cfg.server?`${q.code?`<pre class="data">${esc(q.code)}</pre>`:''}<div>Right answer: ${res[k].correct&&res[k].correct.includes('\n')?`<pre>${esc(res[k].correct)}</pre>`:`<code>${esc(res[k].correct||'')}</code>`}${!res[k].ok&&ans[k]!=null?` · yours: <code>${esc(q.o[ans[k]])}</code>`:''}</div><div style="color:var(--muted)">${mdl(res[k].why||'')}${!res[k].ok&&res[k].wrong?'<br>'+mdl(res[k].wrong):''}</div>`
     :q.kind==='mcq'?`<div>Right answer: <code>${esc(q.o[q.a])}</code>${!res[k].ok&&ans[k]!=null?` · yours: <code>${esc(q.o[ans[k]])}</code>`:''}</div><div style="color:var(--muted)">${q.w?mdl((!res[k].ok&&ans[k]!=null&&q.w[ans[k]]?q.w[ans[k]]+' ':'')+q.why):esc(q.why)}</div>`
     :`${res[k].ok?'':`<div style="color:var(--bad)">${esc(res[k].m)}</div>`}<div style="color:var(--muted)">One answer:</div><pre>${esc(q.solution)}</pre>`}</div>`).join('')}</div>`;
   const ag=$('.again',el);if(ag)ag.onclick=()=>start(kind,n);$('.done',el).onclick=()=>{home();if(pass){const si=secs.indexOf(el.closest('section'));if(cfg.id.startsWith('exam')||si===secs.length-1)home();else show(si+1,0)}}}
  render()}
 home();el._home=home}
const titleOf=id=>secs.find(s=>s.id===id)?.dataset.title||id;
$$('.subtest').forEach(el=>LMETA.deep?mountTest(el,{id:el.dataset.sub,subs:[el.dataset.sub],bank:1,server:!!LMETA.server,bankId:LMETA.tests[el.dataset.sub].bank,...LMETA.tests[el.dataset.sub],wait:LMETA.tests[el.dataset.sub].wait==='sub'?WAIT_SUB:WAIT_EXAM,fixed:LMETA.tests[el.dataset.sub].mixed?{kind:'any',n:LMETA.tests[el.dataset.sub].counts[0]}:null}):mountTest(el,{id:el.dataset.sub,title:`Test yourself: ${titleOf(el.dataset.sub)}`,subs:[el.dataset.sub],wait:WAIT_SUB,counts:[3,5,10],
 intro:'Choose the kind and number of questions. Every test is built fresh from new real-world situations, so questions do not repeat.'}));
$$('.exam').forEach(el=>{el.innerHTML='<div class="exA"></div><div style="height:16px"></div><div class="exB"></div>';
 mountTest($('.exA',el),{id:'examA',title:'Exam 1: your choice of questions',subs:SUBS,wait:WAIT_EXAM,counts:[5,10,15],intro:LMETA.exam_intro});
 mountTest($('.exB',el),{id:'examB',title:'Exam 2: real-world coding',subs:SUBS,wait:WAIT_EXAM,fixed:{kind:'code',n:5},intro:'Five coding tasks from real situations, across the whole topic.'})});
const lockT=setInterval(()=>!secs[0].isConnected?clearInterval(lockT):$$('.subtest,.exA,.exB').forEach(el=>{const r=ST.tests[el.dataset.sub||(el.classList.contains('exA')?'examA':'examB')];if(r&&r.lockUntil&&el._home&&$('.lock',el))el._home()}),30e3);
/* ---------- mini project ---------- */
$$('.project').forEach(el=>{
 el.innerHTML=`<div class="dh"><span class="pill accent">Mini project</span><b>${esc(LMETA.project_title)}</b><span class="count">${ST.project?'Passed':''}</span></div>
  <textarea class="editor ed" style="min-height:320px" spellcheck="false" aria-label="Your project code"></textarea><div class="row"><button class="btn chk">Run the tests</button></div><div class="fb" role="status"></div>`;
 const ed=$('.ed',el);try{ed.value=localStorage.getItem(KEY+'-proj')||STARTER}catch(e){ed.value=STARTER}
 ed.addEventListener('input',()=>{try{localStorage.setItem(KEY+'-proj',ed.value)}catch(e){}});tabKeys(ed);const m=$('.fb',el);
 $('.chk',el).onclick=async()=>{const b=$('.chk',el);b.disabled=true;b.textContent='Testing…';
  try{const[ok,txt]=await runCode(ed.value+'\n'+TESTS_PY);
   if(ok){ST.project=true;save();m.className='fb good';m.innerHTML='<b>All tests passed.</b> '+esc(LMETA.project_ok);$('.count',el).textContent='Passed'}
   else{m.className='fb bad';m.innerHTML='<b>Not yet.</b> '+esc(txt.split('\n').filter(Boolean).pop().replace(/^AssertionError: ?/,''))}}
  catch(e){m.className='fb bad';m.textContent=e.message}b.disabled=false;b.textContent='Run the tests'}});
show(ST.pos.sec||0,ST.pos.page||0,false);
window.onpopstate=(e=>{if(e.state&&'sec' in e.state){show._pop=1;show(e.state.sec,e.state.page);show._pop=0}});
/* ---------- animated explainers: step-by-step grids built from real numpy/pandas output ---------- */
$$('figure.anim').forEach(fig=>{const A=JSON.parse(fig.dataset.a);let i=0,timer=null;const N=A.frames.length;
 const still=matchMedia('(prefers-reduced-motion: reduce)').matches;
 fig.innerHTML=`<figcaption class="at"><span class="ak">Explainer</span>${mdl(A.title)}</figcaption><div class="stage"></div><p class="cap" aria-live="polite"></p>
  <div class="actl"><button class="btn line sm ab" data-d="-1" aria-label="Previous step">Back</button><button class="btn sm ap" aria-label="Play">Play</button><button class="btn line sm ab" data-d="1" aria-label="Next step">Next</button><span class="an"></span><span class="adots" aria-hidden="true">${A.frames.map(()=>'<i></i>').join('')}</span></div>`;
 const stage=$('.stage',fig),cap=$('.cap',fig),play=$('.ap',fig);
 const grid=g=>{const has=(l,r,c)=>l.some(x=>x[0]===r&&x[1]===c);
  let h=`<div class="ag"><div class="al">${mdl(g.label)}</div><table>`;
  if(g.cols)h+=`<tr>${g.rows?'<th></th>':''}${g.cols.map(c=>`<th>${esc(c)}</th>`).join('')}</tr>`;
  g.cells.forEach((row,r)=>{h+='<tr>'+(g.rows?`<th>${esc(g.rows[r])}</th>`:'')+row.map((v,c)=>`<td class="${has(g.hl,r,c)?'hl':''}${has(g.mark,r,c)?' mk':''}${has(g.ghost,r,c)?' gh':''}">${esc(v)}</td>`).join('')+'</tr>'});
  return h+'</table></div>'};
 function go(k){i=(k+N)%N;const f=A.frames[i];
  const code=f.items.filter(x=>x.k==='t').map(x=>`<pre class="acode">${esc(x.t)}</pre>`).join('');
  stage.innerHTML=code+'<div class="arow">'+f.items.filter(x=>x.k!=='t').map(x=>x.k==='g'?grid(x):`<div class="aop">${esc(x.t)}</div>`).join('')+'</div>';
  if(!still){stage.classList.remove('in');void stage.offsetWidth;stage.classList.add('in')}
  cap.innerHTML=mdl(f.cap);$('.an',fig).textContent=`Step ${i+1} of ${N}`;
  $$('.adots i',fig).forEach((d,j)=>d.classList.toggle('on',j===i));$('[data-d="-1"]',fig).disabled=i===0}
 function stop(){clearInterval(timer);timer=null;play.textContent='Play';play.setAttribute('aria-label','Play')}
 play.onclick=()=>{if(timer)return stop();if(i===N-1)go(0);play.textContent='Pause';play.setAttribute('aria-label','Pause');
  timer=setInterval(()=>{if(i===N-1||!fig.isConnected)return stop();go(i+1)},still?6000:4200)};
 $$('.ab',fig).forEach(b=>b.onclick=()=>{stop();go(i+ +b.dataset.d)});go(0)});
