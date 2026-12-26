const PASS=80, TRIES=3, WAIT_SUB=60*60e3, WAIT_EXAM=3*60*60e3;
const $=(s,r=document)=>r.querySelector(s), $$=(s,r=document)=>[...r.querySelectorAll(s)];
const esc=t=>String(t).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const mdl=t=>esc(t).replace(/`([^`]+)`/g,(_,c)=>'<code>'+c.replace(/\*/g,'&#42;')+'</code>').replace(/\*\*([^*]+)\*\*/g,'<b>$1</b>');
/* ---------- tabs ---------- */
$$('.tabs button').forEach(b=>b.onclick=()=>{$$('.tabs button').forEach(x=>x.setAttribute('aria-selected',x===b));
 $('#lesson').hidden=b.dataset.tab!=='lesson';$('#plan').hidden=b.dataset.tab!=='plan';scrollTo(0,0)});
/* ---------- saved state (this browser, in the sample) ---------- */
const KEY='aa-'+(LMETA.course||'pf')+'-'+LMETA.slug;
let ST={drills:{},quiz:{},project:false,tests:{},seen:{},pos:{sec:0,page:0},read:{}};
try{ST=Object.assign(ST,JSON.parse(localStorage.getItem(KEY)||'{}'))}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(ST))}catch(e){}paint()}
$('#reset').onclick=()=>{if(confirm('Clear all progress, test results and waiting times in this sample?')){try{localStorage.removeItem(KEY);localStorage.removeItem(KEY+'-proj')}catch(e){}location.reload()}};
/* ---------- Python in the browser ---------- */
let pyP=null;const ps=$('#pystat');
function pyState(c,t){ps.className='pystat '+c;ps.lastElementChild.textContent=t}
function py(){if(!pyP){pyState('busy','Starting Python…');const t0=Date.now();
 pyP=new Promise((ok,no)=>{const timer=setTimeout(()=>no(new Error('Python is taking too long to start. This happens on a slow or blocked connection. Press Run to try again.')),(LMETA.packages||[]).length?150000:60000);
  const tick=setInterval(()=>pyState('busy',`Starting Python… ${Math.round((Date.now()-t0)/1000)} s (first time only)`),1000);
  const done=(f,v)=>{clearTimeout(timer);clearInterval(tick);f(v)};
  const s=document.createElement('script');s.src='https://cdn.jsdelivr.net/pyodide/v0.27.2/full/pyodide.js';
  s.onload=async()=>{try{const p=await loadPyodide();if(LMETA.packages&&LMETA.packages.length){pyState('busy','Loading '+LMETA.packages.join(', ')+'… (first time only)');await p.loadPackage(LMETA.packages)}p.runPython("import os\nos.environ['MPLBACKEND']='agg'\n"+PY_SRC);pyState('ok','Python ready');done(ok,p)}catch(e){done(no,e)}};
  s.onerror=()=>done(no,new Error('Python could not load. Check the internet connection and press Run again.'));document.head.append(s)});
 pyP.catch(e=>{pyP=null;pyState('err','Python did not start')})}
 return pyP}
setTimeout(()=>py().catch(()=>{}),800);   // start loading Python while the student reads
async function pyJSON(code,vars){const p=await py();for(const k in vars)p.globals.set(k,vars[k]);return JSON.parse(p.runPython('import json\n'+code))}
async function runCode(code){const p=await py();p.globals.set('_src',code);
 return p.runPython(`import io,contextlib,sys\n_o=io.StringIO()\ntry:\n    with contextlib.redirect_stdout(_o), contextlib.redirect_stderr(_o): exec(_src,{})\n    _r=[True,_o.getvalue()]\nexcept Exception as _e:\n    _r=[False,_o.getvalue()+type(_e).__name__+': '+str(_e)]\n_imgs=[]\nif 'matplotlib.pyplot' in sys.modules:\n    import matplotlib.pyplot as _plt, base64 as _b64\n    for _n in _plt.get_fignums():\n        _buf=io.BytesIO(); _plt.figure(_n).savefig(_buf,format='png',dpi=90,bbox_inches='tight'); _imgs.append(_b64.b64encode(_buf.getvalue()).decode())\n    _plt.close('all')\n_r.append(_imgs)\n_r`).toJs()}
function showImgs(out,imgs){out.parentNode.querySelectorAll('img.plot').forEach(i=>i.remove());(imgs||[]).forEach(b=>{const im=new Image();im.className='plot';im.alt='Chart drawn by your code';im.src='data:image/png;base64,'+b;out.after(im)})}
function tabKeys(ed){ed.addEventListener('keydown',e=>{if(e.key==='Tab'&&!e.shiftKey){e.preventDefault();const s=ed.selectionStart;ed.value=ed.value.slice(0,s)+'    '+ed.value.slice(ed.selectionEnd);ed.selectionStart=ed.selectionEnd=s+4}})}
/* ---------- one part at a time ---------- */
const secs=$$('#lesson main section');
function show(si,pi,scroll=true){si=Math.max(0,Math.min(secs.length-1,si));const sec=secs[si],pages=$$('.page',sec);pi=Math.max(0,Math.min(pages.length-1,pi));
 secs.forEach((s,i)=>s.hidden=i!==si);pages.forEach((p,i)=>p.hidden=i!==pi);
 ST.pos={sec:si,page:pi};(ST.read[sec.id]=ST.read[sec.id]||[])[pi]=1;
 let pg=$('.pager',sec);if(!pg){pg=document.createElement('div');pg.className='pager';sec.append(pg);
  const no=document.createElement('div');no.className='pageno';sec.querySelector('h2').after(no)}
 const last=si===secs.length-1&&pi===pages.length-1, nextTitle=pi<pages.length-1?'Next':`Next: ${secs[si+1]?.dataset.title||''}`;
 pg.innerHTML=`<button class="btn bk" ${si===0&&pi===0?'disabled':''}>Back</button><span class="pd">${pages.map((_,i)=>`<i class="${i===pi?'on':ST.read[sec.id]?.[i]?'seen':''}"></i>`).join('')}</span>${last?'':`<button class="btn main nx">${esc(nextTitle)}</button>`}`;
 $('.pageno',sec).textContent=pages.length>1?`Part ${pi+1} of ${pages.length}`:'';
 $('.bk',pg).onclick=()=>pi>0?show(si,pi-1):show(si-1,999);const nx=$('.nx',pg);if(nx)nx.onclick=()=>pi<pages.length-1?show(si,pi+1):show(si+1,0);
 $$('nav.side a').forEach(a=>a.classList.toggle('on',a.dataset.sec===sec.id));
 const pageEl=pages[pi];pageEl.style.animation='none';void pageEl.offsetWidth;pageEl.style.animation='';
 $$('.drill',pageEl).forEach(d=>d._load&&d._load());
 if(!show._pop){const st={sec:si,page:pi};if(show._init)history.pushState(st,'');else{history.replaceState(st,'');show._init=1}}
 save();if(scroll)scrollTo({top:0,behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth'})}
$$('nav.side a').forEach(a=>a.onclick=e=>{e.preventDefault();show(secs.findIndex(s=>s.id===a.dataset.sec),0)});
function secDone(sec){const id=sec.id;
 if(SUBS.includes(id))return !!ST.tests[id]?.passed;
 if(id==='exam')return !!(ST.tests.examA?.passed&&ST.tests.examB?.passed);
 if(id==='project')return ST.project;
 const qs=$$('.quiz',sec).every(q=>ST.quiz[q.dataset.k]);const pages=$$('.page',sec).length;
 return qs&&(ST.read[id]||[]).filter(Boolean).length>=pages}
function paint(){let n=0;secs.forEach(s=>{const d=secDone(s);if(d)n++;});const all=n===secs.length;if(ST.complete!==all){ST.complete=all;try{localStorage.setItem(KEY,JSON.stringify(ST))}catch(e){}}secs.forEach(s=>{const d=secDone(s);$(`nav a[data-sec="${s.id}"]`)?.classList.toggle('done',d)});
 $('#prog').textContent=`${n} of ${secs.length} topics done`;$('#barI').style.width=(100*n/secs.length)+'%'}
/* ---------- example blocks ---------- */
$$('.ex').forEach(ex=>{const b=$('.run',ex),out=$('.out',ex),ta=$('textarea.code',ex),undo=$('.reset2',ex);if(!b)return;
 const orig=ta.value;const fit=()=>{ta.rows=Math.max(2,ta.value.split('\n').length)};tabKeys(ta);
 ta.addEventListener('input',()=>{undo.hidden=ta.value===orig;fit()});undo.onclick=()=>{ta.value=orig;undo.hidden=true;fit();out.hidden=true};
 b.onclick=async()=>{b.disabled=true;out.hidden=false;out.classList.remove('err');out.textContent=ps.classList.contains('ok')?'Running…':'Starting Python (first time only)…';b.textContent='Running…';
  try{const[ok,txt,imgs]=await runCode(ta.value);showImgs(out,imgs);out.textContent=txt||(imgs&&imgs.length?'(chart below)':'(it ran, with no printed output)');out.classList.toggle('err',!ok)}catch(e){out.textContent=e.message;out.classList.add('err')}
  b.disabled=false;b.textContent='Run'}});
/* ---------- quick checks inside the reading ---------- */
$$('.quiz').forEach((el,k)=>{const d=JSON.parse(el.dataset.q);el.dataset.k='q'+k;const order=[0,1,2,3].sort(()=>Math.random()-.5);
 el.innerHTML=`<div class="qh">Quick check</div><div class="qq">${mdl(d.q)}</div>${order.map(i=>`<button data-i="${i}">${mdl(d.o[i])}</button>`).join('')}<div class="why" role="status"></div>`;
 $$('button',el).forEach(b=>b.onclick=()=>{const ok=+b.dataset.i===d.a;b.classList.add(ok?'right':'wrong');$('.why',el).textContent=(ok?'Right. ':'Not quite. ')+d.why;if(ok){ST.quiz['q'+k]=1;save()}})});
/* ---------- practice drills: a new example every time ---------- */
$$('.drill').forEach(el=>{const name=el.dataset.drill;let ex=null,tries=0,loaded=false;
 const rec=()=>ST.drills[name]||(ST.drills[name]={solved:0,seed:Math.floor(Math.random()*1e9)});
 el.innerHTML=`<div class="dh"><span class="tag">Practice</span><b class="ti">Practice</b><span class="count"></span></div><div class="prompt"></div><div class="data"></div>
  <textarea class="ed" spellcheck="false" aria-label="Your code"></textarea><div class="row"><button class="btn main chk">Run and check</button><button class="btn hint">Hint</button><button class="btn ans" hidden>Show the answer</button></div><div class="msg" role="status"></div>`;
 const q=s=>$(s,el),msg=(c,h)=>{const m=q('.msg');m.className='msg '+c;m.innerHTML=h};tabKeys(q('.ed'));
 const count=()=>{const s=rec().solved;q('.count').innerHTML=`Solved ${s}<span class="dots">${[0,1,2,3,4].map(i=>`<i class="${i<s?'on':''}"></i>`).join('')}</span>`};
 async function load(){loaded=true;q('.ti').textContent='Loading Python…';try{ex=await pyJSON('json.dumps(make(_n,_s))',{_n:name,_s:rec().seed});tries=0;
  q('.ti').textContent=ex.title;q('.prompt').innerHTML=mdl(ex.prompt);q('.data').textContent=ex.setup;q('.ed').value=ex.starter;q('.ans').hidden=true;q('.msg').className='msg';count()}
  catch(e){q('.ti').textContent='Practice';msg('bad',esc(e.message))}}
 el._load=()=>{if(!loaded)load()};
 q('.chk').onclick=async()=>{if(!ex)return load();const b=q('.chk');b.disabled=true;b.textContent='Checking…';
  try{const[ok,m,out]=await pyJSON('json.dumps(grade(json.loads(_ex),_code))',{_ex:JSON.stringify(ex),_code:q('.ed').value});const o=out?`<pre>${esc(out)}</pre>`:'';
   if(ok){rec().solved++;rec().seed=Math.floor(Math.random()*1e9);save();count();
    msg('good',`<b>Correct!</b> Try another example with new data, or move on when you are sure.${o}<div class="row"><button class="btn main nx2">Next example</button></div>`);q('.nx2').onclick=load}
   else{tries++;msg('bad',esc(m)+o);if(tries>=2)q('.ans').hidden=false}}catch(e){msg('bad',esc(e.message))}b.disabled=false;b.textContent='Run and check'};
 q('.hint').onclick=()=>ex&&msg('info','<b>Hint.</b> '+mdl(ex.hint));
 q('.ans').onclick=()=>{q('.ed').value=ex.solution;msg('info','Here is one answer. Read it and run it, then press <b>Next example</b> to try a fresh one yourself.<div class="row"><button class="btn nx2">Next example</button></div>');q('.nx2').onclick=()=>{rec().seed=Math.floor(Math.random()*1e9);save();load()}}});
/* ---------- tests: fresh questions, 80% to pass, three tries, then a wait ---------- */
const fmtT=ms=>{const m=Math.ceil(ms/60e3);return m>=60?`${Math.floor(m/60)} h ${m%60} min`:`${m} min`};
function testRec(id){return ST.tests[id]||(ST.tests[id]={attempts:[],fails:0,lockUntil:0,passed:false})}
function mountTest(el,cfg){ // cfg: {id,title,subs,wait,fixed:{kind,n}|null,counts:[...],intro}
 const R=testRec(cfg.id);
 function home(){const now=Date.now();if(R.lockUntil&&now>=R.lockUntil){R.lockUntil=0;R.fails=0;save()}
  const best=R.attempts.length?Math.max(...R.attempts.map(a=>a.score)):null;
  const hist=R.attempts.length?`<div class="hist">Your attempts: ${R.attempts.slice(-6).map(a=>`<b>${a.score}%</b> (${a.kind==='both'?'mixed':a.kind==='mcq'?'multiple choice':'coding'}, ${a.n} q)`).join(' · ')}${best!==null?` · best <b>${best}%</b>`:''}</div>`:'';
  const status=R.passed?`<div class="msg good" style="display:block"><b>Passed.</b> You can take it again any time for practice; each test has new questions.</div>`:'';
  const locked=R.lockUntil>now;
  const chooser=cfg.fixed?`<p class="sub">${cfg.fixed.n} real-world coding tasks. Write the code for each one; your answers are checked when you finish.</p>`:
   `<div class="olab">What kind of questions?</div><div class="opts" role="radiogroup">${[['mcq','Multiple choice'],['code','Coding'],['both','Both']].map(([v,l],i)=>`<label><input type="radio" name="k-${cfg.id}" value="${v}" ${i===2?'checked':''}>${l}</label>`).join('')}</div>
    <div class="olab">How many questions?</div><div class="opts">${cfg.counts.map((c,i)=>`<label><input type="radio" name="n-${cfg.id}" value="${c}" ${i===0?'checked':''}>${c}</label>`).join('')}</div>`;
  el.innerHTML=`<div class="card"><h3>${esc(cfg.title)}</h3><p class="sub">${cfg.intro} Pass mark ${PASS}%. ${locked?'':`Tries left: <b>${TRIES-R.fails}</b> of ${TRIES}.`}</p>${status}
   ${locked?`<div class="lock"><b>This test is locked for ${fmtT(R.lockUntil-now)}.</b> You did not reach ${PASS}% in three tries. Go back through the material above, run the examples and do the practice. The test opens again at ${new Date(R.lockUntil).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'})}.</div>`
   :`${chooser}<div class="row"><button class="btn gold go">Start the test</button></div>`}${hist}</div>`;
  const go=$('.go',el);if(go)go.onclick=()=>{const kind=cfg.fixed?cfg.fixed.kind:$(`input[name="k-${cfg.id}"]:checked`,el).value,n=cfg.fixed?cfg.fixed.n:+$(`input[name="n-${cfg.id}"]:checked`,el).value;start(kind,n)}}
 async function start(kind,n){el.innerHTML=`<div class="card"><h3>${esc(cfg.title)}</h3><p class="sub">Building a new test…</p></div>`;
  let qs;try{qs=await pyJSON('json.dumps(make_test(json.loads(_subs),_k,_n,_seed,json.loads(_seen)))',{_subs:JSON.stringify(cfg.subs),_k:kind,_n:n,_seed:Math.floor(Math.random()*1e9),_seen:JSON.stringify(Object.keys(ST.seen))})}
  catch(e){el.innerHTML=`<div class="card"><h3>${esc(cfg.title)}</h3><div class="msg bad" style="display:block">${esc(e.message)}</div><div class="row"><button class="btn back">Back</button></div></div>`;$('.back',el).onclick=home;return}
  window.__lastTest=qs;qs.forEach(q=>ST.seen[q.key]=(ST.seen[q.key]||0)+1);save();
  const ans=qs.map(q=>q.kind==='mcq'?null:q.starter);let i=0;
  function render(){const q=qs[i];
   el.innerHTML=`<div class="card"><div class="qn">Question ${i+1} of ${qs.length} · ${q.kind==='mcq'?'Multiple choice':'Coding'}</div>${q.kind==='mcq'
    ?`<div class="qtext">${mdl(q.q)}</div>${q.code?`<pre class="data">${esc(q.code)}</pre>`:''}${q.o.map((o,j)=>`<button class="choice" data-j="${j}" aria-pressed="${ans[i]===j}">${esc(o)}</button>`).join('')}`
    :`<div class="qtext">${mdl(q.title)}</div><div class="prompt">${mdl(q.prompt)}</div>${q.setup?`<div class="data">${esc(q.setup)}</div>`:''}<textarea class="ed" spellcheck="false" aria-label="Your code">${esc(ans[i]||'')}</textarea>
     <div class="row"><button class="btn tryrun">Run my code</button></div><pre class="out" hidden></pre>`}
    <div class="row" style="margin-top:14px"><button class="btn prev" ${i?'':'disabled'}>Previous</button><button class="btn main nextq">${i<qs.length-1?'Next question':'Finish and mark'}</button></div></div>`;
   $$('.choice',el).forEach(b=>b.onclick=()=>{ans[i]=+b.dataset.j;$$('.choice',el).forEach(x=>x.setAttribute('aria-pressed',x===b))});
   const ed=$('.ed',el);if(ed){tabKeys(ed);ed.oninput=()=>ans[i]=ed.value;
    $('.tryrun',el).onclick=async()=>{const o=$('.out',el);o.hidden=false;o.textContent='Running…';try{const[ok,txt]=await runCode(q.setup+'\n'+ed.value);o.textContent=txt||'(it ran, with no printed output)';o.classList.toggle('err',!ok)}catch(e){o.textContent=e.message}}}
   $('.prev',el).onclick=()=>{i--;render()};
   $('.nextq',el).onclick=()=>{if(q.kind==='mcq'&&ans[i]==null){$('.nextq',el).textContent='Choose an answer first';setTimeout(()=>$('.nextq',el)&&($('.nextq',el).textContent=i<qs.length-1?'Next question':'Finish and mark'),1300);return}
    if(i<qs.length-1){i++;render()}else mark()}}
  async function mark(){el.innerHTML=`<div class="card"><h3>Marking…</h3></div>`;const res=[];
   for(let k=0;k<qs.length;k++){const q=qs[k];if(q.kind==='mcq')res.push({ok:ans[k]===q.a});else{try{const[ok,m]=await pyJSON('json.dumps(grade_code(json.loads(_q),_c))',{_q:JSON.stringify(q),_c:ans[k]||''});res.push({ok,m})}catch(e){res.push({ok:false,m:e.message})}}}
   const right=res.filter(r=>r.ok).length,score=Math.round(100*right/qs.length),pass=score>=PASS;
   R.attempts.push({t:Date.now(),score,kind,n:qs.length});if(pass){R.passed=true;R.fails=0}else{R.fails++;if(R.fails>=TRIES)R.lockUntil=Date.now()+cfg.wait}save();
   const left=TRIES-R.fails;
   el.innerHTML=`<div class="card"><div class="score ${pass?'pass':'fail'}">${score}%</div><p class="sub" style="margin-top:6px">${right} of ${qs.length} correct · ${pass?'<b>Passed.</b> Well done.':`<b>Not passed.</b> You need ${PASS}%.`} ${!pass&&left>0?`${left} ${left===1?'try':'tries'} left. The next test has new questions.`:''}${!pass&&left<=0?`The test is now locked for ${fmtT(cfg.wait)}. Go back over this material first.`:''}</p>
    <div class="row">${!pass&&left>0?'<button class="btn gold again">Try again</button>':''}<button class="btn done">${pass?'Continue':'Back to the test page'}</button></div>
    <h3 style="margin-top:18px;font-size:17px">Review your answers</h3>${qs.map((q,k)=>`<div class="rev"><span class="${res[k].ok?'ok':'no'}">${res[k].ok?'Correct':'Wrong'}</span> · <span class="rq">${mdl(q.kind==='mcq'?q.q:q.title)}</span>
     ${q.kind==='mcq'?`<div>Right answer: <code>${esc(q.o[q.a])}</code>${!res[k].ok&&ans[k]!=null?` · yours: <code>${esc(q.o[ans[k]])}</code>`:''}</div><div style="color:var(--muted)">${esc(q.why)}</div>`
     :`${res[k].ok?'':`<div style="color:var(--bad)">${esc(res[k].m)}</div>`}<div style="color:var(--muted)">One answer:</div><pre>${esc(q.solution)}</pre>`}</div>`).join('')}</div>`;
   const ag=$('.again',el);if(ag)ag.onclick=()=>start(kind,n);$('.done',el).onclick=()=>{home();if(pass){const si=secs.indexOf(el.closest('section'));if(cfg.id.startsWith('exam'))home();else show(si+1,0)}}}
  render()}
 home();el._home=home}
const titleOf=id=>secs.find(s=>s.id===id)?.dataset.title||id;
$$('.subtest').forEach(el=>mountTest(el,{id:el.dataset.sub,title:`Test yourself: ${titleOf(el.dataset.sub)}`,subs:[el.dataset.sub],wait:WAIT_SUB,counts:[3,5,10],
 intro:'Choose the kind and number of questions. Every test is built fresh from new real-world situations, so questions do not repeat.'}));
$$('.exam').forEach(el=>{el.innerHTML='<div class="exA"></div><div style="height:16px"></div><div class="exB"></div>';
 mountTest($('.exA',el),{id:'examA',title:'Exam 1: your choice of questions',subs:SUBS,wait:WAIT_EXAM,counts:[5,10,15],intro:LMETA.exam_intro});
 mountTest($('.exB',el),{id:'examB',title:'Exam 2: real-world coding',subs:SUBS,wait:WAIT_EXAM,fixed:{kind:'code',n:5},intro:'Five coding tasks from real situations, across the whole topic.'})});
setInterval(()=>$$('.subtest,.exA,.exB').forEach(el=>{const r=ST.tests[el.dataset.sub||(el.classList.contains('exA')?'examA':'examB')];if(r&&r.lockUntil&&el._home&&$('.lock',el))el._home()}),30e3);
/* ---------- mini project ---------- */
$$('.project').forEach(el=>{
 el.innerHTML=`<div class="dh"><span class="tag">Mini project</span><b>${esc(LMETA.project_title)}</b><span class="count">${ST.project?'Passed':''}</span></div>
  <textarea class="ed" style="min-height:320px" spellcheck="false" aria-label="Your project code"></textarea><div class="row"><button class="btn main chk">Run the tests</button></div><div class="msg" role="status"></div>`;
 const ed=$('.ed',el);try{ed.value=localStorage.getItem(KEY+'-proj')||STARTER}catch(e){ed.value=STARTER}
 ed.addEventListener('input',()=>{try{localStorage.setItem(KEY+'-proj',ed.value)}catch(e){}});tabKeys(ed);const m=$('.msg',el);
 $('.chk',el).onclick=async()=>{const b=$('.chk',el);b.disabled=true;b.textContent='Testing…';
  try{const[ok,txt]=await runCode(ed.value+'\n'+TESTS_PY);
   if(ok){ST.project=true;save();m.className='msg good';m.innerHTML='<b>All tests passed.</b> '+esc(LMETA.project_ok);$('.count',el).textContent='Passed'}
   else{m.className='msg bad';m.innerHTML='<b>Not yet.</b> '+esc(txt.split('\n').filter(Boolean).pop().replace(/^AssertionError: ?/,''))}}
  catch(e){m.className='msg bad';m.textContent=e.message}b.disabled=false;b.textContent='Run the tests'}});
/* ---------- steps panel: fold away on wide screens, slide out on phones ---------- */
const narrow=()=>matchMedia('(max-width:900px)').matches, tg=$('#stoggle'), scrim=$('#scrim');
function setSide(open){if(narrow()){document.body.classList.toggle('open',open);document.body.classList.remove('closed');scrim.hidden=!open;if(open)$('#side a.on, #side a')?.focus()}
 else{document.body.classList.toggle('closed',!open);document.body.classList.remove('open');scrim.hidden=true;ST.side=open;save()}
 tg.setAttribute('aria-expanded',open);$('.sl',tg).textContent=narrow()?'Steps':open?'Hide steps':'Show steps'}
tg.onclick=()=>setSide(narrow()?!document.body.classList.contains('open'):document.body.classList.contains('closed'));
$('#sideclose').onclick=()=>{setSide(false);tg.focus()};scrim.onclick=()=>setSide(false);
addEventListener('keydown',e=>{if(e.key==='Escape'&&document.body.classList.contains('open')){setSide(false);tg.focus()}});
$$('#side a').forEach(a=>a.addEventListener('click',()=>{if(narrow())setSide(false)}));
let wasNarrow=narrow();addEventListener('resize',()=>{if(narrow()!==wasNarrow){wasNarrow=narrow();setSide(!wasNarrow&&ST.side!==false)}});
setSide(!narrow()&&ST.side!==false);
/* sidebar levels: this lesson's steps, or the whole course */
function sidePanel(which){$('#pSteps').hidden=which!=='steps';$('#pCourse').hidden=which!=='course';$('#toCourse').classList.toggle('hide',which==='course');$('#side').scrollTop=0;
 if(which==='course')$('#pCourse .lsn.cur').focus();else $('#side a.on')?.focus()}
$('#toCourse').onclick=()=>sidePanel('course');
$('#pCourse .lsn[data-open]').onclick=()=>sidePanel('steps');
show(ST.pos.sec||0,ST.pos.page||0,false);
addEventListener('popstate',e=>{if(e.state&&'sec' in e.state){show._pop=1;show(e.state.sec,e.state.page);show._pop=0}});
$$('.road a[data-slug]').forEach(b=>{try{if(JSON.parse(localStorage.getItem('aa-'+(LMETA.course||'pf')+'-'+b.dataset.slug)||'{}').complete)b.classList.add('done')}catch(e){}});
$$('#pCourse .lsn[data-slug]').forEach(b=>{try{if(JSON.parse(localStorage.getItem('aa-'+(LMETA.course||'pf')+'-'+b.dataset.slug)||'{}').complete){b.classList.add('done');b.setAttribute('aria-label',b.getAttribute('aria-label')+', completed')}}catch(e){}});
$$('#pCourse .lsn[data-locked]').forEach(b=>b.onclick=()=>{const t=$('#toast');t.textContent='This lesson is being written. It opens here as soon as it is ready.';t.classList.add('show');clearTimeout(t._h);t._h=setTimeout(()=>t.classList.remove('show'),2600)});
/* ---------- animated explainers: step-by-step grids built from real numpy/pandas output ---------- */
$$('figure.anim').forEach(fig=>{const A=JSON.parse(fig.dataset.a);let i=0,timer=null;const N=A.frames.length;
 const still=matchMedia('(prefers-reduced-motion: reduce)').matches;
 fig.innerHTML=`<figcaption class="at"><span class="ak">Explainer</span>${mdl(A.title)}</figcaption><div class="stage"></div><p class="cap" aria-live="polite"></p>
  <div class="actl"><button class="ab" data-d="-1" aria-label="Previous step">Back</button><button class="ap" aria-label="Play">Play</button><button class="ab" data-d="1" aria-label="Next step">Next</button><span class="an"></span><span class="adots" aria-hidden="true">${A.frames.map(()=>'<i></i>').join('')}</span></div>`;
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
  timer=setInterval(()=>{if(i===N-1)return stop();go(i+1)},still?6000:4200)};
 $$('.ab',fig).forEach(b=>b.onclick=()=>{stop();go(i+ +b.dataset.d)});go(0)});
