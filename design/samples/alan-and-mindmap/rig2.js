/* ---- Alan's body: his own picture cut into jointed layers, animated every frame ---- */
const RM=matchMedia('(prefers-reduced-motion: reduce)').matches;
const $a=id=>document.getElementById(id);
const P={svg:$a('alanSvg'),root:$a('aRoot'),head:$a('aHead'),cuff:$a('aCuff'),hand:$a('aHand'),shadow:$a('aShadow'),lids:$a('lids'),mIn:$a('mouthIn'),low:$a('lowLip')};
const RIG={mode:'idle',energy:0,lastWord:0,wave:-1,enter:-1,nextBlink:0,blink:-1,zoom:0,zoomT:0,
 cur:{ae:0,ah:0,tilt:0,nod:0,open:0,wide:.5}};
const VB_FULL=[57,-40,903,1600], VB_NEAR=[205,-30,610,1000];   // whole body, and head to thighs for talking
const lerp=(a,b,k)=>a+(b-a)*k, ease=p=>p<.5?2*p*p:1-Math.pow(-2*p+2,2)/2;
let VIS=[];
function shapesFor(word,start,dur){const ch=word.toLowerCase().replace(/[^a-z]/g,'');if(!ch)return;const step=dur/Math.max(1,ch.length);
 [...ch].forEach((c,i)=>{let v={open:.35,wide:.5};if(c==='a')v={open:1,wide:.7};else if('ei'.includes(c))v={open:.55,wide:1};
  else if('ou'.includes(c))v={open:.75,wide:.25};else if('mbp'.includes(c))v={open:0,wide:.5};else if('fv'.includes(c))v={open:.15,wide:.6};
  VIS.push({t:start+i*step,...v})})}
const setT=(el,v)=>el.setAttribute('transform',v);
function frame(now){
 if(mode==='voice'&&panel.classList.contains('open')){const t=now/1000,c=RIG.cur,m=RIG.mode;
  if(speaking&&now-RIG.lastWord>500)RIG.energy=Math.max(RIG.energy,.5);
  RIG.energy=Math.max(0,RIG.energy-.03);const e=RIG.energy;
  let ae=Math.sin(t*.9)*1.2,ah=Math.sin(t*1.3)*2,tilt=Math.sin(t*.7)*1.2,nod=0;
  if(m==='listening'){tilt=3.5+Math.sin(t*1.8)*.6;nod=Math.sin(t*2.2)*.8;ah=-4}
  if(m==='thinking'){tilt=-4;nod=-1.5;ae=3;ah=6}
  if(m==='speaking'){tilt=1.2+Math.sin(t*1.5)*1.8;nod=Math.sin(t*8)*e*1.8;ae=-4*(.3+e)+Math.sin(t*2.1)*3;ah=Math.sin(t*2.8)*9*(.4+e)}
  if(RIG.wave>=0){const p=(now-RIG.wave)/2300;if(p>=1)RIG.wave=-1;else{const up=Math.min(1,p*4,(1-p)*4);ae=lerp(ae,-16,up);ah=lerp(ah,-12+Math.sin(p*Math.PI*2*3)*24,up);tilt=lerp(tilt,4,up)}}
  if(now>RIG.nextBlink&&RIG.blink<0){RIG.blink=now;RIG.nextBlink=now+2400+Math.random()*2800}
  let lk=0;if(RIG.blink>=0){const p=(now-RIG.blink)/170;lk=p<1?Math.sin(p*Math.PI):0;if(p>=1)RIG.blink=-1}
  let o=0,w=.5;if(speaking){while(VIS.length&&VIS[0].t<now-90)VIS.shift();if(VIS.length&&VIS[0].t<=now+20)({open:o,wide:w}=VIS[0]);else o=e*.4*Math.abs(Math.sin(t*11))}else VIS=[];
  c.ae=lerp(c.ae,ae,.12);c.ah=lerp(c.ah,ah,.16);c.tilt=lerp(c.tilt,tilt,.09);c.nod=lerp(c.nod,nod,.3);c.open=lerp(c.open,o,.45);c.wide=lerp(c.wide,w,.35);
  // camera: full body for the entrance and wave, then closer while talking
  const zTarget=(RIG.enter>=0||RIG.wave>=0)?0:1;RIG.zoom=lerp(RIG.zoom,RM?zTarget:zTarget,RM?1:.035);
  const z=ease(Math.min(1,Math.max(0,RIG.zoom)));P.svg.setAttribute('viewBox',VB_FULL.map((v,i)=>lerp(v,VB_NEAR[i],z)).join(' '));
  let x=0,y=0;if(RIG.enter>=0){const p=Math.min(1,(now-RIG.enter)/1100),q=1-Math.pow(1-p,3);x=(1-q)*520;y=-Math.abs(Math.sin(p*Math.PI*5))*16*(1-q);if(p>=1)RIG.enter=-1}
  if(RM){x=0;y=0}
  const br=1+Math.sin(t*1.75)*.005,sw=RM?0:Math.sin(t*.8)*.5;
  setT(P.root,`translate(${x} ${y}) rotate(${sw} 510 1510) translate(510 1510) scale(1 ${br}) translate(-510 -1510)`);
  setT(P.shadow,`translate(${x} 0)`);
  setT(P.head,`rotate(${c.tilt+c.nod} 528 192)`);
  setT(P.cuff,`rotate(${c.ae} 390 548)`);setT(P.hand,`rotate(${c.ah} 345 500)`);
  P.lids.setAttribute('opacity',lk.toFixed(2));
  const ry=c.open*4.2,rx=11+c.wide*7;P.mIn.setAttribute('rx',rx.toFixed(1));P.mIn.setAttribute('ry',ry.toFixed(2));P.mIn.setAttribute('cy',(157.6+ry*.55).toFixed(2));
  setT(P.low,`translate(${(-c.open*.7).toFixed(2)} ${(c.open*4.6).toFixed(2)})`)}
 requestAnimationFrame(frame)}
requestAnimationFrame(frame);
let speaking=false,greeted=false;
