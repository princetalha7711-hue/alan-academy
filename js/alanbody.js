// Alan's body: the owner's picture of Alan, cut into jointed layers (img/alan-rig.svg, made by
// design/samples/alan-and-mindmap/cut_layers.py) and animated every frame. A small full-body Alan stands in the
// corner; tapping him offers three ways to talk: type, speak to type, and a spoken conversation.
// Voice uses the browser's own speech tools until an xAI voice key is added (HANDOVER.md section 5b).
const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;
const SR = window.SpeechRecognition || window.webkitSpeechRecognition, TTS = 'speechSynthesis' in window;
const VB_FULL = [57, -40, 903, 1600], VB_NEAR = [205, -30, 610, 1000];
const lerp = (a, b, k) => a + (b - a) * k, ease = (p) => (p < .5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2);
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
// What Alan says aloud: his written answer without markdown, code and formulas.
const plain = (t) => String(t).replace(/```[\s\S]*?```/g, ' (there is code in the chat) ').replace(/\$\$[\s\S]*?\$\$|\$[^$\n]+\$/g, ' (see the formula in the chat) ')
  .replace(/`([^`]+)`/g, '$1').replace(/[*_#>|]/g, '').replace(/\[([^\]]+)\]\([^)]+\)/g, '$1').replace(/\s+/g, ' ').trim();

export function mountAlan({ fab, openType, ask }) {
  const R = { mode: 'idle', energy: 0, lastWord: 0, wave: -1, enter: -1, nextBlink: 0, blink: -1, zoom: 0, near: false, nextWave: performance.now() + 4000,
    cur: { ae: 0, ah: 0, tilt: 0, nod: 0, open: 0, wide: .5 } };
  let P = null, VIS = [], speaking = false, rec = null, conv = false;
  fab.innerHTML = '<span class="abody" aria-hidden="true"></span><span class="aname">Ask Alan</span>';
  fab.setAttribute('aria-haspopup', 'menu'); fab.setAttribute('aria-expanded', 'false');
  document.body.insertAdjacentHTML('beforeend', `
    <div class="alanmenu" id="alanmenu" role="menu" aria-label="How do you want to talk to Alan?">
      <button role="menuitem" data-m="type"><b>Type a question</b><span>Chat in writing</span></button>
      <button role="menuitem" data-m="stt"><b>Speak, Alan types it</b><span>Your words go into the chat box</span></button>
      <button role="menuitem" data-m="voice"><b>Talk with Alan</b><span>Speak and he answers out loud</span></button>
    </div>
    <section class="alanstage" id="alanstage" aria-label="Talking with Alan" hidden>
      <header><b>Alan</b><select id="alang" aria-label="Language you speak"><option value="en-US">English</option><option value="en-GB">English (UK)</option><option value="ur-PK">اردو Urdu</option></select>
        <button class="x" id="astop" aria-label="Close the conversation">×</button></header>
      <div class="bub" id="abub" aria-live="polite"></div>
      <button class="orb" id="aorb" aria-label="Tap to talk to Alan"></button>
      <p class="st" id="ast" role="status">Tap Alan to talk</p><p class="warn" id="awarn" hidden></p>
    </section>`);
  const menu = document.getElementById('alanmenu'), stage = document.getElementById('alanstage'), orb = document.getElementById('aorb'),
    bub = document.getElementById('abub'), st = document.getElementById('ast'), warn = document.getElementById('awarn'), lang = document.getElementById('alang');

  fetch('/img/alan-rig.svg').then((r) => r.text()).then((svg) => {
    fab.querySelector('.abody').innerHTML = svg;
    const g = (id) => document.getElementById(id);
    P = { svg: g('alanSvg'), root: g('aRoot'), head: g('aHead'), cuff: g('aCuff'), hand: g('aHand'), shadow: g('aShadow'), lids: g('lids'), mIn: g('mouthIn'), low: g('lowLip') };
    P.svg.setAttribute('aria-hidden', 'true'); requestAnimationFrame(frame);
  }).catch(() => { fab.querySelector('.abody').innerHTML = '<img src="/img/alan.webp" alt="">'; });

  // ---- menu ----
  const openMenu = (o) => { menu.classList.toggle('open', o); fab.setAttribute('aria-expanded', o); if (o) menu.querySelector('button').focus(); };
  fab.onclick = () => { if (!stage.hidden) { closeStage(); return; } openMenu(!menu.classList.contains('open')); };
  menu.onclick = (e) => { const b = e.target.closest('button'); if (!b) return; openMenu(false);
    if (b.dataset.m === 'type') openType(); else if (b.dataset.m === 'stt') dictate(); else openStage(); };
  document.addEventListener('click', (e) => { if (menu.classList.contains('open') && !menu.contains(e.target) && !fab.contains(e.target)) openMenu(false); });
  addEventListener('keydown', (e) => { if (e.key !== 'Escape') return; if (menu.classList.contains('open')) { openMenu(false); fab.focus(); } else if (!stage.hidden) closeStage(); });

  // ---- speak, Alan types it ----
  function dictate() {
    openType(); const pin = document.getElementById('pin');
    if (!SR) { pin.placeholder = 'This browser cannot turn speech into text (Chrome, Edge and Safari can). Type instead.'; return; }
    const was = pin.placeholder; pin.placeholder = 'Listening… speak now'; let fin = '';
    const r = new SR(); r.lang = lang.value; r.interimResults = true;
    r.onresult = (e) => { let s = ''; for (const x of e.results) { s += x[0].transcript; if (x.isFinal) fin = s; } pin.value = s; };
    r.onerror = (e) => { pin.placeholder = { 'not-allowed': 'The microphone is blocked. Allow it for this site and try again.', 'no-speech': 'I did not hear anything. Try again.' }[e.error] || was; };
    r.onend = () => { if (pin.placeholder.startsWith('Listening')) pin.placeholder = was; if ((fin || pin.value).trim()) document.getElementById('pform').requestSubmit(); };
    r.start();
  }

  // ---- spoken conversation ----
  function openStage() {
    stage.hidden = false; orb.append(P ? P.svg : fab.querySelector('.abody').firstChild); fab.classList.add('away'); R.near = false; R.zoom = 0;
    R.enter = RM ? -1 : performance.now(); R.wave = performance.now() + (RM ? 0 : 1000);
    setTimeout(() => say("Hi! I am Alan. Tap me whenever you want to talk."), RM ? 0 : 1100);
    if (!SR) oops('This browser cannot hear you (Chrome, Edge and Safari can), but Alan can still read his answers to you from the chat.');
  }
  function closeStage() { stopAll(); stage.hidden = true; fab.querySelector('.abody').append(P?.svg || ''); fab.classList.remove('away'); R.near = false; R.zoom = 0; bub.innerHTML = ''; fab.focus(); }
  document.getElementById('astop').onclick = closeStage;
  orb.onclick = () => {
    if (speaking) { speechSynthesis.cancel(); speaking = false; conv = true; listen(); return; }
    if (conv || rec) { stopAll(); setState(null, 'Stopped. Tap Alan to talk again.'); return; }
    conv = true; listen();
  };
  const oops = (m) => { warn.textContent = m; warn.hidden = false; };
  const setState = (s, t) => { stage.dataset.state = s || ''; R.mode = s || 'idle'; if (t !== undefined) st.textContent = t; R.near = !!s; };
  function listen() {
    if (!SR) { conv = false; oops('This browser cannot hear you. Use "Type a question" instead.'); return; }
    if (TTS) speechSynthesis.cancel(); warn.hidden = true;
    rec = new SR(); rec.lang = lang.value; rec.interimResults = true; let fin = '';
    rec.onstart = () => setState('listening', 'Listening…');
    rec.onresult = (e) => { let s = ''; for (const x of e.results) { s += x[0].transcript; if (x.isFinal) fin = s; } bub.innerHTML = `<span class="you">${esc(s)}</span>`; };
    rec.onerror = (e) => { const m = { 'not-allowed': 'The microphone is blocked. Allow it for this site and try again.', network: 'Speech recognition needs an internet connection.' }[e.error]; if (m) { oops(m); conv = false; } };
    rec.onend = async () => {
      rec = null;
      if (!fin.trim()) { if (conv) setTimeout(() => conv && listen(), 400); else setState(null, 'Tap Alan to talk'); return; }
      setState('thinking', 'Alan is thinking…'); R.mode = 'thinking';
      const answer = await ask(fin); if (stage.hidden) return;
      say(plain(answer || 'Sorry, I could not answer that.'), () => { if (conv && !stage.hidden) listen(); });
    };
    rec.start();
  }
  function stopAll() { conv = false; speaking = false; if (rec) rec.abort(); rec = null; if (TTS) speechSynthesis.cancel(); setState(null); }

  // The best voice this device has, sentence by sentence, with the words lighting up as he says them.
  function bestVoice(l) {
    const vs = speechSynthesis.getVoices().filter((v) => v.lang.replace('_', '-').toLowerCase().startsWith(l.slice(0, 2).toLowerCase()));
    const score = (v) => { const n = v.name; let s = 0; if (/natural|neural|online/i.test(n)) s += 10; if (/premium|enhanced/i.test(n)) s += 6; if (/google/i.test(n)) s += 4;
      if (/andrew|guy|brian|christopher|eric|ryan|davis|roger|daniel|arthur|oliver|male/i.test(n)) s += 3; if (v.lang.replace('_', '-') === l) s += 2; return s; };
    return vs.sort((a, b) => score(b) - score(a))[0] || null;
  }
  function shapesFor(word, start, dur) {
    const ch = word.toLowerCase().replace(/[^a-z]/g, ''); if (!ch) return; const step = dur / Math.max(1, ch.length);
    [...ch].forEach((c, i) => { let v = { open: .35, wide: .5 }; if (c === 'a') v = { open: 1, wide: .7 }; else if ('ei'.includes(c)) v = { open: .55, wide: 1 };
      else if ('ou'.includes(c)) v = { open: .75, wide: .25 }; else if ('mbp'.includes(c)) v = { open: 0, wide: .5 }; else if ('fv'.includes(c)) v = { open: .15, wide: .6 };
      VIS.push({ t: start + i * step, ...v }); });
  }
  function say(text, after) {
    const parts = (text.match(/[^.!?]+[.!?]*\s*/g) || [text]).map((x) => x.trim()).filter(Boolean); let i = 0; speaking = true; setState('speaking', 'Alan is speaking (tap him to interrupt)');
    const voice = TTS ? bestVoice(lang.value) : null;
    const next = () => {
      if (!speaking) return;
      if (i >= parts.length) { speaking = false; setState(null, conv ? '' : 'Tap Alan to talk'); after && after(); return; }
      const p = parts[i++]; const ws = p.split(/(\s+)/); let pos = 0; const starts = [];
      bub.innerHTML = ws.map((w) => { if (!w.trim()) { pos += w.length; return w; } starts.push(pos); pos += w.length; return `<span class="w">${esc(w)}</span>`; }).join('');
      const spans = bub.querySelectorAll('.w');
      const timed = () => { let k = 0; const tick = () => { if (!speaking) return; if (k < spans.length) { const nw = performance.now(); shapesFor(spans[k].textContent, nw, 300); R.lastWord = nw; R.energy = 1; spans[k++].classList.add('said'); setTimeout(tick, 330); } else setTimeout(next, 250); }; tick(); };
      if (!voice) { timed(); return; }
      const u = new SpeechSynthesisUtterance(p); u.lang = lang.value; u.voice = voice; u.rate = 1.02; let began = false, done = false;
      u.onstart = () => { began = true; };
      u.onboundary = (e) => { if (e.name && e.name !== 'word') return; const nw = performance.now(); R.lastWord = nw; R.energy = 1; const wd = (p.slice(e.charIndex).match(/^\S+/) || [''])[0]; shapesFor(wd, nw, Math.max(160, wd.length * 68)); starts.forEach((s, k) => { if (s <= e.charIndex) spans[k]?.classList.add('said'); }); };
      u.onend = () => { if (done) return; done = true; spans.forEach((s) => s.classList.add('said')); next(); };
      u.onerror = () => { if (done) return; done = true; timed(); };
      speechSynthesis.speak(u); setTimeout(() => { if (!began && !done && speaking) { done = true; speechSynthesis.cancel(); timed(); } }, 1500);
    };
    if (TTS) speechSynthesis.cancel(); next();
  }
  if (TTS) speechSynthesis.getVoices();

  // ---- every frame: breathe, blink, sway, wave now and then, talk ----
  const setT = (el, v) => el.setAttribute('transform', v);
  function frame(now) {
    requestAnimationFrame(frame);
    if (!P || document.hidden) return;
    const t = now / 1000, c = R.cur, m = R.mode;
    if (speaking && now - R.lastWord > 500) R.energy = Math.max(R.energy, .5);
    R.energy = Math.max(0, R.energy - .03); const e = R.energy;
    let ae = Math.sin(t * .9) * 1.2, ah = Math.sin(t * 1.3) * 2, tilt = Math.sin(t * .7) * 1.2, nod = 0;
    if (m === 'listening') { tilt = 3.5 + Math.sin(t * 1.8) * .6; nod = Math.sin(t * 2.2) * .8; ah = -4; }
    if (m === 'thinking') { tilt = -4; nod = -1.5; ae = 3; ah = 6; }
    if (m === 'speaking') { tilt = 1.2 + Math.sin(t * 1.5) * 1.8; nod = Math.sin(t * 8) * e * 1.8; ae = -4 * (.3 + e) + Math.sin(t * 2.1) * 3; ah = Math.sin(t * 2.8) * 9 * (.4 + e); }
    if (!RM && stage.hidden && m === 'idle' && now > R.nextWave && R.wave < 0) { R.wave = now; R.nextWave = now + 22000 + Math.random() * 15000; } // a small wave from the corner now and then
    if (R.wave >= 0 && now >= R.wave) { const p = (now - R.wave) / 2300; if (p >= 1) R.wave = -1; else { const up = Math.min(1, p * 4, (1 - p) * 4); ae = lerp(ae, -16, up); ah = lerp(ah, -12 + Math.sin(p * Math.PI * 6) * 24, up); tilt = lerp(tilt, 4, up); } }
    if (now > R.nextBlink && R.blink < 0) { R.blink = now; R.nextBlink = now + 2400 + Math.random() * 2800; }
    let lk = 0; if (R.blink >= 0) { const p = (now - R.blink) / 170; lk = p < 1 ? Math.sin(p * Math.PI) : 0; if (p >= 1) R.blink = -1; }
    let o = 0, w = .5; if (speaking) { while (VIS.length && VIS[0].t < now - 90) VIS.shift(); if (VIS.length && VIS[0].t <= now + 20) ({ open: o, wide: w } = VIS[0]); else o = e * .4 * Math.abs(Math.sin(t * 11)); } else VIS = [];
    c.ae = lerp(c.ae, ae, .12); c.ah = lerp(c.ah, ah, .16); c.tilt = lerp(c.tilt, tilt, .09); c.nod = lerp(c.nod, nod, .3); c.open = lerp(c.open, o, .45); c.wide = lerp(c.wide, w, .35);
    const zT = !stage.hidden && R.near && R.enter < 0 && R.wave < 0 ? 1 : 0; R.zoom = RM ? zT : lerp(R.zoom, zT, .035);
    const z = ease(Math.min(1, Math.max(0, R.zoom))); P.svg.setAttribute('viewBox', VB_FULL.map((v, i) => lerp(v, VB_NEAR[i], z)).join(' '));
    let x = 0, y = 0; if (R.enter >= 0) { const p = Math.min(1, (now - R.enter) / 1100), q = 1 - Math.pow(1 - p, 3); x = (1 - q) * 520; y = -Math.abs(Math.sin(p * Math.PI * 5)) * 16 * (1 - q); if (p >= 1) R.enter = -1; }
    const br = 1 + Math.sin(t * 1.75) * .005, sw = RM ? 0 : Math.sin(t * .8) * .5;
    setT(P.root, `translate(${x} ${y}) rotate(${sw} 510 1510) translate(510 1510) scale(1 ${br}) translate(-510 -1510)`); setT(P.shadow, `translate(${x} 0)`);
    setT(P.head, `rotate(${c.tilt + c.nod} 528 192)`); setT(P.cuff, `rotate(${c.ae} 390 548)`); setT(P.hand, `rotate(${c.ah} 345 500)`);
    P.lids.setAttribute('opacity', lk.toFixed(2));
    const ry = c.open * 4.2, rx = 11 + c.wide * 7; P.mIn.setAttribute('rx', rx.toFixed(1)); P.mIn.setAttribute('ry', ry.toFixed(2)); P.mIn.setAttribute('cy', (157.6 + ry * .55).toFixed(2));
    setT(P.low, `translate(${(-c.open * .7).toFixed(2)} ${(c.open * 4.6).toFixed(2)})`);
  }
}
