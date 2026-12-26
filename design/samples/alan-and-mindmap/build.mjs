import fs from 'fs';
const m=await import('/home/claude/repo/content/courses.js');const C=(m.COURSES||m.default||Object.values(m)[0]);const c=C.find(x=>x.id==='ml');
const r=f=>fs.readFileSync(f,'utf8').trim();
let t=fs.readFileSync('tpl2.html','utf8');
t=t.replace('__COURSE__',JSON.stringify({levels:c.levels})).replace('__BODY__',r('alan.b64')).replace('__FACE__',r('face.b64'));
fs.writeFileSync('index2.html',t);console.log(t.length,/__[A-Z]+__/.test(t));
