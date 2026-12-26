window.loadPyodide=async()=>{const G={};return{globals:{set:(k,v)=>{G[k]=v}},runPython:(code)=>{const x=new XMLHttpRequest();x.open('POST','http://127.0.0.1:8799/',false);x.setRequestHeader('Content-Type','application/json');x.send(JSON.stringify({code,globals:G}));
 const r=JSON.parse(x.responseText);if(!r.ok)throw new Error(r.err);const v=r.val;if(Array.isArray(v))v.toJs=()=>v;return v}}};
