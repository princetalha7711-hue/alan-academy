"""Remove the 'longest option is always wrong' clue: cut the reason clause from the long wrong option in quick checks."""
import re,sys
for s in sys.argv[1:]:
    p=f'{__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))}/lessons/{s}/content.md'; L=open(p).read().split('\n'); n=cut=lng=0
    for i,l in enumerate(L):
        if not l.startswith('?check |'): continue
        P=[x.strip() for x in l.split('|')]; o=P[2:6]; a=int(P[6]); n+=1
        j=max(range(4),key=lambda k:len(o[k]))
        if j!=a:
            t=re.split(r",? because |, so (?:that )?|, which |, since |, and ",o[j])[0].strip()
            if len(t)>=12 and t!=o[j] and t not in o[:j]+o[j+1:]: o[j]=t; cut+=1
        lng+=len(o[a])==max(map(len,o)) and sum(len(x)==len(o[a]) for x in o)==1
        L[i]='?check | '+' | '.join([P[1]]+o+P[6:])
    open(p,'w').write('\n'.join(L)); print(s,'checks',n,'shortened',cut,'right answer now longest in',lng)
