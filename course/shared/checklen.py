import re, sys
for p in sys.argv[1:]:
    for l in open(p):
        if l.startswith("?check |"):
            x = [s.strip() for s in l.split("|")]; o = x[2:6]; a = int(x[6])
            if len(o[a]) > max(len(v) for i, v in enumerate(o) if i != a): print(p, "| right is longest:", x[1][:60])
