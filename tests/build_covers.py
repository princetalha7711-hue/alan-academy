# Draws the course covers (img/course-<id>.svg, img/projects.svg): navy night with glowing 3D maths, teal to gold.
# Option A "Observatory", chosen by the owner on 22 Dec 2026. Run: python3 tests/build_covers.py (same output every run).
import math, os, random
W, H = 1600, 1000
OUT = os.path.join(os.path.dirname(__file__), '..', 'img')
# ---------------- A: Observatory — navy night, glowing 3D maths (teal to gold) ----------------
def iso(x, y, z, s=1, ox=800, oy=500):
    s *= 1.25
    return ox + (x - y) * math.cos(math.radians(30)) * s, oy + (x + y) * math.sin(math.radians(30)) * s - z * s
def lerp(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]; b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return '#' + ''.join(f'{round(a[k] + (b[k] - a[k]) * t):02x}' for k in range(3))
A_LO, A_HI = '#2DD4BF', '#F5B83D'
def A_frame(body):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" preserveAspectRatio="xMidYMid slice"><defs>
<radialGradient id="g" cx=".5" cy=".42" r=".75"><stop offset="0" stop-color="#14305C"/><stop offset=".6" stop-color="#0A1A33"/><stop offset="1" stop-color="#050B1A"/></radialGradient>
<filter id="glow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="5" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>
<rect width="{W}" height="{H}" fill="url(#g)"/><g filter="url(#glow)">{body}</g></svg>'''
def A_ml():  # loss surface with two valleys and a gradient-descent path
    f = lambda x, y: 0.0011 * (x * x + y * y) - 110 * math.exp(-((x - 60) ** 2 + (y + 40) ** 2) / 9000) - 70 * math.exp(-((x + 120) ** 2 + (y - 100) ** 2) / 12000) + 60
    out = []; N = 24; L = 200
    for i in range(N + 1):
        for horiz in (0, 1):
            pts = []
            for j in range(N + 1):
                x, y = (-L + 2 * L * j / N, -L + 2 * L * i / N) if horiz else (-L + 2 * L * i / N, -L + 2 * L * j / N)
                z = f(x, y); pts.append(iso(x, y, z, 1.0))
            zz = sum(f(*((-L + 2 * L * j / N, -L + 2 * L * i / N) if horiz else (-L + 2 * L * i / N, -L + 2 * L * j / N))) for j in range(N + 1)) / (N + 1)
            out.append(f'<polyline points="{" ".join(f"{a:.0f},{b:.0f}" for a, b in pts)}" fill="none" stroke="{lerp(A_LO, "#3B82F6", min(1, max(0, (zz - 10) / 90)))}" stroke-width="2" stroke-opacity=".75"/>')
    x, y = 190, -170; path = []
    for _ in range(90):
        h = 1.0; gx = (f(x + h, y) - f(x - h, y)) / 2; gy = (f(x, y + h) - f(x, y - h)) / 2
        path.append(iso(x, y, f(x, y) + 6, 1.0)); x -= 55 * gx; y -= 55 * gy
    out.append(f'<polyline points="{" ".join(f"{a:.0f},{b:.0f}" for a, b in path)}" fill="none" stroke="{A_HI}" stroke-width="6"/>')
    out += [f'<circle cx="{a:.0f}" cy="{b:.0f}" r="{12 if k == len(path) - 1 else 6}" fill="{A_HI}"/>' for k, (a, b) in enumerate(path) if k % 12 == 0 or k == len(path) - 1]
    return ''.join(out)
def A_ds():  # isometric 3D bar chart
    out = []; R = random.Random(3)
    cells = sorted(((i, j) for i in range(6) for j in range(4)), key=lambda t: t[0] + t[1])
    hs = {c: 40 + R.random() * 150 + c[0] * 30 for c in cells}
    for i, j in cells:
        if True:
            h = hs[(i, j)]; x, y, s = i * 62 - 180, j * 62 - 120, 46
            top = [iso(x, y, h), iso(x + s, y, h), iso(x + s, y + s, h), iso(x, y + s, h)]
            right = [iso(x + s, y, 0), iso(x + s, y + s, 0), iso(x + s, y + s, h), iso(x + s, y, h)]
            left = [iso(x, y + s, 0), iso(x + s, y + s, 0), iso(x + s, y + s, h), iso(x, y + s, h)]
            c = lerp(A_LO, A_HI, min(1, h / 330))
            for poly, sh in ((right, .45), (left, .7), (top, 1)):
                out.append(f'<polygon points="{" ".join(f"{a:.0f},{b:.0f}" for a, b in poly)}" fill="{lerp("#0A1A33", c, sh)}" stroke="{c}" stroke-width="1.2" stroke-opacity=".6"/>')
    return ''.join(out)
def A_dl():  # stacked feature-map planes with nodes and links: a deep network in depth
    out = []; R = random.Random(5); layers = []
    for k in range(5):
        z = k * 70; size = 260 - k * 40; c = lerp(A_LO, A_HI, k / 4)
        corners = [iso(-size, -size, z), iso(size, -size, z), iso(size, size, z), iso(-size, size, z)]
        out.append(f'<polygon points="{" ".join(f"{a:.0f},{b:.0f}" for a, b in corners)}" fill="{c}" fill-opacity=".08" stroke="{c}" stroke-width="2"/>')
        nodes = [iso(R.uniform(-size, size) * .8, R.uniform(-size, size) * .8, z) for _ in range(9 - k)]
        layers.append((nodes, c))
    for (a, ca), (b, cb) in zip(layers, layers[1:]):
        for p in a:
            for q in R.sample(b, min(2, len(b))): out.append(f'<line x1="{p[0]:.0f}" y1="{p[1]:.0f}" x2="{q[0]:.0f}" y2="{q[1]:.0f}" stroke="{cb}" stroke-opacity=".5" stroke-width="1.5"/>')
    for nodes, c in layers: out += [f'<circle cx="{x:.0f}" cy="{y:.0f}" r="7" fill="{c}"/>' for x, y in nodes]
    return ''.join(out)
def A_ai():  # a knowledge graph on a sphere
    out = []; R = random.Random(9); pts = []
    for i in range(70):
        t = math.acos(1 - 2 * (i + .5) / 70); p = math.pi * (1 + 5 ** .5) * i
        x, y, z = math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)
        pts.append((800 + 330 * x, 500 + 330 * z * .92 + 40 * y, y))
    for i, a in enumerate(pts):
        near = sorted(range(len(pts)), key=lambda j: (pts[j][0] - a[0]) ** 2 + (pts[j][1] - a[1]) ** 2)[1:4]
        for j in near: out.append(f'<line x1="{a[0]:.0f}" y1="{a[1]:.0f}" x2="{pts[j][0]:.0f}" y2="{pts[j][1]:.0f}" stroke="{A_LO}" stroke-opacity="{.15 + .35 * (a[2] + 1) / 2:.2f}" stroke-width="1.5"/>')
    lit = [0, 7, 20, 33, 41, 56, 69]
    for a, b in zip(lit, lit[1:]): out.append(f'<line x1="{pts[a][0]:.0f}" y1="{pts[a][1]:.0f}" x2="{pts[b][0]:.0f}" y2="{pts[b][1]:.0f}" stroke="{A_HI}" stroke-width="4"/>')
    out += [f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{9 if i in lit else 5}" fill="{A_HI if i in lit else A_LO}" fill-opacity="{1 if i in lit else .45 + .5 * (d + 1) / 2:.2f}"/>' for i, (x, y, d) in enumerate(pts)]
    return ''.join(out)
def A_cube(x, y, z, s, c):
    top = [iso(x, y, z + s), iso(x + s, y, z + s), iso(x + s, y + s, z + s), iso(x, y + s, z + s)]
    r = [iso(x + s, y, z), iso(x + s, y + s, z), iso(x + s, y + s, z + s), iso(x + s, y, z + s)]
    l = [iso(x, y + s, z), iso(x + s, y + s, z), iso(x + s, y + s, z + s), iso(x, y + s, z + s)]
    return ''.join(f'<polygon points="{" ".join(f"{a:.0f},{b:.0f}" for a, b in poly)}" fill="{c}" fill-opacity="{op}" stroke="{c}" stroke-width="1.5"/>' for poly, op in ((r, .3), (l, .5), (top, .9)))
def A_mle():  # pipeline loop of stages in isometric space
    out = []; st = [(-260, -60), (-60, -260), (160, -60), (-60, 160)]
    ring = [iso(-60 + 230 * math.cos(t / 40 * 2 * math.pi), -60 + 230 * math.sin(t / 40 * 2 * math.pi), 30) for t in range(41)]
    out.append(f'<polyline points="{" ".join(f"{a:.0f},{b:.0f}" for a, b in ring)}" fill="none" stroke="{A_LO}" stroke-width="3" stroke-dasharray="14 12"/>')
    for k, (x, y) in enumerate(st): out.append(A_cube(x + 30, y + 30, 0, 100, A_HI if k == 2 else A_LO))
    return ''.join(out)
def A_spark():  # one block split into partitions fanned out to workers
    out = [A_cube(-330, -40, 0, 150, A_HI)]; R = random.Random(2)
    for row in range(4):
        for col in range(3):
            x, y = 0 + col * 85, -230 + row * 120
            a = iso(-180, 35, 75); b = iso(x, y + 30, 30)
            if col == 0: out.append(f'<line x1="{a[0]:.0f}" y1="{a[1]:.0f}" x2="{b[0]:.0f}" y2="{b[1]:.0f}" stroke="{A_LO}" stroke-opacity=".5" stroke-width="2"/>')
            out.append(A_cube(x, y, 0, 60, A_HI if R.random() < .25 else A_LO))
    return ''.join(out)
def A_projects():
    return ''.join(A_cube(-150 + k * 60, -150 + k * 60, k * 70, 220 - k * 40, lerp(A_LO, A_HI, k / 3)) for k in range(4))


COVERS = {'ds': A_ds, 'ai': A_ai, 'ml': A_ml, 'dl': A_dl, 'mle': A_mle, 'spark': A_spark, 'projects': A_projects}
for name, fn in COVERS.items():
    path = os.path.join(OUT, 'projects.svg' if name == 'projects' else f'course-{name}.svg')
    open(path, 'w').write(A_frame(fn())); print('wrote', os.path.basename(path), os.path.getsize(path), 'bytes')
