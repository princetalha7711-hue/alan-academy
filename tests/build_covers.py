# Draws the track covers (img/course-<id>.svg) and the projects cover.
# Each cover shows what its track teaches, on the track's own colour, over faint plot-paper grid lines.
# Run: python3 tests/build_covers.py   (deterministic: same output every run)
import math, os, random

OUT = os.path.join(os.path.dirname(__file__), '..', 'img')
W, H = 1600, 1000
SUN = '#FFC53D'  # the one contrast colour shared by every cover

# track: (light, base, deep). Base colours match --t-<id> in styles.css.
TRACKS = {
    'ds': ('#2BC3AE', '#0E9F8E', '#05524A'),
    'ai': ('#9E6BFF', '#7B3FE4', '#3A1683'),
    'ml': ('#5C8CFF', '#2F6BFF', '#122E8A'),
    'dl': ('#F0609C', '#D23C7A', '#6E1240'),
    'mle': ('#4FC27A', '#2E9D53', '#114D27'),
    'spark': ('#FF9A4D', '#F2711C', '#8A3404'),
    'projects': ('#4E5BFF', '#2B33C9', '#0F1230'),
}

def frame(light, base, deep, body):
    grid = ''.join(f'<line x1="{x}" y1="0" x2="{x}" y2="{H}"/>' for x in range(0, W + 1, 80)) + ''.join(f'<line x1="0" y1="{y}" x2="{W}" y2="{y}"/>' for y in range(0, H + 1, 80))
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" preserveAspectRatio="xMidYMid slice">
<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{light}"/><stop offset=".55" stop-color="{base}"/><stop offset="1" stop-color="{deep}"/></linearGradient>
<radialGradient id="glow" cx=".72" cy=".38" r=".55"><stop offset="0" stop-color="#fff" stop-opacity=".28"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></radialGradient></defs>
<rect width="{W}" height="{H}" fill="url(#bg)"/><rect width="{W}" height="{H}" fill="url(#glow)"/>
<g stroke="#fff" stroke-opacity=".07" stroke-width="2">{grid}</g>
<g transform="translate(-170 0)">{body}</g>
</svg>'''

R = random.Random(7)

def ds():  # a bar chart with a trend line and its data points: exploring data
    x0, y0, bw, gap = 700, 820, 90, 40
    vals = [260, 340, 300, 430, 400, 520, 610]
    bars = ''.join(f'<rect x="{x0 + i * (bw + gap)}" y="{y0 - v}" width="{bw}" height="{v}" rx="14" fill="#fff" fill-opacity="{.18 + i * .06:.2f}"/>' for i, v in enumerate(vals))
    pts = [(x0 + i * (bw + gap) + bw / 2, y0 - v - 70) for i, v in enumerate(vals)]
    path = 'M' + ' L'.join(f'{x:.0f} {y:.0f}' for x, y in pts)
    dots = ''.join(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="16" fill="#fff"/>' for x, y in pts[:-1]) + f'<circle cx="{pts[-1][0]:.0f}" cy="{pts[-1][1]:.0f}" r="26" fill="{SUN}"/>'
    axis = f'<path d="M{x0 - 50} 170 V{y0} H{x0 + 7 * (bw + gap) + 10}" stroke="#fff" stroke-width="6" stroke-linecap="round" fill="none" stroke-opacity=".8"/>'
    return axis + bars + f'<path d="{path}" stroke="#fff" stroke-width="8" fill="none" stroke-linecap="round" stroke-linejoin="round"/>' + dots

def ml():  # two classes and the curved decision boundary between them
    out = []
    bound = lambda x: 560 - 230 * math.sin((x - 600) / 330)
    for _ in range(90):
        x = R.uniform(560, 1540); y = R.uniform(120, 900); b = bound(x)
        if abs(y - b) < 55: continue
        if y < b: out.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="15" fill="#fff" fill-opacity=".9"/>')
        else: out.append(f'<rect x="{x - 14:.0f}" y="{y - 14:.0f}" width="28" height="28" rx="6" fill="{SUN}" transform="rotate(45 {x:.0f} {y:.0f})"/>')
    d = 'M' + ' L'.join(f'{x} {bound(x):.0f}' for x in range(100, 1801, 20))
    return f'<path d="{d} L1800 1000 L100 1000 Z" fill="#000" fill-opacity=".1"/><path d="{d}" stroke="#fff" stroke-width="10" fill="none" stroke-dasharray="2 22" stroke-linecap="round"/>' + ''.join(out)

def dl():  # a layered neural network, signal flowing to one output
    layers = [4, 6, 6, 4, 2]; xs = [640, 860, 1080, 1300, 1500]
    pos = [[(xs[i], 500 + (j - (n - 1) / 2) * 135) for j in range(n)] for i, n in enumerate(layers)]
    edges = []
    for i in range(len(pos) - 1):
        for a in pos[i]:
            for b in pos[i + 1]:
                hot = R.random() < .14
                edges.append(f'<line x1="{a[0]}" y1="{a[1]:.0f}" x2="{b[0]}" y2="{b[1]:.0f}" stroke="{SUN if hot else "#fff"}" stroke-opacity="{.95 if hot else .22}" stroke-width="{6 if hot else 3}"/>')
    nodes = ''.join(f'<circle cx="{x}" cy="{y:.0f}" r="30" fill="#fff" fill-opacity="{.55 + .1 * i:.2f}"/>' for i, L in enumerate(pos) for x, y in L)
    out = pos[-1][0]
    return ''.join(edges) + nodes + f'<circle cx="{out[0]}" cy="{out[1]:.0f}" r="44" fill="none" stroke="{SUN}" stroke-width="8"/>'

def ai():  # a search graph with the found path lit up
    nodes = [(620, 520), (800, 300), (820, 720), (1000, 460), (1030, 840), (1180, 220), (1220, 620), (1380, 400), (1400, 800), (1520, 560)]
    E = [(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (1, 5), (3, 6), (5, 7), (6, 7), (4, 8), (6, 8), (7, 9), (8, 9), (3, 5)]
    path = {(0, 2), (2, 3), (3, 6), (6, 7), (7, 9)}
    e = ''.join(f'<line x1="{nodes[a][0]}" y1="{nodes[a][1]}" x2="{nodes[b][0]}" y2="{nodes[b][1]}" stroke="{SUN if (a, b) in path else "#fff"}" stroke-width="{12 if (a, b) in path else 5}" stroke-opacity="{1 if (a, b) in path else .35}" stroke-linecap="round"/>' for a, b in E)
    onp = {0, 2, 3, 6, 7, 9}
    n = ''.join(f'<circle cx="{x}" cy="{y}" r="{46 if i in (0, 9) else 32}" fill="{SUN if i in (0, 9) else "#fff"}" fill-opacity="{1 if i in onp else .5}"/>' for i, (x, y) in enumerate(nodes))
    return e + n

def mle():  # the ML lifecycle as a loop: data, train, deploy, monitor
    cx, cy, rx, ry = 1080, 500, 390, 290
    loop = f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="none" stroke="#fff" stroke-opacity=".55" stroke-width="8" stroke-dasharray="28 22"/>'
    boxes = ''
    for k, ang in enumerate([-90, 0, 90, 180]):
        x = cx + rx * math.cos(math.radians(ang)); y = cy + ry * math.sin(math.radians(ang))
        hot = k == 1
        boxes += f'<rect x="{x - 120:.0f}" y="{y - 70:.0f}" width="240" height="140" rx="30" fill="{SUN if hot else "#fff"}" fill-opacity="{1 if hot else .92}"/>'
        boxes += ''.join(f'<rect x="{x - 80:.0f}" y="{y - 32 + i * 26:.0f}" width="{160 - i * 40}" height="12" rx="6" fill="#000" fill-opacity=".18"/>' for i in range(3))
    arrow = f'<path d="M{cx + rx - 20} {cy + 120} l-6 60 l-52 -30" fill="none" stroke="#fff" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>'
    return loop + boxes

def spark():  # one dataset split into partitions and sent to workers
    out = f'<rect x="560" y="380" width="230" height="240" rx="30" fill="{SUN}"/>' + ''.join(f'<rect x="590" y="{410 + i * 46}" width="170" height="28" rx="8" fill="#000" fill-opacity=".16"/>' for i in range(4))
    for i in range(4):
        y = 170 + i * 220
        out += f'<path d="M800 500 C 960 500, 960 {y + 60}, 1100 {y + 60}" fill="none" stroke="#fff" stroke-width="7" stroke-opacity=".7"/>'
        out += f'<rect x="1110" y="{y}" width="400" height="120" rx="26" fill="#fff" fill-opacity=".92"/>'
        out += ''.join(f'<rect x="{1140 + j * 92}" y="{y + 30}" width="72" height="60" rx="12" fill="{"#000" if (i + j) % 3 else SUN}" fill-opacity="{.16 if (i + j) % 3 else 1}"/>' for j in range(4))
    return out

def projects():  # stacked project cards with a finished check
    out = ''
    for i in range(3):
        x, y = 760 + i * 120, 260 + i * 110
        out += f'<rect x="{x}" y="{y}" width="560" height="380" rx="34" fill="#fff" fill-opacity="{.35 + .3 * i:.2f}"/>'
    x, y = 1000, 480
    out += ''.join(f'<rect x="{x + 50}" y="{y + 60 + k * 48}" width="{380 - k * 70}" height="22" rx="11" fill="#000" fill-opacity=".14"/>' for k in range(4))
    out += f'<circle cx="{x + 470}" cy="{y + 40}" r="70" fill="{SUN}"/><path d="M{x + 435} {y + 42} l25 25 l45 -52" fill="none" stroke="#0F1230" stroke-width="14" stroke-linecap="round" stroke-linejoin="round"/>'
    return out

DRAW = {'ds': ds, 'ai': ai, 'ml': ml, 'dl': dl, 'mle': mle, 'spark': spark, 'projects': projects}
for k, f in DRAW.items():
    name = 'projects.svg' if k == 'projects' else f'course-{k}.svg'
    with open(os.path.join(OUT, name), 'w') as fh: fh.write(frame(*TRACKS[k], f()))
    print('wrote', name, os.path.getsize(os.path.join(OUT, name)), 'bytes')
