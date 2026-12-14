"""Regenerates logo.svg and logo-icon.svg (run from docs/assets). PNGs are rendered from the SVGs."""
import itertools
L=[[(176,206),(176,306)],[(256,166),(256,256),(256,346)],[(336,206),(336,306)]]
edges=[]
for a,b in zip(L,L[1:]):
    for p,q in itertools.product(a,b):
        edges.append(f'<line x1="{p[0]}" y1="{p[1]}" x2="{q[0]}" y2="{q[1]}"/>')
nodes=[]
for i,layer in enumerate(L):
    for (x,y) in layer:
        if i==1 and y==256:
            nodes.append(f'<circle cx="{x}" cy="{y}" r="24" fill="url(#core)"/>')
        else:
            nodes.append(f'<circle cx="{x}" cy="{y}" r="17" fill="#fff7ed" stroke="#fb923c" stroke-width="5"/>')
hexpts="256,78 410,167 410,345 256,434 102,345 102,167"
defs='''<defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#1e293b"/><stop offset="1" stop-color="#0b1120"/>
    </linearGradient>
    <linearGradient id="rust" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#fdba74"/><stop offset="0.5" stop-color="#f97316"/><stop offset="1" stop-color="#c2410c"/>
    </linearGradient>
    <radialGradient id="core" cx="0.4" cy="0.35" r="0.7">
      <stop offset="0" stop-color="#fff7ed"/><stop offset="1" stop-color="#f97316"/>
    </radialGradient>
  </defs>'''
E="\n      ".join(edges); N="\n    ".join(nodes)
mark=f'''<polygon points="{hexpts}" fill="#0f172a" fill-opacity="0.55" stroke="url(#rust)" stroke-width="22" stroke-linejoin="round"/>
    <g stroke="#fdba74" stroke-opacity="0.55" stroke-width="4" stroke-linecap="round">
      {E}
    </g>
    {N}'''
icon=f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512" role="img" aria-label="DSML logo">
  <title>DSML</title>
  {defs}
  <rect width="512" height="512" rx="112" fill="url(#bg)"/>
  <g>
    {mark}
  </g>
</svg>
'''
open('logo-icon.svg','w',newline='\n').write(icon)
font="'Segoe UI','Inter','Helvetica Neue',Arial,sans-serif"
word=f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 400" width="1280" height="400" role="img" aria-label="DSML: Rust-native, secure machine learning">
  <title>DSML</title>
  {defs}
  <rect width="1280" height="400" rx="56" fill="url(#bg)"/>
  <g transform="translate(40,40) scale(0.625)">
    {mark}
  </g>
  <text x="430" y="228" font-family="{font}" font-size="168" font-weight="800" letter-spacing="6" fill="#f8fafc">DS<tspan fill="url(#rust)">ML</tspan></text>
  <text x="436" y="300" font-family="{font}" font-size="40" font-weight="500" letter-spacing="2" fill="#94a3b8">Rust-native · secure · machine learning</text>
</svg>
'''
open('logo.svg','w',encoding='utf-8',newline='\n').write(word)
