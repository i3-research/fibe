"""Tiny SVG helper for the FIBE README diagrams."""
from xml.sax.saxutils import escape

FONT = "Arial, Helvetica, 'DejaVu Sans', sans-serif"
MONO = "Consolas, 'DejaVu Sans Mono', monospace"

# muted, colour-blind-friendly fills with darker strokes
PAL = {
    'data':   ('#E8F1FA', '#3A6EA5'),
    'prep':   ('#EAF4EC', '#3D8B5A'),
    'search': ('#FFF4E0', '#C98A1B'),
    'vote':   ('#F7E9F3', '#9C4F8A'),
    'eval':   ('#EEF0FA', '#5B62B0'),
    'out':    ('#F2F2F2', '#666666'),
    'plain':  ('#FFFFFF', '#888888'),
}


class SVG:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []

    def add(self, s):
        self.items.append(s)

    def box(self, x, y, w, h, kind='plain', title=None, lines=(), code=None, r=8, title_size=14, size=12.5,
            dash=False, align='left', pad=12):
        fill, stroke = PAL[kind]
        d = ' stroke-dasharray="6 4"' if dash else ''
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="1.6"{d}/>')
        ty = y + pad + title_size - 2
        tx = x + (w / 2 if align == 'center' else pad)
        anchor = 'middle' if align == 'center' else 'start'
        if title:
            self.add(f'<text x="{tx}" y="{ty}" font-family="{FONT}" font-size="{title_size}" font-weight="bold" '
                     f'fill="#222" text-anchor="{anchor}">{escape(title)}</text>')
            if code:
                self.add(f'<text x="{x + w - pad}" y="{ty}" font-family="{MONO}" font-size="12" fill="{stroke}" '
                         f'text-anchor="end">{escape(code)}</text>')
            ty += size + 8
        for ln in lines:
            mono = ln.startswith('`') and ln.endswith('`')
            t = ln.strip('`') if mono else ln
            fam = MONO if mono else FONT
            self.add(f'<text x="{tx}" y="{ty}" font-family="{fam}" font-size="{size}" fill="#333" '
                     f'text-anchor="{anchor}">{escape(t)}</text>')
            ty += size + 5
        return (x, y, w, h)

    def text(self, x, y, s, size=12.5, bold=False, color='#333', anchor='start', mono=False, italic=False):
        fw = ' font-weight="bold"' if bold else ''
        fs = ' font-style="italic"' if italic else ''
        self.add(f'<text x="{x}" y="{y}" font-family="{MONO if mono else FONT}" font-size="{size}" fill="{color}" '
                 f'text-anchor="{anchor}"{fw}{fs}>{escape(s)}</text>')

    def arrow(self, x1, y1, x2, y2, color='#555', dash=False, label=None, lx=None, ly=None, width=1.6):
        d = ' stroke-dasharray="5 4"' if dash else ''
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"{d} '
                 f'marker-end="url(#ah)"/>')
        if label:
            self.text(lx if lx is not None else (x1 + x2) / 2 + 6, ly if ly is not None else (y1 + y2) / 2 + 4,
                      label, size=11.5, color='#555', italic=True)

    def path(self, d, color='#555', dash=False, arrow=True, width=1.6):
        da = ' stroke-dasharray="5 4"' if dash else ''
        me = ' marker-end="url(#ah)"' if arrow else ''
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{da}{me}/>')

    def render(self):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}">'
                '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker></defs>'
                f'<rect width="{self.w}" height="{self.h}" fill="#FFFFFF"/>')
        return head + '\n'.join(self.items) + '</svg>'
