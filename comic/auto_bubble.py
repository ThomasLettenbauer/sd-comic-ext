"""Compact dialogue rendering on a copy or on a finished panel."""
from PIL import ImageDraw, ImageFilter, ImageStat


def quiet_spot(image, size, caption=False):
    """Compare local contrast and edge energy at a grid of candidate positions."""
    w, h = image.size
    bw, bh = size
    mx, my = int(w*.025), int(h*.035)
    gray = image.convert("L")
    gray.thumbnail((192, 192))
    sx, sy = gray.width/w, gray.height/h
    edges = gray.filter(ImageFilter.FIND_EDGES)
    def score(x, y):
        box = (int(x*sx), int(y*sy), int((x+bw)*sx)+1, int((y+bh)*sy)+1)
        cost = ImageStat.Stat(edges.crop(box)).mean[0] + .23*ImageStat.Stat(gray.crop(box)).stddev[0]
        if caption and y < .18*h:
            cost += 65
        # Favor the upper third, but allow a much calmer lower area to win.
        return cost + 30*y/h + (10 if y > .32*h else 0) + 7*(1-abs(2*(x+bw/2)/w-1))
    candidates = [(mx+round(i*(w-bw-2*mx)/8), my+round(j*(h-bh-2*my)/6))
                  for j in range(7) for i in range(9)]
    return min(candidates, key=lambda xy: score(*xy))


def draw(image, text, data, spec, family, base):
    from .assembler import get_font, wrap_text
    w, h = image.size
    canvas = ImageDraw.Draw(image)
    limit = min(.65, max(.2, float(data.get("bubble_max", 45))/100))
    size = max(10, min(160, round(float(base)*w/1200)))
    for px in range(size, 7, -1):
        font = get_font(px, family=family)
        lines = wrap_text(text, font, int(w*limit*.70), canvas)
        spacing = max(2, px//5)
        message = "\n".join(lines)
        l,t,r,b = canvas.multiline_textbbox((0,0), message, font=font, spacing=spacing, align="center")
        bw = max(int(w*.13), round((r-l)*1.36 + px*.9))
        bh = max(round(px*2.15), round((b-t)*1.58 + px*.55))
        if bh < h*.72 and bw <= w*.94:
            break
    if bh > h*.85 or bw > w*.94:
        return False
    anchor = data.get("dialogue_anchor")
    if anchor and anchor != "auto":
        x = int(w*.025) if "left" in anchor else int(w*.975)-bw if "right" in anchor else (w-bw)//2
        y = int(h*.035) if "top" in anchor else int(h*.965)-bh if "bottom" in anchor else (h-bh)//2
    else:
        x,y = quiet_spot(image, (bw,bh), bool(data.get("caption")))
    cx,cy = x+bw//2,y+bh//2
    dx = 1 if cx < w/2 else -1
    dy = 1 if cy < h/2 else -1
    stroke = max(1, round(w/500))
    ink, fill = (26,26,26), (255,255,255)
    canvas.ellipse((x,y,x+bw,y+bh), fill=fill, outline=ink, width=stroke)
    tail = min(int(.055*w), int(.08*h))
    a = (cx, cy+dy*int(bh*.39))
    tip = (cx+dx*tail, cy+dy*(bh//2+tail))
    c = (cx+dx*min(bw//5, tail//2), a[1])
    canvas.polygon([a,tip,c], fill=fill)
    canvas.line([(cx+dx*int(.16*tail),cy+dy*(bh//2-stroke)),tip,
                 (cx+dx*min(bw//5,tail//2),cy+dy*int(.44*bh))], fill=ink, width=stroke)
    canvas.multiline_text((cx-(r+l)/2,cy-(b+t)/2), message, font=font,
                          spacing=spacing, align="center", fill=spec["text_fill"])
    return True
