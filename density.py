"""Count-preserving Gaussian density from detection centres, not people per m²."""
import math

import numpy as np
from PIL import Image, ImageDraw


def detection_points(image_size, detections, anchor='Upper-box proxy (approximate)'):
    width, height = image_size
    if anchor not in ('Upper-box proxy (approximate)', 'Box centre'):
        raise ValueError('Unknown heatmap location mode.')
    points=[]
    for detection in detections:
        x1,y1,x2,y2 = map(float,detection['xyxy'])
        if not np.isfinite([x1,y1,x2,y2]).all():
            raise ValueError('Detection coordinates must be finite.')
        x=(x1+x2)/2
        y=(y1+y2)/2 if anchor == 'Box centre' else y1+min(.08*abs(y2-y1), .25*abs(x2-x1))
        points.append((float(np.clip(x,0,max(0,width-1))),float(np.clip(y,0,max(0,height-1)))))
    return points


def density_field(image_size, detections, smoothing_percent=2.8, max_side=512,
                  anchor='Upper-box proxy (approximate)'):
    width, height = image_size
    smoothing_percent = float(smoothing_percent)
    if not math.isfinite(smoothing_percent) or not .5 <= smoothing_percent <= 10:
        raise ValueError('Heatmap smoothing must be between 0.5 and 10% of the long image edge.')
    factor = min(1., max_side / max(width, height))
    gw, gh = max(1, round(width * factor)), max(1, round(height * factor))
    field = np.zeros((gh, gw), dtype=np.float64)
    # Use the same bounded bandwidth for every person in this image.
    # Full-body box size must not inflate kernels towards torsos/legs.
    sigma = max(.5,max(gw,gh)*smoothing_percent/100)
    radius = math.ceil(4*sigma)
    for x,y in detection_points(image_size,detections,anchor):
        cx = np.clip(x / width * gw - .5, 0, gw-1)
        cy = np.clip(y / height * gh - .5, 0, gh-1)
        left,right=max(0,math.floor(cx)-radius),min(gw,math.floor(cx)+radius+2)
        top,bottom=max(0,math.floor(cy)-radius),min(gh,math.floor(cy)+radius+2)
        xx,yy=np.meshgrid(np.arange(left,right)-cx,np.arange(top,bottom)-cy)
        kernel=np.exp(-.5*((xx/sigma)**2+(yy/sigma)**2))
        field[top:bottom,left:right] += kernel/kernel.sum()
    return field


def local_density(field):
    """Smoothed intensity expressed as estimated people per 1% of image area."""
    return field * field.size / 100


def render_density(image, field, shared_max, opacity=.65, show_grid=False, points=None):
    opacity = float(opacity)
    if not math.isfinite(opacity) or not 0 <= opacity <= 1:
        raise ValueError('Overlay opacity must be between 0 and 1.')
    values = local_density(field)
    norm = np.clip(values / shared_max, 0, 1) if shared_max > 0 else np.zeros_like(values)
    # Jet-like regional palette, with visible contour bands like the reference.
    stops = np.array([[0,0,112],[0,35,255],[0,220,255],[30,245,100],
                      [240,255,0],[255,150,0],[255,0,0],[155,0,0]], dtype=float)
    def colorize(z):
        positions = np.linspace(0, 1, len(stops))
        return np.stack([np.interp(z, positions, stops[:,i]) for i in range(3)], axis=-1).astype('uint8')
    factor = min(1., 1200 / max(image.size))
    size = (max(1, round(image.width*factor)), max(1, round(image.height*factor)))
    base = image.resize(size, Image.Resampling.LANCZOS)
    # Smooth in display space, then quantize only the colours, never the raw grid.
    full = np.asarray(Image.fromarray(norm.astype('float32')).resize(size, Image.Resampling.BILINEAR))
    bands = np.round(full * 19) / 19
    heat = Image.fromarray(colorize(bands))
    # Keep low-intensity background subtle; concentrate opacity at local peaks.
    alpha = opacity*(.2+.8*np.sqrt(np.clip(full,0,1))) if float(field.sum()) > 0 else np.zeros_like(full)
    alpha = alpha[...,None]
    overlay = Image.fromarray(np.uint8(np.clip(np.asarray(base)*(1-alpha)+np.asarray(heat)*alpha,0,255)))
    if show_grid:
        rgba = overlay.convert('RGBA')
        grid = Image.new('RGBA', size, (0,0,0,0))
        draw = ImageDraw.Draw(grid)
        spacing = max(8, round(max(size)/60))
        for x in range(0,size[0],spacing):
            draw.line((x,0,x,size[1]), fill=(0,0,0,65))
        for y in range(0,size[1],spacing):
            draw.line((0,y,size[0],y), fill=(0,0,0,65))
        overlay = Image.alpha_composite(rgba,grid).convert('RGB')
    if points:
        draw=ImageDraw.Draw(overlay)
        for x,y in points:
            x,y=x*factor,y*factor
            draw.ellipse((x-2,y-2,x+2,y+2),fill='white',outline='#172033',width=1)
    def legend(img):
        w, h = img.size
        canvas_w = max(480, w)
        canvas = Image.new('RGB', (canvas_w, h+70), '#f5f7fa')
        canvas.paste(img, ((canvas_w-w)//2, 0))
        ramp = np.tile(np.linspace(0,1,canvas_w-32), (12,1))
        canvas.paste(Image.fromarray(colorize(np.round(ramp*19)/19)), (16,h+8))
        draw = ImageDraw.Draw(canvas)
        for fraction in [0,.25,.5,.75,1]:
            x = 16 + int(fraction*(canvas_w-32))
            label = f'{fraction*shared_max:.2f}'
            x = min(canvas_w-50,max(16,x-12))
            draw.text((x,h+24),label,fill='#172033')
        caption = 'No people detected' if float(field.sum()) == 0 else 'Regional density: estimated people / 1% image area'
        draw.text((16,h+46),caption,fill='#172033')
        return canvas
    return legend(heat), legend(overlay)
