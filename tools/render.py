#!/usr/bin/env python3
"""Renderer for the entry picture: a painterly portrait of a golden puppy
with a head tilt and a tiny knitted scarf.

Needs Pillow + numpy (dev-time only; main.py ships the rendered PNG).

    python3 tools/render.py

Writes entry.png (1024x1024) and preview_300.png next to the repo root.

Method: everything is built from blob masks. Each blob is blurred into a
height field, the gradient of that field is used as a surface normal, and a
Lambert + specular term shades it -- so the shapes read as rounded volumes
rather than flat fills. Fur is a painterly pass of thousands of short strokes
that sample the already-shaded canvas. Drawn at 2x and downscaled with LANCZOS.
"""

import math
import os

import numpy as np
from PIL import Image, ImageDraw

# ---------------------------------------------------------------- canvas ----

OUT = 1024          # final size
SS = 2              # supersample factor
S = OUT * SS        # working size
PAD = S // 8        # margin so rotated layers keep their edges
CW = S + 2 * PAD    # padded working canvas

SEED = 20261201

YY, XX = np.mgrid[0:CW, 0:CW].astype(np.float32)


def u(v):
    """normalized [0,1] frame coordinate -> padded-canvas pixels"""
    return PAD + v * S


def us(v):
    """normalized size -> padded-canvas pixels"""
    return v * S


# ------------------------------------------------------------------ blur ----

def _box1(a, r, axis):
    w = 2 * r + 1
    pw = [(0, 0)] * a.ndim
    pw[axis] = (r, r)
    ap = np.pad(a, pw, mode="edge")
    cs = np.cumsum(ap, axis=axis, dtype=np.float32)
    zshape = list(a.shape)
    zshape[axis] = 1
    cs = np.concatenate([np.zeros(zshape, np.float32), cs], axis=axis)
    n = a.shape[axis]
    hi = np.take(cs, np.arange(w, w + n), axis=axis)
    lo = np.take(cs, np.arange(0, n), axis=axis)
    return (hi - lo) / np.float32(w)


def blur(a, sigma):
    """gaussian approximation: three box passes (sigma ~ box half-width)"""
    r = int(round(sigma))
    if r < 1:
        return a.astype(np.float32)
    out = a.astype(np.float32)
    for _ in range(3):
        out = _box1(out, r, 0)
        out = _box1(out, r, 1)
    return out


# ----------------------------------------------------------------- masks ----

def draw_mask(fn, aa=1.6):
    """run fn(ImageDraw) on a fresh L canvas, return a float mask 0..1"""
    img = Image.new("L", (CW, CW), 0)
    fn(ImageDraw.Draw(img))
    a = np.asarray(img, dtype=np.float32) / 255.0
    return blur(a, aa) if aa else a


def blob_pts(cx, cy, rx, ry, waves=(), rot=0.0, n=512):
    """closed outline of an ellipse whose radius is modulated by harmonics;
    waves is a list of (harmonic, amplitude, phase)"""
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        m = 1.0
        for (h, amp, ph) in waves:
            m += amp * math.sin(h * t + ph)
        x = math.cos(t) * rx * m
        y = math.sin(t) * ry * m
        if rot:
            c, s = math.cos(rot), math.sin(rot)
            x, y = x * c - y * s, x * s + y * c
        pts.append((cx + x, cy + y))
    return pts


def blob(cx, cy, rx, ry, waves=(), rot=0.0, aa=1.6):
    pts = blob_pts(cx, cy, rx, ry, waves, rot)
    return draw_mask(lambda d: d.polygon(pts, fill=255), aa)


def poly(pts, aa=1.6):
    return draw_mask(lambda d: d.polygon(pts, fill=255), aa)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ----------------------------------------------------------------- paint ----

def paint(canvas, mask, color):
    """alpha-composite a colour (triple or HxWx3 field) using mask"""
    m = mask[..., None] if mask.ndim == 2 else mask
    c = np.asarray(color, np.float32)
    if c.ndim == 1:
        c = c.reshape(1, 1, 3)
    canvas *= (1.0 - m)
    canvas += c * m


def mul_shadow(canvas, mask, color, strength=1.0):
    """multiply-darken, for contact shadows and occlusion"""
    m = np.clip(mask * strength, 0, 1)[..., None]
    c = np.asarray(color, np.float32).reshape(1, 1, 3)
    canvas *= (1.0 - m) + c * m


LIGHT = np.array([-0.46, -0.70, 0.55], np.float32)
LIGHT /= np.linalg.norm(LIGHT)


def normals(mask, sigma):
    """fake surface normal from the blurred mask used as a height field"""
    h = blur(mask, sigma)
    gy, gx = np.gradient(h)
    k = np.float32(sigma * 3.2)
    nx, ny = -gx * k, -gy * k
    nz = np.ones_like(nx)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    return nx * inv, ny * inv, nz * inv, h


FILL = np.array([0.72, 0.18, 0.66], np.float32)  # cool bounce from the right
FILL /= np.linalg.norm(FILL)


def shade(mask, base, *, sigma=70, amb=0.52, dif=0.62, spec=0.0,
          spec_pow=22.0, spec_col=(1, 1, 1), shadow_col=None,
          rim=0.0, rim_col=(1.0, 0.86, 0.66), tint=None, fill=0.10,
          hot=0.30):
    """return an HxWx3 shaded colour field for a blob mask"""
    nx, ny, nz, h = normals(mask, sigma)
    lam = np.clip(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2], 0, 1)
    fil = np.clip(nx * FILL[0] + ny * FILL[1] + nz * FILL[2], 0, 1)
    base = np.asarray(base, np.float32).reshape(1, 1, 3)
    if shadow_col is None:
        shadow_col = base * np.array([0.60, 0.52, 0.52], np.float32)
    else:
        shadow_col = np.asarray(shadow_col, np.float32).reshape(1, 1, 3)
    t = (amb + dif * lam)[..., None]
    # past the base colour the ramp would wash out to white, so the excess
    # goes into a small warm highlight instead
    col = shadow_col + (base - shadow_col) * np.clip(t, 0, 1.0)
    col = col + np.array([0.26, 0.20, 0.11], np.float32).reshape(1, 1, 3) \
        * np.clip(t - 1.0, 0, 1.0) * hot
    # a cool fill keeps the shadow side from going muddy
    col = col + np.array([0.22, 0.30, 0.38], np.float32).reshape(1, 1, 3) \
        * (fil * (1.0 - lam) * fill)[..., None]
    if spec:
        hv = LIGHT + np.array([0, 0, 1.0], np.float32)
        hv /= np.linalg.norm(hv)
        sp = np.clip(nx * hv[0] + ny * hv[1] + nz * hv[2], 0, 1) ** spec_pow
        col = col + np.asarray(spec_col, np.float32).reshape(1, 1, 3) * (sp * spec)[..., None]
    if rim:
        # light wrapping the right/lower edge: normal facing away from key
        rl = np.clip(-(nx * LIGHT[0] + ny * LIGHT[1]), 0, 1) ** 2.2
        edge = np.clip(1.0 - h * 3.4, 0, 1) ** 1.6
        col = col + np.asarray(rim_col, np.float32).reshape(1, 1, 3) * (rl * edge * rim)[..., None]
    if tint is not None:
        tcol, tmask = tint
        col = col * (1 - tmask[..., None]) + np.asarray(tcol, np.float32).reshape(1, 1, 3) * tmask[..., None]
    return np.clip(col, 0, 1.3)


# ------------------------------------------------------------- geometry -----
# normalized frame coordinates (0..1 over the final square)

HEAD = dict(cx=0.500, cy=0.395, rx=0.283, ry=0.262)
EYE_L = (0.380, 0.412)
EYE_R = (0.620, 0.409)
EYE_R0 = 0.0565
MUZZ = dict(cx=0.502, cy=0.566, rx=0.148, ry=0.108)
NOSE = dict(cx=0.503, cy=0.509, rx=0.049, ry=0.038)
TILT = 11.0  # degrees, counter-clockwise head tilt
CROP = (0.068, 0.028, 0.932, 0.892)  # final framing, in frame coordinates

FUR = (0.958, 0.718, 0.388)
FUR_DK = (0.470, 0.292, 0.162)
FUR_LT = (1.000, 0.902, 0.716)
CREAM = (0.968, 0.886, 0.758)
CREAM_DK = (0.668, 0.538, 0.418)
EAR = (0.790, 0.528, 0.278)
EAR_DK = (0.318, 0.175, 0.098)
CHEST = (0.928, 0.838, 0.690)
SCARF = (0.836, 0.392, 0.288)
SCARF_DK = (0.430, 0.154, 0.138)
NOSE_C = (0.192, 0.126, 0.122)


# ---------------------------------------------------------------- layers ----

def background():
    c = np.zeros((CW, CW, 3), np.float32)
    # vertical sweep, cool sage at the top, deeper teal at the base
    t = np.clip((YY - PAD) / S, 0, 1)
    top = np.array([0.733, 0.800, 0.772], np.float32)
    bot = np.array([0.336, 0.447, 0.470], np.float32)
    c += top.reshape(1, 1, 3) * (1 - t)[..., None] + bot.reshape(1, 1, 3) * t[..., None]
    # warm glow behind the head, as if the key light spills onto the wall
    r = np.sqrt((XX - u(0.42)) ** 2 + (YY - u(0.30)) ** 2) / us(0.86)
    glow = np.clip(1 - r, 0, 1) ** 2.1
    c += np.array([0.300, 0.228, 0.120], np.float32).reshape(1, 1, 3) * glow[..., None]
    # bokeh: a handful of soft out-of-focus highlights
    rng = np.random.default_rng(SEED + 7)
    spots = Image.new("L", (CW, CW), 0)
    sd = ImageDraw.Draw(spots)
    for _ in range(18):
        x = u(rng.uniform(-0.05, 1.05))
        y = u(rng.uniform(-0.05, 0.70))
        rr = us(rng.uniform(0.014, 0.046))
        sd.ellipse([x - rr, y - rr, x + rr, y + rr], fill=int(rng.uniform(50, 150)))
    sp = blur(np.asarray(spots, np.float32) / 255.0, us(0.014))
    c += np.array([0.52, 0.48, 0.30], np.float32).reshape(1, 1, 3) * (sp * 0.30)[..., None]
    # soft darkening at the bottom corners keeps the eye on the dog
    vign = smoothstep(0.30, 0.95, np.sqrt((XX - u(0.5)) ** 2 + (YY - u(0.42)) ** 2) / us(0.8))
    c *= (1 - 0.30 * vign)[..., None]
    return np.clip(c, 0, 1)


def body_masks():
    """neck + chest; the neck is what keeps the head from floating"""
    neck = blob(u(0.500), u(0.830), us(0.232), us(0.205),
                waves=[(2, 0.045, 1.6)])
    # a soft ruff of chest fur, so the neck is not a dome on a dome
    neck = np.clip(neck
                   + blob(u(0.368), u(0.775), us(0.092), us(0.070), rot=0.35)
                   + blob(u(0.636), u(0.772), us(0.090), us(0.068), rot=-0.30),
                   0, 1)
    chest = blob(u(0.500), u(1.095), us(0.405), us(0.325),
                 waves=[(3, 0.030, 0.8), (5, 0.018, 2.1)])
    # shoulders, so the chest does not read as one ball
    chest = np.clip(chest
                    + blob(u(0.262), u(1.04), us(0.195), us(0.185))
                    + blob(u(0.742), u(1.05), us(0.195), us(0.185)), 0, 1)
    return np.clip(neck + chest, 0, 1), neck


def scarf_mask():
    """a band wrapped round the neck, a small knot, one short tail"""
    band = poly(blob_pts(u(0.500), u(0.752), us(0.205), us(0.050),
                         waves=[(2, 0.10, 1.57), (1, 0.06, 0.0)]))
    band = np.clip(band + blob(u(0.500), u(0.792), us(0.190), us(0.044),
                               waves=[(2, 0.10, 1.57)]), 0, 1)
    knot = blob(u(0.366), u(0.792), us(0.060), us(0.052),
                waves=[(3, 0.08, 0.5)])
    tail = poly([(u(0.326), u(0.810)), (u(0.414), u(0.821)),
                 (u(0.452), u(1.02)), (u(0.312), u(1.02))])
    tail = np.clip(tail - blob(u(0.300), u(0.975), us(0.055), us(0.085)), 0, 1)
    return np.clip(band + knot + tail, 0, 1), knot, tail


def head_masks():
    H = HEAD
    head = blob(u(H["cx"]), u(H["cy"]), us(H["rx"]), us(H["ry"]),
                waves=[(2, -0.035, 0.0), (3, 0.022, 1.2), (5, 0.012, 0.4)])
    # cheeks: puppy fluff widening the lower half of the head
    head = np.clip(head
                   + blob(u(0.316), u(0.505), us(0.112), us(0.102))
                   + blob(u(0.688), u(0.503), us(0.112), us(0.102)), 0, 1)
    # crown fluff and a small cowlick, so the dome is not a perfect egg
    head = np.clip(head + blob(u(0.500), u(0.186), us(0.150), us(0.060)), 0, 1)
    head = np.clip(head + blob(u(0.516), u(0.152), us(0.038), us(0.046),
                               waves=[(2, 0.22, 0.9), (3, 0.10, 2.0)],
                               rot=-0.35), 0, 1)

    # pendulous ears: narrow where they join the skull, heavy at the tip,
    # hung outside the cheeks so the skull itself stays readable
    # they join at the crown and hang down over the cheeks, framing the face
    ear_l = poly(blob_pts(u(0.236), u(0.488), us(0.093), us(0.188),
                          waves=[(1, 0.26, 0.0), (2, 0.07, 1.0)], rot=0.13))
    ear_r = poly(blob_pts(u(0.772), u(0.466), us(0.089), us(0.178),
                          waves=[(1, 0.26, 0.0), (2, 0.07, 2.2)], rot=-0.17))
    muz = blob(u(MUZZ["cx"]), u(MUZZ["cy"]), us(MUZZ["rx"]), us(MUZZ["ry"]),
               waves=[(2, 0.045, 0.0), (4, 0.020, 1.0)])
    return head, ear_l, ear_r, muz


def eye(canvas, cx, cy, r, look=(0.10, 0.06), lid_col=(0.78, 0.58, 0.36),
        lid=0.80):
    """a big glossy puppy eye built from stacked gradients"""
    px, py = u(cx), u(cy)
    rr = us(r)
    d = np.sqrt((XX - px) ** 2 + (YY - py) ** 2)

    # socket: a soft warm shadow so the eye is set into the fur
    sock = np.clip(1 - d / (rr * 1.95), 0, 1) ** 1.7
    mul_shadow(canvas, sock, (0.62, 0.46, 0.38), 0.72)

    ball = 1.0 - smoothstep(rr * 0.96, rr * 1.04, d)
    # dark limbal ring to light iris, bounce light at the bottom
    t = np.clip(d / rr, 0, 1)
    iris = (np.array([0.112, 0.062, 0.042], np.float32).reshape(1, 1, 3)
            + np.array([0.300, 0.182, 0.092], np.float32).reshape(1, 1, 3)
            * (1 - smoothstep(0.35, 1.0, t))[..., None])
    bounce = np.clip(1 - np.sqrt((XX - px + rr * 0.10) ** 2
                                 + (YY - py - rr * 0.62) ** 2) / (rr * 0.70), 0, 1) ** 1.6
    iris = iris + np.array([0.42, 0.26, 0.12], np.float32).reshape(1, 1, 3) * bounce[..., None] * 0.9
    paint(canvas, ball, np.clip(iris, 0, 1))

    # pupil
    ox, oy = rr * look[0], rr * look[1]
    dp = np.sqrt((XX - px - ox) ** 2 + (YY - py - oy) ** 2)
    pup = 1.0 - smoothstep(rr * 0.50, rr * 0.60, dp)
    paint(canvas, pup, (0.052, 0.030, 0.026))

    # catchlight: one big soft highlight, one small cold one opposite
    hl = np.clip(1 - np.sqrt((XX - px + rr * 0.38) ** 2
                             + (YY - py + rr * 0.40) ** 2) / (rr * 0.37), 0, 1) ** 0.75
    paint(canvas, np.clip(hl * 1.25, 0, 1), (1.0, 0.985, 0.955))
    hl2 = np.clip(1 - np.sqrt((XX - px - rr * 0.42) ** 2
                              + (YY - py - rr * 0.30) ** 2) / (rr * 0.17), 0, 1) ** 0.8
    paint(canvas, np.clip(hl2 * 0.85, 0, 1), (0.86, 0.92, 0.95))
    # wet sheen along the top of the ball
    sheen = (np.clip(1 - d / (rr * 0.99), 0, 1) ** 0.8) * np.clip(
        1 - (YY - (py - rr * 0.95)) / (rr * 0.8), 0, 1)
    canvas += np.array([0.30, 0.27, 0.24], np.float32).reshape(1, 1, 3) * (sheen * ball)[..., None] * 0.35

    # an upper lid of fur resting on the eye stops it reading as a bead
    cover = 1.0 - smoothstep(py - rr * (0.60 + 0.42 * lid),
                             py - rr * (0.42 + 0.42 * lid), YY)
    lid_m = (1.0 - smoothstep(rr * 1.10, rr * 1.20, d)) * cover
    mul_shadow(canvas, blur(lid_m, us(0.004)), (0.50, 0.34, 0.28), 0.50)
    paint(canvas, blur(lid_m, us(0.0030)) * 0.88, lid_col)

    # upper lid shadow + a soft lash line
    lsh = np.clip(1 - np.abs((YY - (py - rr * 0.62)) / (rr * 0.55)), 0, 1)
    lsh = lsh * (1 - smoothstep(rr * 0.80, rr * 1.06, d))
    mul_shadow(canvas, lsh, (0.42, 0.28, 0.24), 0.55)
    lash = draw_mask(lambda dr: dr.arc(
        [px - rr * 1.02, py - rr * 0.86, px + rr * 1.02, py + rr * 1.18],
        198, 347, fill=255, width=int(rr * 0.16)), aa=us(0.0022))
    mul_shadow(canvas, lash, (0.34, 0.22, 0.19), 0.80)
    # tiny lower-lid light
    low = draw_mask(lambda dr: dr.arc(
        [px - rr * 0.92, py - rr * 0.55, px + rr * 0.92, py + rr * 1.22],
        25, 155, fill=255, width=int(rr * 0.11)), aa=us(0.0028))
    paint(canvas, low * 0.30, (1.0, 0.93, 0.84))


def nose_and_mouth(canvas, head_mask):
    N = NOSE
    nx_, ny_ = u(N["cx"]), u(N["cy"])
    rx, ry = us(N["rx"]), us(N["ry"])
    # rounded heart-ish nose
    nose = np.clip(
        blob(nx_, ny_, rx, ry, waves=[(2, 0.10, 0.0)])
        + blob(nx_, ny_ + ry * 0.55, rx * 0.52, ry * 0.60), 0, 1)
    mul_shadow(canvas, blur(nose, us(0.010)), (0.55, 0.40, 0.34), 0.55)
    col = shade(nose, NOSE_C, sigma=us(0.012), amb=0.60, dif=0.80,
                spec=0.95, spec_pow=10.0, spec_col=(1.0, 0.96, 0.93),
                shadow_col=(0.10, 0.07, 0.08))
    paint(canvas, nose, col)
    # nostrils
    for sx in (-1, 1):
        nos = blob(nx_ + sx * rx * 0.50, ny_ + ry * 0.12, rx * 0.17, ry * 0.26,
                   rot=sx * 0.5)
        paint(canvas, nos * 0.85, (0.085, 0.052, 0.058))
    # crisp top highlight
    hl = np.clip(1 - np.sqrt((XX - (nx_ - rx * 0.34)) ** 2
                             + (YY - (ny_ - ry * 0.52)) ** 2) / (rx * 0.42), 0, 1) ** 1.2
    paint(canvas, np.clip(hl * nose * 0.80, 0, 1), (0.92, 0.88, 0.90))

    # philtrum and a gentle closed smile
    # philtrum down to a closed smile whose corners lift
    def mouth(dr):
        w = int(us(0.0116))
        dr.line([(nx_, ny_ + ry * 0.95), (nx_, u(0.600))], fill=255, width=w)
        dr.arc([nx_ - us(0.098), u(0.556), nx_ + us(0.006), u(0.640)],
               6, 92, fill=255, width=w)
        dr.arc([nx_ - us(0.006), u(0.556), nx_ + us(0.098), u(0.640)],
               88, 174, fill=255, width=w)
    m = draw_mask(mouth, aa=us(0.0022))
    mul_shadow(canvas, m, (0.40, 0.23, 0.21), 0.86)
    # lifted corners: a touch of shadow where the lip tucks in
    for sx in (-1, 1):
        cm = blur(blob(nx_ + sx * us(0.094), u(0.602), us(0.012), us(0.009)),
                  us(0.005))
        mul_shadow(canvas, cm, (0.62, 0.42, 0.38), 0.55)
    # a hint of lower-lip shadow under the smile
    lip = blur(blob(nx_, u(0.642), us(0.052), us(0.013)), us(0.008))
    mul_shadow(canvas, lip, (0.78, 0.63, 0.56), 0.42)

    # whisker dots on the cheeks of the muzzle
    for sx in (-1, 1):
        for (dx, dy) in ((0.058, 0.552), (0.082, 0.566), (0.062, 0.582)):
            dot = blur(blob(nx_ + sx * us(dx), u(dy), us(0.0040), us(0.0034)),
                       us(0.0022))
            mul_shadow(canvas, dot, (0.72, 0.56, 0.50), 0.70)


def fur_pass(canvas, mask, flow_center, n, length, width, *,
             rng, light=0.17, dark=0.19, alpha=0.55, spread=0.55,
             sigma_blur=1.9, outward=1.0, bias=0.65, alpha_out=None):
    """paint short strokes that sample the shaded canvas underneath"""
    idx = np.flatnonzero(mask.ravel() > 0.55)
    if idx.size == 0:
        return
    pick = rng.choice(idx, size=n, replace=True)
    ys, xs = np.divmod(pick, CW)
    fcx, fcy = flow_center
    ang = np.arctan2(ys - fcy, xs - fcx) * outward
    ang = ang + rng.normal(0, spread, n)
    ln = length * rng.uniform(0.45, 1.3, n)
    lift = rng.uniform(-1.0, 1.0, n)
    layer = Image.new("RGBA", (CW, CW), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    cols = canvas[ys, xs]  # sampled base colour per stroke
    for i in range(n):
        f = lift[i]
        k = (1.0 + light * f) if f > 0 else (1.0 + dark * f)
        c = np.clip(cols[i] * k, 0, 1)
        a = int(255 * alpha * rng.uniform(0.45, 1.0))
        x0, y0 = float(xs[i]), float(ys[i])
        dx, dy = math.cos(ang[i]) * ln[i], math.sin(ang[i]) * ln[i]
        ld.line([(x0 - dx * (1 - bias), y0 - dy * (1 - bias)),
                 (x0 + dx * bias, y0 + dy * bias)],
                fill=(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255), a),
                width=int(max(1, width * (0.6 + 0.9 * rng.random()))))
    arr = np.asarray(layer, np.float32) / 255.0
    rgb, a = arr[..., :3], blur(arr[..., 3], sigma_blur)
    rgb = blur(rgb, sigma_blur)
    with np.errstate(invalid="ignore", divide="ignore"):
        rgb = np.where(a[..., None] > 1e-4, rgb / np.maximum(a[..., None], 1e-4), rgb)
    a = np.clip(a, 0, 1)
    paint(canvas, a[..., None] * np.ones((1, 1, 3), np.float32), np.clip(rgb, 0, 1))
    if alpha_out is not None:
        np.maximum(alpha_out, a, out=alpha_out)


def knit_texture(canvas, mask, rng):
    """ribbed knitting: rows of short diagonal stitches"""
    layer = Image.new("RGBA", (CW, CW), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    step = us(0.0185)
    y = u(0.695)
    row = 0
    while y < u(1.03):
        x = u(0.290) + step * 0.5 * (row % 2)
        while x < u(0.790):
            s = step * 0.60
            tilt = 1 if (row % 2 == 0) else -1
            jx, jy = rng.normal(0, step * 0.07, 2)
            ld.line([(x - s * 0.5 + jx, y + s * 0.5 * tilt + jy),
                     (x + s * 0.5 + jx, y - s * 0.5 * tilt + jy)],
                    fill=(255, 255, 255, 62), width=int(us(0.0042)))
            ld.line([(x - s * 0.5 + jx, y + s * 0.5 * tilt + jy + us(0.0042)),
                     (x + s * 0.5 + jx, y - s * 0.5 * tilt + jy + us(0.0042))],
                    fill=(0, 0, 0, 46), width=int(us(0.0028)))
            x += step
        y += step * 0.95
        row += 1
    arr = np.asarray(layer, np.float32) / 255.0
    a = blur(arr[..., 3], 2.1) * mask
    rgb = blur(arr[..., :3], 2.1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rgb = np.where(a[..., None] > 1e-4, rgb / np.maximum(a[..., None], 1e-4), rgb)
    sl = (a * 0.40)[..., None]
    canvas *= (1 - sl)
    canvas += np.clip(rgb, 0, 1) * sl


def rotate_layer(arr, deg, center):
    """rotate an HxWxC float layer about a padded-canvas point"""
    im = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))
    im = im.rotate(deg, resample=Image.BICUBIC, center=center)
    return np.asarray(im, np.float32) / 255.0


# ------------------------------------------------------------------ main ----

def render():
    rng = np.random.default_rng(SEED)
    canvas = background()

    chest, neck_m = body_masks()
    scarf, knot, tail = scarf_mask()
    head, ear_l, ear_r, muz = head_masks()

    head_all = np.clip(head + ear_l + ear_r, 0, 1)
    head_c = (u(HEAD["cx"]), u(HEAD["cy"]) + us(0.10))

    # ---- cast shadow of the whole dog on the background
    sil = np.clip(chest + head_all, 0, 1)
    sh = blur(np.roll(np.roll(sil, int(us(0.030)), axis=0), int(us(0.022)), axis=1),
              us(0.030))
    mul_shadow(canvas, sh, (0.30, 0.38, 0.40), 0.55)

    # ---- chest
    col = shade(chest, CHEST, sigma=us(0.100), amb=0.28, dif=0.92,
                shadow_col=(0.418, 0.330, 0.268), rim=0.50)
    paint(canvas, chest, col)
    # seed inside the silhouette, so strokes do not spray onto the background
    chest_in = (blur(chest, us(0.006)) > 0.985).astype(np.float32)
    fur_pass(canvas, chest_in, (u(0.50), u(0.60)), 9000, us(0.030), us(0.0034),
             rng=rng, alpha=0.34, spread=0.40)

    # ---- scarf
    mul_shadow(canvas, blur(scarf, us(0.016)), (0.50, 0.40, 0.38), 0.62)
    scol = shade(scarf, SCARF, sigma=us(0.030), amb=0.36, dif=0.94,
                 shadow_col=SCARF_DK, rim=0.45, rim_col=(1.0, 0.72, 0.52))
    paint(canvas, scarf, scol)
    knit_texture(canvas, scarf, rng)
    # folds: a couple of soft creases so the wool has weight
    for (fx, fy, frx, fry, rt, st) in ((0.452, 0.764, 0.016, 0.050, 0.22, 0.40),
                                       (0.600, 0.770, 0.014, 0.046, -0.16, 0.34),
                                       (0.372, 0.915, 0.013, 0.048, 0.10, 0.34)):
        cre = blur(blob(u(fx), u(fy), us(frx), us(fry), rot=rt), us(0.008))
        mul_shadow(canvas, cre * scarf, (0.58, 0.30, 0.26), st)
    # the knot sits proud of the band
    mul_shadow(canvas, blur(knot, us(0.012)) * np.clip(scarf - knot, 0, 1),
               (0.56, 0.28, 0.24), 0.55)
    kcol = shade(knot, SCARF, sigma=us(0.022), amb=0.52, dif=0.78,
                 shadow_col=SCARF_DK, rim=0.35)
    paint(canvas, knot, kcol)
    knit_texture(canvas, knot, rng)
    mul_shadow(canvas, blur(knot, us(0.014)) * tail, (0.56, 0.28, 0.24), 0.50)

    # ---- head, on its own layer so it can be tilted
    layer = np.zeros((CW, CW, 4), np.float32)
    hc = np.zeros((CW, CW, 3), np.float32)
    # strokes that carry past the silhouette contribute their own alpha
    tuft_a = np.zeros((CW, CW), np.float32)

    # head dome
    hcol = shade(head, FUR, sigma=us(0.082), amb=0.26, dif=1.02,
                 shadow_col=FUR_DK, rim=0.22)
    # a darker saddle over the crown, the way a retriever puppy's coat sits
    saddle = blur(blob(u(0.500), u(0.215), us(0.230), us(0.110)), us(0.040)) * head
    hcol = hcol * (1 - 0.42 * saddle[..., None]) + \
        np.asarray(EAR, np.float32).reshape(1, 1, 3) * (0.42 * saddle)[..., None]
    # lighter blaze down the forehead between the eyes
    blaze = blur(blob(u(0.500), u(0.372), us(0.058), us(0.115)), us(0.028)) * head
    hcol = hcol * (1 - 0.34 * blaze[..., None]) + \
        np.asarray(FUR_LT, np.float32).reshape(1, 1, 3) * (0.34 * blaze)[..., None]
    paint(hc, head, hcol)

    # the whole shadow side of the skull turns away from the key light
    away = np.clip(((XX - u(0.50)) * 0.62 + (YY - u(0.34)) * 0.48) / us(0.46),
                   0, 1) ** 1.25
    mul_shadow(hc, away * head, (0.70, 0.55, 0.42), 0.34)

    # muzzle, pushed forward: ambient shadow around it, a drop under the jawline
    mul_shadow(hc, blur(muz, us(0.022)) * head, (0.74, 0.60, 0.50), 0.45)
    drop = np.clip(blur(np.roll(muz, int(us(0.022)), axis=0), us(0.024)) - muz, 0, 1)
    mul_shadow(hc, drop * head, (0.70, 0.54, 0.44), 0.52)
    mcol = shade(muz, CREAM, sigma=us(0.042), amb=0.40, dif=0.88,
                 shadow_col=CREAM_DK, rim=0.30)
    paint(hc, muz, mcol)
    # the bridge of the muzzle catches the key light
    bridge = blur(blob(u(0.462), u(0.520), us(0.062), us(0.034), rot=-0.25),
                  us(0.016)) * muz
    paint(hc, bridge * 0.30, (1.0, 0.975, 0.920))

    # fur on the head: radiate from the crown, then the ears hang downward
    fur_pass(hc, head, (u(0.50), u(0.42)), 15000, us(0.022), us(0.0030),
             rng=rng, alpha=0.32, spread=0.45)
    fur_pass(hc, muz, (u(0.50), u(0.52)), 3000, us(0.014), us(0.0024),
             rng=rng, alpha=0.26, spread=0.55)

    # ---- ears, hung in front of the cheeks
    for em, (ecx, amb_e, rim_e) in ((ear_r, (0.772, 0.50, 0.0)),
                                    (ear_l, (0.236, 0.54, 0.0))):
        # each ear drops a shadow onto the skull beside it
        cast = np.clip(blur(np.roll(np.roll(em, int(us(0.014)), axis=0),
                                    int(us(0.011)), axis=1), us(0.024)) - em, 0, 1)
        mul_shadow(hc, cast * head, (0.56, 0.40, 0.30), 0.95)
        # opaque, with just a soft top edge; the fur pass blends the join
        em_a = blur(em, us(0.0035)) * smoothstep(u(0.286), u(0.312), YY)
        ecol = shade(em, EAR, sigma=us(0.050), amb=amb_e, dif=0.46,
                     shadow_col=EAR_DK, rim=rim_e, hot=0.10, fill=0.05)
        paint(hc, em_a, ecol)
        # the crown overhangs the root of the ear, so the top sits in shade
        root = (1.0 - smoothstep(u(0.300), u(0.430), YY)) * em_a
        mul_shadow(hc, root, (0.64, 0.48, 0.36), 0.30)
        fur_pass(hc, (em_a > 0.55).astype(np.float32), (u(ecx), u(0.10)),
                 6500, us(0.024), us(0.0030), rng=rng, alpha=0.26, spread=0.24)
        # crown fur combed down over the join, to hide the seam
        seam = ((em > 0.5) & (YY > u(0.268)) & (YY < u(0.412))).astype(np.float32)
        fur_pass(hc, seam, (u(ecx), u(0.10)), 2600, us(0.030), us(0.0028),
                 rng=rng, alpha=0.34, spread=0.22)
        # fur along the ear's own contour, so it is not a cut oval
        eb = blur(em_a, us(0.006))
        erim = ((eb > 0.55) & (eb < 0.99)).astype(np.float32)
        fur_pass(hc, erim, (u(ecx), u(0.14)), 3800, us(0.019), us(0.0024),
                 rng=rng, alpha=0.40, spread=0.28, light=0.08, dark=0.26,
                 bias=0.92, alpha_out=tuft_a)
        # the weight of the tip: darker along the lower contour
        lowm = np.clip(em_a - blur(np.roll(em_a, -int(us(0.028)), axis=0),
                                   us(0.018)), 0, 1)
        mul_shadow(hc, lowm, (0.70, 0.50, 0.36), 0.45)

    # features
    # pupils carried a little high: the puppy is looking up at whoever is there
    eye(hc, EYE_L[0], EYE_L[1], EYE_R0, look=(0.06, -0.06))
    eye(hc, EYE_R[0], EYE_R[1], EYE_R0, look=(0.10, -0.06))
    # brows: faint lighter arcs, they carry the expression
    for (ex, ey), s in ((EYE_L, 1), (EYE_R, -1)):
        br = blur(blob(u(ex - s * 0.004), u(ey - 0.082), us(0.052), us(0.014),
                       rot=s * 0.22), us(0.008))
        paint(hc, br * 0.26 * head, FUR_LT)
    # blush
    for cx2 in (0.330, 0.672):
        bl = blur(blob(u(cx2), u(0.512), us(0.058), us(0.040)), us(0.022)) * head
        hc[:] = np.clip(hc * (1 - 0.30 * bl[..., None])
                        + np.array([0.98, 0.64, 0.56], np.float32).reshape(1, 1, 3)
                        * (0.30 * bl)[..., None], 0, 1)
    nose_and_mouth(hc, head)

    # silhouette tufts so the outline reads as fur, not vector art
    inner = blur(head_all, us(0.006))
    # seed strictly inside the silhouette, let the strokes carry past it;
    # fade the tufts out under the jaw, where the head meets the chest
    edge = ((inner > 0.90) & (inner < 0.995)).astype(np.float32)
    edge = edge * (1.0 - smoothstep(u(0.555), u(0.655), YY))
    fur_pass(hc, edge, (u(0.50), u(0.44)), 5500, us(0.020), us(0.0023),
             rng=rng, alpha=0.28, spread=0.26, light=0.05, dark=0.30,
             bias=0.95, alpha_out=tuft_a)

    # the strokes were painted over a transparent (black) layer, so the layer
    # holds premultiplied colour; divide it back out or the fringe goes grey
    a_tot = np.clip(np.maximum(blur(head_all, us(0.0012)), tuft_a), 0, 1)
    layer[..., :3] = np.clip(hc / np.maximum(a_tot, 0.02)[..., None], 0, 1)
    layer[..., 3] = a_tot
    hc_center = head_c
    rot = rotate_layer(layer, TILT, hc_center)
    ha = rot[..., 3][..., None]

    # neck shadow where the head meets the chest
    hrot = rotate_layer(np.repeat(head_all[..., None], 3, 2), TILT, hc_center)[..., 0]
    neck = blur(np.roll(hrot, int(us(0.026)), axis=0), us(0.048))
    mul_shadow(canvas, neck * chest, (0.46, 0.37, 0.37), 0.62)

    canvas = canvas * (1 - ha) + rot[..., :3] * ha
    return np.clip(canvas, 0, 1)


def post(canvas):
    # bloom from the brightest areas
    lum = canvas @ np.array([0.30, 0.59, 0.11], np.float32)
    hi = np.clip(lum - 0.80, 0, 1)
    bl = blur(hi, us(0.018))
    canvas = canvas + (bl * 0.40)[..., None] * np.array([1.0, 0.96, 0.88], np.float32)

    # crop in on the dog: the frame is the last compositional decision
    x0, y0 = int(u(CROP[0])), int(u(CROP[1]))
    x1, y1 = int(u(CROP[2])), int(u(CROP[3]))
    n = min(x1 - x0, y1 - y0)
    c = canvas[y0:y0 + n, x0:x0 + n]

    # a gentle vignette, measured in the cropped frame
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    r = np.sqrt((xx - n * 0.50) ** 2 + (yy - n * 0.44) ** 2) / (n * 0.78)
    c = c * (1 - 0.26 * smoothstep(0.45, 1.25, r))[..., None]

    # warm the highlights, cool the shadows a touch
    l2 = np.clip(c @ np.array([0.30, 0.59, 0.11], np.float32), 0, 1)[..., None]
    c = c * (1 + 0.05 * (l2 - 0.5) * np.array([1.0, 0.2, -0.9], np.float32))
    c = np.clip(c, 0, 1)
    c = np.clip(1.02 * (c - 0.5) + 0.5 + 0.006, 0, 1)

    img = Image.fromarray((c * 255 + 0.5).astype(np.uint8))
    img = img.resize((OUT, OUT), Image.LANCZOS)

    # fine grain, added after the downscale so it stays a single pixel wide
    rng = np.random.default_rng(SEED + 99)
    a = np.asarray(img, np.float32) / 255.0
    g = rng.normal(0, 0.0016, (OUT, OUT, 1)).astype(np.float32)
    a = np.clip(a + g, 0, 1)
    return Image.fromarray((a * 255 + 0.5).astype(np.uint8))


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    img = post(render())
    path = os.path.join(root, "entry.png")
    # write then rename, so an interrupted run never leaves a partial PNG
    tmp = path + ".tmp"
    img.save(tmp, "PNG", optimize=True)
    os.replace(tmp, path)
    img.resize((300, 300), Image.LANCZOS).save(
        os.path.join(root, "preview_300.png"), "PNG")
    print(f"{path} {img.size[0]}x{img.size[1]} {os.path.getsize(path)} bytes")


if __name__ == "__main__":
    main()
