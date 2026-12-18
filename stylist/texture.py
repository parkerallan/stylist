# SPDX-License-Identifier: GPL-3.0-or-later
"""The strand texture: locks of hair painted as a flat 2D picture with numpy. Nothing here imports bpy.

A lock is drawn root at the top, tip at the bottom. Each strand is a thin stroke running down the picture.
"""
import numpy as np

FIELDS = ('count', 'length', 'length_random', 'spread', 'root_thickness', 'tip_thickness', 'wave_size', 'wave_frequency',
          'clump', 'clump_count', 'frizz', 'flyaways', 'ends', 'color', 'root_darken', 'tip_lighten', 'variation',
          'highlight_amount', 'highlight_width', 'highlight_color', 'seed')

LOOK_ITEMS = [
    ('DENSE', 'Dense', 'A full lock for covering the scalp'),
    ('MEDIUM', 'Medium', 'A general-purpose lock'),
    ('SPARSE', 'Sparse', 'A thin lock for breaking up the surface'),
    ('FLYAWAY', 'Flyaway', 'A few loose strands'),
    ('LASH', 'Lash', 'A row of eyelashes')]

STRAND_FIELDS = ('count', 'length', 'length_random', 'spread', 'root_thickness', 'tip_thickness', 'ends')

# each preset sets its look's strand and shape settings
PRESETS = {
    'DENSE': dict(count=900, length=0.97, length_random=0.08, spread=0.97, root_thickness=8.0, tip_thickness=4.0, ends='TAPERED', clump=0.0, clump_count=5, frizz=0.0, flyaways=0.0),
    'MEDIUM': dict(count=600, length=0.95, length_random=0.18, spread=0.92, root_thickness=7.0, tip_thickness=3.5, ends='TAPERED', clump=0.15, clump_count=4, frizz=0.0, flyaways=0.0),
    'SPARSE': dict(count=260, length=0.92, length_random=0.3, spread=0.85, root_thickness=6.0, tip_thickness=3.0, ends='WISPY', clump=0.3, clump_count=3, frizz=0.0, flyaways=0.02),
    'FLYAWAY': dict(count=60, length=0.9, length_random=0.5, spread=0.8, root_thickness=4.0, tip_thickness=2.0, ends='WISPY', clump=0.1, clump_count=2, frizz=0.0, flyaways=0.5),
    'LASH': dict(count=60, length=0.95, length_random=0.3, spread=0.95, root_thickness=18.0, tip_thickness=3.0, ends='TAPERED', clump=0.5, clump_count=7, frizz=0.0, flyaways=0.0),
}

HAIR_TYPES = {
    'STRAIGHT': dict(wave_size=0.0, wave_frequency=2.0, frizz=0.05),
    'WAVY': dict(wave_size=0.3, wave_frequency=2.5, frizz=0.12),
    'CURLY': dict(wave_size=0.55, wave_frequency=7.0, frizz=0.25),
}


def to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def render_lock(w, h, p):
    """Paint one lock into a (h, w, 4) float32 picture with straight alpha, row 0 at the root."""
    rng = np.random.default_rng(int(p['seed']) * 7919 + 13)
    n = int(p['count'])
    scale = h / 1024.0
    base = to_srgb(p['color'])
    hl = to_srgb(p['highlight_color'])
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    alpha = np.zeros((h, w), dtype=np.float32)

    spread = float(p['spread'])
    xr = 0.5 + (rng.random(n) - 0.5) * spread
    kc = max(1, int(p['clump_count']))
    centres = 0.5 + ((np.arange(kc) + 0.5) / kc - 0.5) * spread + (rng.random(kc) - 0.5) * spread / kc * 0.6
    which = np.argmin(np.abs(xr[:, None] - centres[None, :]), axis=1)
    clump = float(p['clump'])
    xt = xr + (centres[which] + (xr - centres[which]) * 0.12 - xr) * clump
    clump_phase = rng.random(kc) * 2 * np.pi

    ends = p['ends']
    cut = ends in ('BLUNT', 'SHAPED')
    lr = float(p['length_random']) * (0.25 if cut else 1.6 if ends == 'WISPY' else 1.0)
    length = float(p['length']) * (1 - np.clip(lr, 0, 0.95) * rng.random(n) ** 1.5)
    # Shaped: where a strand ends depends on where it sits across the lock
    u = (xt - xt.min()) / max(float(np.ptp(xt)), 1e-9)
    if ends == 'SHAPED' and p.get('end_shape') is not None:
        S = np.asarray(p['end_shape'], dtype=float)
        S = S[np.argsort(S[:, 0])]
        sx = (S[:, 0] - S[0, 0]) / np.ptp(S[:, 0])
        sy = S[:, 1]
        y = np.interp(u, sx, sy)
        # the drawn shape keeps its proportions: its height compares to its width as on the texture
        lock_w = max(float(np.ptp(xt)), 1e-3) * w / h
        drop = (y - sy.min()) / np.ptp(S[:, 0]) * lock_w     # the curve's lowest point is the longest strand
        length = length * np.clip(1 - drop / max(float(p['length']), 1e-3), 0.05, 1)
    fly = rng.random(n) < float(p['flyaways'])
    fly_dir = rng.normal(0, 1, n)

    amp = float(p['wave_size']) * 0.12 * w
    freq = float(p['wave_frequency'])
    frizz = float(p['frizz'])
    var = float(p['variation'])
    bright = np.clip(1 + rng.normal(0, 0.35, n) * var, 0.3, 1.9)
    band = np.floor(xr / max(float(p['highlight_width']), 1e-3)).astype(np.int64)
    band_rand = np.random.default_rng(int(p['seed']) * 31 + 5).random(int(band.max()) + 2)
    is_hl = band_rand[band] < float(p['highlight_amount'])
    order = rng.permutation(n)
    depth = np.empty(n)
    depth[order] = 0.72 + 0.28 * (np.arange(n) / max(1, n - 1))

    pad = 3.0 * scale + 1
    top = int(round(2 * scale))
    usable = h - top - int(round(4 * scale))
    rt = float(p['root_thickness']) * scale
    tt = float(p['tip_thickness']) * scale
    fz_f1 = rng.uniform(9, 16, n)
    fz_f2 = rng.uniform(22, 38, n)
    fz_p1 = rng.random(n) * 6.283
    fz_p2 = rng.random(n) * 6.283
    ph_jit = rng.normal(0, 0.6, n)

    # pass 1: the path of every strand, then shrink the lock sideways if it would leave its cell
    amp_i = amp * np.clip(1 + rng.normal(0, 0.25, n), 0.3, 1.8)
    freq_i = freq * (1 + rng.normal(0, 0.07, n))
    stagger = (rng.random(n) * 0.025 * usable).astype(np.int64)
    paths = {}
    dev = 0.0
    for i in range(n):
        rows = int(max(2, round(length[i] * usable))) - int(stagger[i])
        rows = max(2, rows)
        t = np.arange(rows) / (rows - 1)
        x = (xr[i] + (xt[i] - xr[i]) * t ** 1.3) * w
        env = np.clip(t * 5, 0, 1)
        if amp > 0:
            x = x + amp_i[i] * env * np.sin(2 * np.pi * freq_i[i] * t * length[i] + clump_phase[which[i]] + ph_jit[i])
        if frizz > 0:
            x = x + frizz * 0.02 * w * env * (np.sin(fz_f1[i] * t * 6.283 + fz_p1[i]) + 0.6 * np.sin(fz_f2[i] * t * 6.283 + fz_p2[i]))
        if fly[i]:
            x = x + fly_dir[i] * 0.22 * w * t ** 1.8 + 0.03 * w * np.sin(t * 9 + fz_p1[i])
        paths[i] = x
        dev = max(dev, float(np.abs(x - w * 0.5).max()))
    room = w * 0.5 - pad - max(rt, tt) * 2 - 3
    squeeze = min(1.0, room / dev) if dev > 1e-6 else 1.0

    for i in order:
        x = w * 0.5 + (paths[i] - w * 0.5) * squeeze
        rows = len(x)
        y = np.arange(rows) + int(stagger[i])
        t = np.arange(rows) / (rows - 1)
        th = rt + (tt - rt) * t
        a = np.ones(rows)
        if ends == 'TAPERED':
            f = 1 - _smooth((t - 0.7) / 0.3)
            th = th * (0.25 + 0.75 * f)
            a = 1 - _smooth((t - 0.88) / 0.12)
        elif ends == 'WISPY':
            f = 1 - _smooth((t - 0.45) / 0.55)
            th = th * (0.2 + 0.8 * f)
            a = 1 - _smooth((t - 0.6) / 0.4)
        else:
            a = 1 - _smooth((t - 0.985) / 0.015)
        slope = np.gradient(x)
        half = np.minimum(th * np.sqrt(1 + slope * slope), th * 4) * 0.5
        W = int(np.ceil(half.max())) + 2
        x = np.clip(x, W + pad, w - W - pad - 1)
        xi = np.floor(x).astype(np.int64)[:, None] + np.arange(-W, W + 1)[None, :]
        d = np.abs(xi + 0.5 - x[:, None])
        cov = np.clip(half[:, None] + 0.5 - d, 0, np.minimum(1.0, 2 * half)[:, None]) * a[:, None]
        yi = np.broadcast_to((y + top)[:, None], xi.shape)
        col = (hl * 0.85 + base * 0.15) if is_hl[i] else base
        col = col * bright[i] * depth[i]
        dark = 1 - float(p['root_darken']) * (1 - _smooth(t / 0.45))
        light = float(p['tip_lighten']) * t * t * 0.7
        c = np.clip(col[None, :] * dark[:, None], 0, 1)
        c = c + (1 - c) * light[:, None]
        # slightly darker edges give each strand some roundness
        edge = 1 - 0.25 * np.clip(d / np.maximum(half[:, None], 0.5), 0, 1) ** 2
        cc = (c[:, None, :] * edge[..., None]).astype(np.float32)
        cv = cov.astype(np.float32)
        rgb[yi, xi] = rgb[yi, xi] * (1 - cv[..., None]) + cc * cv[..., None]
        alpha[yi, xi] = alpha[yi, xi] * (1 - cv) + cv

    out = np.empty((h, w, 4), dtype=np.float32)
    safe = np.maximum(alpha, 1e-6)[..., None]
    out[..., :3] = np.where(alpha[..., None] > 1e-4, rgb / safe, base.astype(np.float32)[None, None, :])
    out[..., 3] = alpha
    return np.clip(out, 0, 1)


def cells(count, size):
    """Pixel columns (x0, x1) of each variant in an atlas `size` wide."""
    count = max(1, count)
    return [(int(round(i * size / count)), int(round((i + 1) * size / count))) for i in range(count)]


def render_atlas(variants, size):
    """All variants side by side in one square (size, size, 4) picture, row 0 at the top."""
    atlas = np.zeros((size, size, 4), dtype=np.float32)
    if not variants:
        return atlas
    mean = np.mean([to_srgb(v['color']) for v in variants], axis=0)
    atlas[..., :3] = mean.astype(np.float32)
    for v, (x0, x1) in zip(variants, cells(len(variants), size)):
        atlas[:, x0:x1] = render_lock(x1 - x0, size, v)
    return atlas
