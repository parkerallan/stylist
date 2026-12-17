# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure numpy geometry: splines, frames, card strips, walls, swept profiles, curls, braids, welding, caps.

Nothing here imports bpy. Faces are Python lists of vertex indices; vertices are (n, 3) float arrays.
"""
import math

import numpy as np

# Built-in cross-sections, as closed 2D outlines in a -1..1 box (x = across the lock, y = away from the head).
# Stylized anime locks are wide, thin and polygonal: the flat faces stay crisp (see SHARP in build.py).
PROFILES = {
    'QUAD': [(-1, -0.35), (1, -0.35), (1, 0.35), (-1, 0.35)],
    'TRAPEZOID': [(-1, -0.35), (1, -0.35), (0.55, 0.35), (-0.55, 0.35)],
    'TRIANGLE': [(-1, -0.35), (1, -0.35), (0, 0.5)],
    'HALF_CIRCLE': [(math.cos(k * math.pi / 5), math.sin(k * math.pi / 5) * 0.8 - 0.35) for k in range(6)],
    'CIRCLE': [(math.cos(k * math.pi / 4 - math.pi / 2), math.sin(k * math.pi / 4 - math.pi / 2)) for k in range(8)],
}
PROFILE_LABELS = {'QUAD': 'Quad', 'TRAPEZOID': 'Trapezoid', 'TRIANGLE': 'Triangle', 'HALF_CIRCLE': 'Half Circle', 'CIRCLE': 'Circle'}


def ease(s):
    s = np.clip(s, 0, 1)
    return s * s * (3 - 2 * s)


def three(a, b, c, t):
    """A value going smoothly from a (root) through b (middle) to c (tip) as t runs 0 to 1."""
    t = np.asarray(t, dtype=float)
    return np.where(t < 0.5, a + (b - a) * ease(t * 2), b + (c - b) * ease(t * 2 - 1))


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def spline(P, sub=12, closed=False):
    """Centripetal Catmull-Rom through the control points P (n, 3).
    Returns (points (m, 3), u (m,)) where u is the control-point parameter of each sample (0 .. n-1, or 0 .. n if closed)."""
    P = np.asarray(P, dtype=float).reshape(-1, 3)
    n = len(P)
    if n == 1:
        return P.copy(), np.zeros(1)
    if n == 2 and not closed:
        s = np.linspace(0, 1, sub + 1)
        return P[0] + (P[1] - P[0]) * s[:, None], s
    if closed:
        ext = np.vstack([P[-1:], P, P[:2]])
        nseg = n
    else:
        ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
        nseg = n - 1
    P0, P1, P2, P3 = ext[:-3], ext[1:-2], ext[2:-1], ext[3:]

    def dt(a, b):
        return np.maximum(np.linalg.norm(b - a, axis=1), 1e-9) ** 0.5

    t0 = np.zeros(nseg)
    t1 = t0 + dt(P0, P1)
    t2 = t1 + dt(P1, P2)
    t3 = t2 + dt(P2, P3)
    s = np.linspace(0, 1, sub, endpoint=False)
    t = (t1[:, None] + (t2 - t1)[:, None] * s[None, :])[..., None]

    def lerp(a, b, ta, tb):
        ta = ta[:, None, None]
        tb = tb[:, None, None]
        return (tb - t) / (tb - ta) * a + (t - ta) / (tb - ta) * b

    Q0, Q1, Q2, Q3 = (x[:, None, :] for x in (P0, P1, P2, P3))
    A1, A2, A3 = lerp(Q0, Q1, t0, t1), lerp(Q1, Q2, t1, t2), lerp(Q2, Q3, t2, t3)
    B1, B2 = lerp(A1, A2, t0, t2), lerp(A2, A3, t1, t3)
    C = lerp(B1, B2, t1, t2).reshape(-1, 3)
    u = (np.arange(nseg)[:, None] + s[None, :]).ravel()
    end = P[:1] if closed else P[-1:]
    return np.vstack([C, end]), np.concatenate([u, [float(nseg)]])


def arclen(pts):
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def resample(pts, fr, extras=()):
    """Positions (and each 1D array in extras) at the arc-length fractions fr. Returns (positions, extras, length)."""
    s = arclen(pts)
    L = float(s[-1])
    x = np.asarray(fr, dtype=float) * L
    if L < 1e-12:
        out = np.repeat(pts[:1], len(x), axis=0)
        return out, [np.repeat(e[:1], len(x)) for e in extras], 0.0
    out = np.stack([np.interp(x, s, pts[:, k]) for k in range(3)], axis=1)
    return out, [np.interp(x, s, e) for e in extras], L


def row_fractions(pts, step, deviation=0.0, min_rows=2, max_rows=400):
    """Arc-length fractions of the edge loops along a dense curve: one about every `step`, plus extra ones where
    the curve turns (one per `deviation` radians of bend; 0 turns that off)."""
    s = arclen(pts)
    L = float(s[-1])
    if L < 1e-12 or step <= 0:
        return np.linspace(0, 1, min_rows)
    w = s / step
    if deviation > 1e-6 and len(pts) > 2:
        T = unit(np.diff(pts, axis=0))
        ang = np.arccos(np.clip((T[:-1] * T[1:]).sum(1), -1, 1))
        w = w + np.concatenate([[0.0], np.cumsum(ang), [ang.sum()]]) / deviation
    n = int(min(max_rows, max(min_rows - 1, math.ceil(w[-1] - 1e-6))))
    targets = np.linspace(0, w[-1], n + 1)
    return np.clip(np.interp(targets, w, s) / L, 0, 1)


def tangents(pts):
    if len(pts) < 2:
        return np.tile([0.0, 0.0, 1.0], (len(pts), 1))
    return unit(np.gradient(pts, axis=0))


def any_perp(t):
    a = np.array([1.0, 0, 0]) if abs(t[0]) < 0.9 else np.array([0, 1.0, 0])
    return unit(np.cross(t, a))


def frames_hint(pts, hint):
    """Per-row frame (T, S, N): N is `hint` (m, 3) made perpendicular to the tangent, S = T x N."""
    T = tangents(pts)
    N = hint - (hint * T).sum(1, keepdims=True) * T
    for i in range(len(N)):
        if np.linalg.norm(N[i]) < 1e-6:
            N[i] = N[i - 1] if i and np.linalg.norm(N[i - 1]) > 1e-6 else any_perp(T[i])
    N = unit(N)
    return T, np.cross(T, N), N


def frames_transport(pts, n0, up=None):
    """Per-row frame with the normal carried along the curve without twisting, starting from n0."""
    T = tangents(pts)
    N = np.zeros_like(pts)
    n = n0 - np.dot(n0, T[0]) * T[0]
    if up is not None and np.dot(n, n) < 0.09 * np.dot(n0, n0):
        # the curve runs along n0 (a lock leaving the crown): face up instead
        n = up - np.dot(up, T[0]) * T[0]
    n = any_perp(T[0]) if np.linalg.norm(n) < 1e-6 else n / np.linalg.norm(n)
    N[0] = n
    for i in range(1, len(pts)):
        axis = np.cross(T[i - 1], T[i])
        sn = np.linalg.norm(axis)
        if sn > 1e-9:
            axis /= sn
            ang = math.atan2(sn, float(np.dot(T[i - 1], T[i])))
            c, s = math.cos(ang), math.sin(ang)
            n = n * c + np.cross(axis, n) * s + axis * np.dot(axis, n) * (1 - c)
        n = n - np.dot(n, T[i]) * T[i]
        n = n / max(np.linalg.norm(n), 1e-12)
        N[i] = n
    return T, np.cross(T, N), N


def roll(S, N, ang):
    """Rotate the S / N pair about the tangent by ang (m,) radians."""
    c = np.cos(ang)[:, None]
    s = np.sin(ang)[:, None]
    return c * S + s * N, c * N - s * S


def card_strip(pts, S, width, cols=1):
    """A flat strip of quads: rows along pts, `cols` quads across. Returns (verts, faces, (row, col) of every vertex)."""
    m = len(pts)
    u = np.linspace(-0.5, 0.5, cols + 1)
    V = pts[:, None, :] + S[:, None, :] * (width[:, None] * u[None, :])[..., None]
    k = cols + 1
    faces = []
    for r in range(m - 1):
        for c in range(cols):
            a = r * k + c
            faces.append([a, a + 1, a + k + 1, a + k])
    return V.reshape(-1, 3), faces, k


def no_fold(pts, S, lo, hi, keep=0.85):
    """Card edges sit at pts + S * lo and pts + S * hi. On the inside of a bend tighter than the edge's distance from
    pts, that edge would run backwards and fold the card over itself. Pull such an edge in towards pts until every
    edge moves forwards. Returns the new (lo, hi); edges that do not fold are left as they are."""
    lo = np.asarray(lo, dtype=float).copy()
    hi = np.asarray(hi, dtype=float).copy()
    if len(pts) < 3:
        return lo, hi
    # how sharply the centre line turns towards each side, row by row
    T = np.gradient(pts, axis=0)
    ds = np.maximum(np.linalg.norm(T, axis=1), 1e-12)
    T = T / ds[:, None]
    kS = np.einsum('ij,ij->i', np.gradient(T, axis=0) / ds[:, None], S)
    for off in (lo, hi):
        # an edge at distance off moves at (1 - off * kS) times the centre's speed; at 0 it folds. Keep it at a
        # quarter or more
        bend = off * kS
        f = np.where(bend > 0.75, 0.75 / np.maximum(bend, 1e-12), 1.0)
        if f.min() < 1.0:
            # spread the narrowing over the rows around it, so the edge curves in instead of making a corner
            f = np.minimum(f, np.minimum(np.r_[f[1:], f[-1]], np.r_[f[0], f[:-1]]))
            for _ in range(2):
                f = (np.r_[f[0], f[:-1]] + 2 * f + np.r_[f[1:], f[-1]]) / 4
            off *= f
    for _ in range(12):
        changed = False
        for off in (lo, hi):
            E = pts + S * off[:, None]
            step_c = np.diff(pts, axis=0)
            step_e = np.diff(E, axis=0)
            along = np.einsum('ij,ij->i', step_e, step_c)
            need = np.einsum('ij,ij->i', step_c, step_c) * (1 - keep)
            bad = np.nonzero(along < need)[0]
            if len(bad) == 0:
                continue
            changed = True
            for i in bad:
                for j in (i, i + 1):
                    off[j] *= 0.8
        if not changed:
            break
    return lo, hi


def card_columns(pts, S, lo, hi, limit=0.75, most=4):
    """How many quads across a card needs. One, unless a bend makes one edge much shorter than the other: a quad
    that uneven bends the texture where it is split into triangles, so it is cut into narrower columns."""
    if len(pts) < 2:
        return 1
    a = np.linalg.norm(np.diff(pts + S * lo[:, None], axis=0), axis=1)
    b = np.linalg.norm(np.diff(pts + S * hi[:, None], axis=0), axis=1)
    ratio = float((np.minimum(a, b) / np.maximum(np.maximum(a, b), 1e-12)).min())
    if ratio > limit or most < 2:
        return 1
    return int(min(most, max(2, np.ceil((1 - ratio) / 0.2))))


def card_strip_edges(pts, S, lo, hi, cols=1):
    """A flat strip `cols` quads wide whose edges sit at pts + S * lo and pts + S * hi.
    Returns (verts, faces, vertices per row)."""
    u = np.linspace(0, 1, cols + 1)
    off = lo[:, None] + (hi - lo)[:, None] * u[None, :]
    V = pts[:, None, :] + S[:, None, :] * off[..., None]
    k = cols + 1
    faces = []
    for r in range(len(pts) - 1):
        for c in range(cols):
            a = r * k + c
            faces.append([a, a + 1, a + k + 1, a + k])
    return V.reshape(-1, 3), faces, k


def wall_grid(A, B, nrm, seg, bulge=0.0, offset=0.0):
    """Surface lofted between two sampled curves A and B (m, 3 each). nrm (m, 3) is the direction bulge pushes.
    Returns (verts, faces, columns per row)."""
    m = len(A)
    u = np.linspace(0, 1, seg + 1)
    d = np.linalg.norm(B - A, axis=1)
    arch = np.sin(np.pi * u)
    push = d[:, None] * bulge * arch[None, :] + offset * (arch ** 0.25)[None, :]
    G = A[:, None, :] * (1 - u)[None, :, None] + B[:, None, :] * u[None, :, None] + nrm[:, None, :] * push[..., None]
    k = seg + 1
    faces = []
    for r in range(m - 1):
        for c in range(seg):
            a = r * k + c
            faces.append([a, a + 1, a + k + 1, a + k])
    return G.reshape(-1, 3), faces, k


def tube(centers, S, N, radius, profile, cap_root=True, cap_tip=True, depth=None):
    """A cross-section swept along a centre line. radius is (m,); depth (m,), if given, scales the cross-section's
    thickness only (its N side), row by row. Returns (verts, faces)."""
    prof = np.asarray(profile, dtype=float)
    k = len(prof)
    m = len(centers)
    thick = radius if depth is None else radius * depth
    V = (centers[:, None, :]
         + S[:, None, :] * (radius[:, None] * prof[None, :, 0])[..., None]
         + N[:, None, :] * (thick[:, None] * prof[None, :, 1])[..., None]).reshape(-1, 3)
    faces = []
    for r in range(m - 1):
        for j in range(k):
            a = r * k + j
            b = r * k + (j + 1) % k
            faces.append([a, a + k, b + k, b])
    if cap_root and radius[0] > 1e-9:
        faces.append(list(range(k)))
    if cap_tip and radius[-1] > 1e-9:
        base = (m - 1) * k
        faces.append([base + j for j in reversed(range(k))])
    return V, faces


def orient_outward(verts, faces, center):
    """Flip all faces if, on balance, they face towards `center`."""
    total = 0.0
    for f in faces:
        p = verts[f]
        n = np.cross(p[1] - p[0], p[2] - p[0]) if len(f) == 3 else np.cross(p[2] - p[0], p[3 % len(f)] - p[1])
        total += float(np.dot(n, p.mean(0) - center))
    if total < 0:
        return [list(reversed(f)) for f in faces]
    return faces


def face_normal(verts, f):
    p = verts[f]
    if len(f) == 3:
        return np.cross(p[1] - p[0], p[2] - p[0])
    return np.cross(p[2] - p[0], p[3] - p[1])


def weld(verts, faces, tol, tags=None, corners=None):
    """Merge vertices closer than tol; drop faces that collapse. Returns (verts, faces, tags), plus the per-face
    corner data kept in step with the faces when `corners` (a list per face, one item per corner) is given."""
    if len(verts) == 0:
        return (verts, faces, tags) if corners is None else (verts, faces, tags, corners)
    q = np.round(verts / max(tol, 1e-12)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).ravel()
    out = []
    out_c = []
    seen = set()
    for fi, f in enumerate(faces):
        g = []
        cf = None if corners is None else corners[fi]
        gc = None if cf is None else []
        for n, i in enumerate(f):
            j = int(inv[i])
            if not g or g[-1] != j:
                g.append(j)
                if gc is not None:
                    gc.append(cf[n])
        if len(g) > 1 and g[0] == g[-1]:
            g.pop()
            if gc is not None:
                gc.pop()
        if len(g) < 3 or len(set(g)) != len(g):
            continue
        key = frozenset(g)
        if key in seen:
            continue
        seen.add(key)
        out.append(g)
        out_c.append(gc)
    t = None if tags is None else tags[first]
    return (verts[first], out, t) if corners is None else (verts[first], out, t, out_c)


def grid_corners(faces, cols, wrap, u, v, island):
    """Corner UVs for faces of a grid whose vertex i sits at row i // cols, column i % cols (a swept tube when
    `wrap`, its last column meeting the first). u (cols + 1 when wrap, else cols) and v (rows) are positions in
    real distances. Faces that are not grid quads (caps) get None, to be laid flat on their own."""
    rows = len(v)
    out = []
    for f in faces:
        if len(f) != 4 or max(f) >= rows * cols or len({i // cols for i in f}) != 2:
            out.append(None)            # a cap (all on one row), not a quad between two rows
            continue
        js = [i % cols for i in f]
        wrapped = wrap and max(js) - min(js) > 1
        out.append([(u[cols] if (wrapped and j == 0) else u[j], v[i // cols], island) for i, j in zip(f, js)])
    return out


def flat_corners(verts, faces, corners, island):
    """Give every face without corner UVs (None) an island of its own, laid flat in its plane."""
    out = []
    for f, c in zip(faces, corners):
        if c is not None:
            out.append(c)
            continue
        island += 1
        p = verts[f]
        x = unit(p[1] - p[0])
        n = np.cross(p[1] - p[0], p[-1] - p[0])
        y = unit(np.cross(n, x)) if np.linalg.norm(n) > 1e-12 else any_perp(x)
        q = p - p[0]
        out.append([(float(np.dot(d, x)), float(np.dot(d, y)), island) for d in q])
    return out, island


def lengths_along(points):
    """Distance from the first point to each point along a polyline."""
    d = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def _shelves(sizes, order, width, pad):
    place = [None] * len(sizes)
    x = y = pad
    row_h = 0.0
    used_w = 0.0
    for i in order:
        w, hh = sizes[i]
        if x + w + pad > width and x > pad:
            x = pad
            y += row_h + pad
            row_h = 0.0
        place[i] = (x, y)
        x += w + pad
        used_w = max(used_w, x)
        row_h = max(row_h, hh)
    return place, max(used_w, y + row_h + pad)


def pack_islands(islands, gap=0.004):
    """Place islands (each an (n, 2) array of points in real distances) side by side in one square, all at the same
    scale, tallest first in rows; several row widths are tried and the tightest square is kept. `gap` is the space
    between islands as a share of the square. Returns one (n, 2) array per island, in 0..1."""
    boxes = []
    for P in islands:
        lo = P.min(0) if len(P) else np.zeros(2)
        hi = P.max(0) if len(P) else np.zeros(2)
        boxes.append((lo, np.maximum(hi - lo, 1e-9)))
    sizes = [(float(sz[0]), float(sz[1])) for _lo, sz in boxes]
    area = sum(w * hh for w, hh in sizes)
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i][1])
    widest = max(w for w, _h in sizes)
    best = None
    for f in np.linspace(0.8, 2.0, 25):
        width = max(math.sqrt(area) * f, widest)
        pad = gap * width
        place, side = _shelves(sizes, order, width + 2 * pad, pad)
        if best is None or side < best[1]:
            best = (place, side)
    place, side = best
    return [(islands[i] - boxes[i][0] + np.array(place[i])) / side for i in range(len(islands))]



def boundary_loops(faces):
    """Closed loops of boundary edges, each as a list of vertex indices in face-winding order."""
    edges = set()
    for f in faces:
        for i in range(len(f)):
            edges.add((f[i], f[(i + 1) % len(f)]))
    nxt = {}
    for a, b in edges:
        if (b, a) not in edges:
            nxt.setdefault(a, []).append(b)
    loops = []
    while nxt:
        start = next(iter(nxt))
        loop = [start]
        cur = start
        ok = True
        while True:
            outs = nxt.get(cur)
            if not outs:
                ok = False
                break
            b = outs.pop()
            if not outs:
                del nxt[cur]
            if b == start:
                break
            loop.append(b)
            cur = b
            if len(loop) > 100000:
                ok = False
                break
        if ok and len(loop) >= 3:
            loops.append(loop)
    return loops


def cap_loops(verts, faces, tags, want):
    """Close every boundary loop whose vertices all carry a tag in `want` (0 = root row, 1 = tip row)."""
    extra = []
    add = []
    for loop in boundary_loops(faces):
        t = tags[loop]
        for tag in want:
            if np.all(t == tag):
                rl = list(reversed(loop))
                if len(rl) <= 4:
                    extra.append(rl)
                else:
                    c = len(verts) + len(add)
                    add.append(verts[rl].mean(0))
                    for i in range(len(rl)):
                        extra.append([rl[i], rl[(i + 1) % len(rl)], c])
                break
    if add:
        verts = np.vstack([verts, np.array(add)])
        tags = np.concatenate([tags, np.full(len(add), -1)])
    return verts, faces + extra, tags


def curl_centers(centers, S, N, turns, radius, tighten=0.0, start=0.1):
    """Wind a centre line into a spiral around itself."""
    m = len(centers)
    t = np.linspace(0, 1, m)
    grow = np.clip((t - start) / max(1e-6, min(0.25, 1 - start)), 0, 1)
    grow = grow * grow * (3 - 2 * grow)
    rad = radius * grow * (1 - tighten * t)
    ang = 2 * math.pi * turns * t ** (1 + tighten)
    return centers + S * (rad * np.cos(ang))[:, None] + N * (rad * np.sin(ang))[:, None]


def noise_offsets(t, count, seed):
    """Smooth random values in about -1..1 along t (0..1): a few sine waves with random phases."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(t)
    amp = 1.0
    total = 0.0
    for octave in range(3):
        f = count * (1.7 ** octave) * rng.uniform(0.8, 1.25)
        out += amp * np.sin(2 * math.pi * f * t + rng.uniform(0, 2 * math.pi))
        total += amp
        amp *= 0.5
    return out / total


def wave_centers(centers, S, N, count, size, angle=0.0, start=0.15):
    """Swing a centre line from side to side in a sine wave, growing in smoothly after `start`."""
    m = len(centers)
    t = np.linspace(0, 1, m)
    grow = np.clip((t - start) / max(1e-6, min(0.25, 1 - start)), 0, 1)
    grow = grow * grow * (3 - 2 * grow)
    d = S * math.cos(angle) + N * math.sin(angle)
    return centers + d * (size * grow * np.sin(2 * math.pi * count * t))[:, None]


def braid_centers(centers, S, N, strands, crossings, spread, k):
    """Centre line of strand k of a braid."""
    m = len(centers)
    t = np.linspace(0, 1, m)
    ph = math.pi * crossings * t + 2 * math.pi * k / strands
    ease = np.clip(t / 0.08, 0, 1)
    x = spread * np.sin(ph) * ease
    y = spread * 0.5 * np.sin(2 * ph) * ease
    return centers + S * x[:, None] + N * y[:, None]


def mirror_piece(verts, faces, uvs=None):
    v = verts.copy()
    v[:, 0] *= -1
    f = [list(reversed(x)) for x in faces]
    if uvs is not None:
        uvs = [list(reversed(x)) for x in uvs]
    return v, f, uvs


def tri_count(faces):
    return sum(len(f) - 2 for f in faces)


def trim_points(P, factor, count=None):
    """Control points of the same curve made `factor` times as long, measured from the root."""
    P = np.asarray(P, dtype=float)
    pts, _ = spline(P, 16)
    s = arclen(pts)
    L = s[-1]
    n = count or len(P)
    if factor <= 1.0:
        out, _, _ = resample(pts, np.linspace(0, factor, n))
        return out
    d = unit(pts[-1] - pts[-2])
    ext = np.vstack([pts, pts[-1] + d * L * (factor - 1.0)])
    out, _, _ = resample(ext, np.linspace(0, 1, n))
    return out


def simplify(P, tol):
    """Ramer-Douglas-Peucker on a polyline."""
    P = np.asarray(P, dtype=float)
    if len(P) < 3:
        return P
    keep = np.zeros(len(P), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(P) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        ab = P[b] - P[a]
        L = np.linalg.norm(ab)
        seg = P[a + 1:b]
        if L < 1e-12:
            d = np.linalg.norm(seg - P[a], axis=1)
        else:
            d = np.linalg.norm(np.cross(seg - P[a], ab / L), axis=1)
        i = int(np.argmax(d))
        if d[i] > tol:
            k = a + 1 + i
            keep[k] = True
            stack.append((a, k))
            stack.append((k, b))
    return P[keep]
