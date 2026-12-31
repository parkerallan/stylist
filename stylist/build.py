# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn a hair's guides into its mesh. Called after every edit; the result is ordinary polygons."""
import math

import bpy
import numpy as np
from mathutils.kdtree import KDTree

from . import core, geom, keep, materials

revision = 0   # bumped on every rebuild so the viewport overlay knows to refresh


def _sample(g, fr, sub=12):
    P = core.coords(g)
    w, t = core.point_arrays(g)
    pts, u = geom.spline(P, sub)
    idx = np.arange(len(P)) if len(P) > 2 else np.array([0.0, 1.0])
    if len(P) == 2:
        u = u  # already 0..1
    wd = np.interp(u, idx, w)
    td = np.interp(u, idx, t)
    yd = np.interp(u, idx, core.point_scale_y(g))
    pos, (wr, tr, yr), L = geom.resample(pts, fr, (wd, td, yd))
    return pos, wr, tr, L, yr


def _point_fractions(g, segments, sub=12):
    """Arc-length fractions of the card's rows: `segments` evenly spaced quads between each pair of guide points."""
    pts, u = geom.spline(core.coords(g), sub)
    s = geom.arclen(pts)
    if s[-1] < 1e-12:
        return np.linspace(0, 1, segments + 1)
    knots = np.interp(np.arange(int(round(u[-1])) + 1), u, s) / s[-1]
    fr = [np.linspace(a, b, segments + 1)[:-1] for a, b in zip(knots[:-1], knots[1:])]
    return np.concatenate(fr + [[1.0]])


def _variant_index(h, g):
    nv = max(1, len(h.variants))
    v = g.card.variant
    if 1 <= v <= nv:
        return v - 1, nv
    return 0, nv     # no look of its own: the first look


def _fork_frac(P, q):
    """Arc-length fraction along the curve through P of the place nearest q: where an arm grows from."""
    pts, _u = geom.spline(P, 12)
    s = geom.arclen(pts)
    if s[-1] < 1e-12:
        return 0.0
    q = np.asarray(q, dtype=float)
    a, b = pts[:-1], pts[1:]
    d = b - a
    dd = np.maximum((d * d).sum(1), 1e-18)
    t = np.clip(((q - a) * d).sum(1) / dd, 0, 1)
    near = a + d * t[:, None]
    i = int(np.argmin(np.linalg.norm(near - q, axis=1)))
    return float((s[i] + (s[i + 1] - s[i]) * t[i]) / s[-1])


def _arms(h, g, gm, drawn):
    """The arms growing from g that are built with it, and the fraction along g where each grows from."""
    P = core.coords(g)
    out = []
    for a in h.guides:
        if a.parent == g.uid and a.uid != g.uid and a.uid in drawn and a.uid not in out:
            out.append((a, _fork_frac(P, a.points[0].co)))
    return out


def _families(h, drawn):
    """Each forked curve as (root, [lines in build order]); a line whose parent is not built is a root of its own."""
    gm = {g.uid: g for g in h.guides}
    roots = [g for g in h.guides if g.uid in drawn and not (g.parent and g.parent != g.uid and g.parent in drawn)]
    return gm, roots


def _row_at(fr, f):
    return int(np.argmin(np.abs(fr - np.clip(f, 0, 1))))


# ---------------------------------------------------------------- forked curves
#
# A forked curve is one lock (or one card) that divides. Each line of the fork is sampled into rows; an arm's first
# row is its parent's row where it grows. At a fork the cross-section is cut in parts, one per line leaving it, so
# the parts share the edges along the cuts and nothing overlaps. Past the fork each part slides over onto its own
# line. Cross-sections are kept in the root's own coordinates, so every cut of the fork is known before any ring is
# made and every ring has a vertex wherever a cut meets it.

class _Node:
    def __init__(self, g, rows):
        self.g = g
        self.rows = rows
        self.forks = {}         # row -> [arm nodes]


def _fork_nodes(h, root, gm, drawn, rows_fn):
    """The lines of a fork with their rows, parents first. rows_fn(g, extra fractions, start fraction, snap)
    returns a dict with 'fr', 'gfr', 'pts' and the per-row data, or None; snap_fn(rows, r) gives an arm's first row."""
    nodes = []
    todo = [(root, 0.0, None, None, None)]
    seen = set()
    while todo:
        g, gs, snap, parent, f = todo.pop(0)
        if g.uid in seen:
            continue
        seen.add(g.uid)
        arms = _arms(h, g, gm, drawn)
        rows = rows_fn(g, np.array([fa for _a, fa in arms]), gs, snap)
        if rows is None:
            continue
        node = _Node(g, rows)
        nodes.append(node)
        if parent is not None:
            parent.forks.setdefault(f, []).append(node)
        for a, fa in arms:
            r = _row_at(rows['fr_rows'], fa)
            todo.append((a, float(rows['gfr'][r]), rows['snap'](r), node, r))
    return nodes


def _plan(root, start, split):
    """Walk the fork from its root: [(node, first row, last row, state, from_fork, to_fork)] for every stretch
    between forks. split(state, node, row, directions) gives one state per line leaving the fork, in that order."""
    spans = []

    def walk(node, r0, state, from_fork):
        n = len(node.rows['fr'])
        cur = r0
        for r in sorted(node.forks):
            kids = node.forks[r]
            if r > cur:
                spans.append((node, cur, r, state, from_fork, True))
            pts = node.rows['pts']
            leave = []
            if r < n - 1:
                leave.append((None, pts[r + 1] - pts[r]))
            for k in kids:
                kp = k.rows['pts']
                leave.append((k, kp[min(1, len(kp) - 1)] - kp[0]))
            states = split(state, node, r, [d for _k, d in leave])
            main = None
            for (k, _d), st in zip(leave, states):
                if k is None:
                    main = st
                else:
                    walk(k, 0, st, True)
            if main is None:
                return
            state, cur, from_fork = main, r, True
        if cur < n - 1:
            spans.append((node, cur, n - 1, state, from_fork, False))

    walk(root, 0, start, False)
    return spans


def _blend(pts):
    """0 at the first row to 1 at the last, smoothly, along the arc."""
    s = geom.arclen(pts)
    t = s / s[-1] if s[-1] > 1e-12 else np.linspace(0, 1, len(pts))
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- cards

def _card_rows(h, g, c, bvh, extra, gs, snap):
    """Rows of one line of a card: rows at `extra` fractions too, fractions measured from gs of the whole fork's
    length, and its first row replaced by `snap` (its parent's row) when it is an arm."""
    fr = _point_fractions(g, c.segments)
    if len(extra):
        fr = np.unique(np.concatenate([fr, np.clip(extra, 0, 1)]))
    pos, wr, tr, L, _yr = _sample(g, fr)
    if L < 1e-9:
        return None
    pos = core.lift(h, bvh, pos)
    gfr = gs + (1 - gs) * fr
    T, S, N = geom.frames_hint(pos, core.outward(bvh, pos))
    S2, _N2 = geom.roll(S, N, tr + c.twist * gfr)
    W = c.width * (c.taper_root + (c.taper_tip - c.taper_root) * gfr) * wr
    if snap is not None:
        pos[0], S2[0], W[0] = snap
    rows = dict(fr=fr, fr_rows=fr, gfr=gfr, pts=pos, pos=pos, S2=S2, W=W)
    rows['snap'] = lambda r: (pos[r].copy(), S2[r].copy(), float(W[r]))
    return rows


def _card_split(state, node, r, dirs):
    """Cut the card's band of width [a, b] (fractions of the root's width) into equal parts, left to right in the
    order the lines leave."""
    a, b, _os, oe = state
    n = len(dirs)
    S2 = node.rows['S2'][r]
    order = np.argsort([float(np.dot(d, S2)) for d in dirs], kind='stable')
    cuts = np.linspace(a, b, n + 1)
    out = [None] * n
    for k, i in enumerate(order):
        lo, hi = float(cuts[k]), float(cuts[k + 1])
        out[i] = (lo, hi, oe, (lo + hi) / 2)
    return out


def build_cards(h, bvh, tol=1e-6):
    pieces = []
    drawn = {g.uid for g in h.guides if len(g.points) >= 2 and core.visible(h, g)}
    gm, roots = _families(h, drawn)
    for root in roots:
        c = root.card
        vi, nv = _variant_index(h, root)
        u0, u1 = vi / nv, (vi + 1) / nv
        if c.flip:
            u0, u1 = u1, u0
        nodes = _fork_nodes(h, root, gm, drawn, lambda g, ex, gs, sn: _card_rows(h, g, c, bvh, ex, gs, sn))
        if not nodes:
            continue
        spans = _plan(nodes[0], (0.0, 1.0, 0.5, 0.5), _card_split)
        # columns across the whole card, so that every part gets whole columns
        rr = nodes[0].rows
        base = geom.card_columns(rr['pos'], rr['S2'], -0.5 * rr['W'], 0.5 * rr['W'], c.strip_ratio, c.max_strips)
        need = 1
        for _n, _r0, _r1, (a, b, _o1, _o2), _f, _t in spans:
            need = math.lcm(need, max(1, int(round(1.0 / max(b - a, 1e-6)))))
        cols0 = int(math.ceil(base / need) * need)
        Vs, Fs, UVs, P_all, vbase = [], [], [], [], 0
        for node, r0, r1, (a, b, os_, oe), from_fork, to_fork in spans:
            rows = node.rows
            sl = slice(r0, r1 + 1)
            pos, S2, W, gfr = rows['pos'][sl], rows['S2'][sl], rows['W'][sl], rows['gfr'][sl]
            o = os_ + (oe - os_) * _blend(pos)
            lo0, hi0 = (a - o) * W, (b - o) * W
            lo, hi = geom.no_fold(pos, S2, lo0, hi0)
            # rows shared with another part of the fork keep their exact edges
            if from_fork:
                lo[0], hi[0] = lo0[0], hi0[0]
            if to_fork:
                lo[-1], hi[-1] = lo0[-1], hi0[-1]
            cols = max(1, int(round((b - a) * cols0)))
            V, F, _k = geom.card_strip_edges(pos, S2, lo, hi, cols)
            us = [u0 + (u1 - u0) * (a + (b - a) * j / cols) for j in range(cols + 1)]
            UVs += [[(us[j], 1 - gfr[q]), (us[j + 1], 1 - gfr[q]), (us[j + 1], 1 - gfr[q + 1]), (us[j], 1 - gfr[q + 1])]
                    for q in range(len(pos) - 1) for j in range(cols)]
            Vs.append(V)
            Fs += [[i + vbase for i in f] for f in F]
            P_all.append(pos)
            vbase += len(V)
        if not Vs:
            continue
        V, F, UV = np.vstack(Vs), Fs, UVs
        if len(Vs) > 1:
            V, F, _t, UV = geom.weld(V, F, tol, corners=UV)
        dist = float(core.surface_distance(bvh, np.vstack(P_all)).mean())
        pieces.append((dist, V, F, UV))
        grp = core.group_by_uid(h, root.group)
        if grp is not None and grp.mirror:
            Vm, Fm, UVm = geom.mirror_piece(V, F, UV)
            pieces.append((dist, Vm, Fm, UVm))
    if h.sort_cards:
        pieces.sort(key=lambda p: p[0])
    return [(V, F, UV, 0) for _d, V, F, UV in pieces]


# ---------------------------------------------------------------- cross-sections of a forked lock

def _clip(poly, e, lo, hi, eps=1e-9):
    """The part of the polygon (n, 2) where lo <= p . e <= hi (Sutherland-Hodgman, order kept)."""
    out = [np.asarray(p, dtype=float) for p in poly]
    for side, v in ((1.0, lo), (-1.0, hi)):
        if v is None or not out:
            continue
        src, out = out, []
        dist = [side * (float(np.dot(p, e)) - v) for p in src]
        for i in range(len(src)):
            p, q = src[i], src[(i + 1) % len(src)]
            dp, dq = dist[i], dist[(i + 1) % len(src)]
            if dp >= -eps:
                out.append(p)
            if (dp > eps and dq < -eps) or (dp < -eps and dq > eps):
                t = dp / (dp - dq)
                out.append(p + (q - p) * t)
    return np.array(out) if len(out) >= 3 else None


def _refine(poly, lines, eps=1e-9):
    """The polygon with a vertex added wherever one of the cut lines crosses an edge."""
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        out.append(p)
        ts = []
        for e, v in lines:
            dp, dq = float(np.dot(p, e)) - v, float(np.dot(q, e)) - v
            if (dp > eps and dq < -eps) or (dp < -eps and dq > eps):
                ts.append(dp / (dp - dq))
        for t in sorted(ts):
            x = p + (q - p) * t
            if np.linalg.norm(x - out[-1]) > 1e-7:
                out.append(x)
    return np.array(out)


def _centroid(poly):
    x, y = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y2 - x2 * y
    a = cr.sum() / 2
    if abs(a) < 1e-12:
        return poly.mean(0)
    return np.array([((x + x2) * cr).sum(), ((y + y2) * cr).sum()]) / (6 * a)


def _profile_points(scene, key, sides=6):
    if key == 'POLYGON':
        return [(math.cos(2 * math.pi * k / sides - math.pi / 2), math.sin(2 * math.pi * k / sides - math.pi / 2))
                for k in range(sides)]
    if key in geom.PROFILES:
        return geom.PROFILES[key]
    if key.startswith('C:') and scene is not None:
        p = scene.stylist.profiles.get(key[2:])
        if p is not None and len(p.points) >= 3:
            return [tuple(q.co) for q in p.points]
    return geom.PROFILES['QUAD']


def _lock_radius(lk, fr, wr):
    """Size along the lock: root, middle and end sizes blended smoothly; a pointed tip narrows over its last part
    in a rounded curve (u * (2 - u)), the shape of a stylized lock's tip."""
    r = lk.radius * geom.three(lk.taper_root, 1.0, lk.end_scale, fr)
    if lk.tip_style == 'POINT':
        tl = max(lk.tip_length, 1e-3)
        u = np.clip((1 - fr) / tl, 0, 1)
        r = r * np.where(fr > 1 - tl, u * (2 - u), 1.0)
    return r * wr


def _chisel_depth(lk, fr):
    """Thickness along a Chisel tip: full until the tip, then flattening in a rounded curve to nothing at the end,
    so the end is one straight edge as wide as the lock."""
    if lk.tip_style != 'CHISEL':
        return None
    tl = max(lk.tip_length, 1e-3)
    u = np.clip((1 - fr) / tl, 0, 1)
    return np.where(fr > 1 - tl, u * (2 - u), 1.0)


def _tip_rows(fr, lk):
    """Add edge loops inside a pointed tip, so it narrows in a smooth curve and not in one step."""
    if lk.tip_style not in ('POINT', 'CHISEL'):
        return fr
    tl = max(lk.tip_length, 1e-3)
    extra = 1 - tl * (1 - np.linspace(0, 1, 6)[:-1] ** 1.0)
    fr = np.unique(np.concatenate([fr, extra]))
    keep = [fr[0]]
    for f in fr[1:]:
        if f - keep[-1] > 0.004:
            keep.append(f)
    keep[-1] = 1.0
    return np.array(keep)


def _tube_faces_outward(V, F, centers, k):
    """Wind the tube's faces outward, judged over all its side faces (one face alone can be degenerate)."""
    m = len(centers)
    score = 0.0
    for r in range(m - 1):
        mid = (centers[r] + centers[r + 1]) * 0.5
        for j in range(k):
            f = F[r * k + j]
            p = V[f]
            n = np.cross(p[2] - p[0], p[3] - p[1]) if len(f) == 4 else np.cross(p[1] - p[0], p[2] - p[0])
            score += float(np.dot(n, p.mean(0) - mid))
    if score < 0:
        return [list(reversed(x)) for x in F]
    return F


def _merge_rows(x, eps=1e-7):
    """Sorted, with values closer than eps to the one before dropped."""
    x = np.sort(np.asarray(x, dtype=float))
    if len(x) < 2:
        return x
    return x[np.concatenate([[True], np.diff(x) > eps])]


def build_lock(h, g, bvh, scene, tol, root=None, extra=(), gs=0.0, snap=None, rows_only=False, clear=()):
    """Mesh of a single curve with a profile: a swept lock, a curled lock or a braid.
    In a forked curve every line is built with the root's settings (`root`); `extra` are fractions along g where
    arms grow, which get a row each; gs is where g starts along the whole fork; `snap` is the parent's row an arm
    grows from, which becomes the arm's first row. With rows_only (not for braids) the rows are returned instead
    of a mesh, for building the fork as one lock. Otherwise returns (V, F, C, islands)."""
    root = root if root is not None else g
    lk = root.lock
    rng = np.random.default_rng([lk.vary_seed, root.uid & 0x7fffffff])
    r_width, r_length, r_rot = rng.random(3)
    keep = 1.0 - lk.vary_length * r_length
    dense, _u = geom.spline(core.coords(g), 12)
    fr = geom.row_fractions(dense, h.loop_step, h.deviation)
    fr = _tip_rows(fr, lk)
    rows = len(fr)
    if lk.hair_type == 'CURLY':
        rows = max(rows, int(lk.curl_turns * 10) + 1)
    if lk.braid:
        rows = max(rows, int(lk.braid_tightness * 5) + 1)
    if rows != len(fr):
        fr = _tip_rows(np.linspace(0, 1, min(rows, 600)), lk)
    for lo, hi in clear:
        # a fill runs here: its own rows replace this curve's
        x = fr * keep
        fr = fr[(x <= lo + 1e-9) | (x >= hi - 1e-9)]
    extra = np.clip(np.asarray(extra, dtype=float) / max(keep, 1e-6), 0, 1)
    if len(extra):
        fr = _merge_rows(np.concatenate([fr, extra]))
    pos, wr, tr, L, yr = _sample(g, fr * keep)
    if L < 1e-9:
        return None
    pos = core.lift(h, bvh, pos)
    gfr = gs + (1 - gs) * fr
    if snap is not None:
        pos[0] = snap[0]
        T, S, N = geom.frames_transport(pos, snap[5])
    else:
        T, S, N = geom.frames_transport(pos, core.outward(bvh, pos[:1])[0], up=np.array([0.0, 0.0, 1.0]))
    rot = lk.vary_rotation * (2 * r_rot - 1)
    rad = _lock_radius(lk, gfr, wr) * (1.0 - lk.vary_width * r_width)
    if lk.noise > 0:
        grow = np.clip(fr / 0.2, 0, 1)
        grow = grow * grow * (3 - 2 * grow)
        a = geom.noise_offsets(fr, lk.noise_scale, [lk.noise_seed, g.uid & 0x7fffffff, 1])
        b = geom.noise_offsets(fr, lk.noise_scale, [lk.noise_seed, g.uid & 0x7fffffff, 2])
        pos = pos + (S * a[:, None] + N * (0.5 * b)[:, None]) * (lk.noise * grow)[:, None]
        T, S, N = geom.frames_transport(pos, N[0])
    out_v, out_f, out_c, base = [], [], [], 0
    island = 0

    def add_tube(V, F, centers, radius, prof):
        nonlocal base, island
        k = len(prof)
        P = np.asarray(prof, dtype=float)
        ring = np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1)
        u = np.concatenate([[0.0], np.cumsum(ring)]) * float(np.median(radius))
        v = geom.lengths_along(centers)
        out_c.extend(geom.grid_corners(F, k, True, u, v, island))
        island += 1
        out_v.append(V)
        out_f.extend([[i + base for i in f] for f in F])
        base += len(V)

    if lk.braid:
        prof = geom.PROFILES['CIRCLE']
        for k in range(lk.braid_strands):
            c = geom.braid_centers(pos, S, N, lk.braid_strands, lk.braid_tightness, lk.braid_spread * lk.radius, k)
            _T2, S2, N2 = geom.frames_transport(c, N[0])
            V, F = geom.tube(c, S2, N2, rad * 0.55, prof, lk.cap_root, lk.cap_tip)
            F = _tube_faces_outward(V, F, c, len(prof))
            add_tube(V, F, c, rad * 0.55, prof)
    else:
        prof = [(x, y * lk.thickness) for x, y in _profile_points(scene, lk.profile, lk.sides)]
        c = pos
        if lk.hair_type == 'WAVY':
            c = geom.wave_centers(c, S, N, lk.wave_count, lk.wave_size, lk.wave_angle, lk.wave_start)
            T, S, N = geom.frames_transport(c, N[0])
        if lk.hair_type == 'CURLY':
            c = geom.curl_centers(pos, S, N, lk.curl_turns, lk.curl_radius, lk.curl_tighten, lk.curl_start)
            T, S, N = geom.frames_transport(c, N[0])
        S2, N2 = geom.roll(S, N, tr + rot)
        chisel = _chisel_depth(lk, gfr)
        depth = yr * (chisel if chisel is not None else 1.0)
        if snap is not None:
            c = c.copy()
            c[0], S2[0], N2[0], rad[0] = snap[1], snap[2], snap[3], snap[4]
            depth[0] = snap[6]
        if rows_only:
            thick = rad * depth
            rows = dict(fr=fr, fr_rows=fr * keep, gfr=gfr, pts=c, c=c, S2=S2, N2=N2, rad=rad, thick=thick,
                        depth=depth, chisel=chisel is not None, prof=np.array(prof, dtype=float))
            rows['snap'] = lambda r: (pos[r].copy(), c[r].copy(), S2[r].copy(), N2[r].copy(), float(rad[r]), N[r].copy(),
                                      float(depth[r]))
            return rows
        V, F = geom.tube(c, S2, N2, rad, prof, lk.cap_root and snap is None, lk.cap_tip and chisel is None, depth)
        F = _tube_faces_outward(V, F, c, len(prof))
        add_tube(V, F, c, rad, prof)
    V = np.vstack(out_v)
    V, F, _t, C = geom.weld(V, out_f, tol, corners=out_c)
    C, n = geom.flat_corners(V, F, C, island)
    return V, F, C, n + 1


def _lock_split(lines):
    def split(state, node, r, dirs):
        """Cut the cross-section across the way the lines leaving the fork part, into equal slices, one each."""
        poly, _os, oe = state
        R = node.rows
        n = len(dirs)
        if n == 1:
            return [(poly, oe, _centroid(poly))]
        S2, N2 = R['S2'][r], R['N2'][r]
        rad, th = max(float(R['rad'][r]), 1e-9), max(float(R['thick'][r]), 1e-9)
        d2 = [np.array([float(np.dot(d, S2)) / rad, float(np.dot(d, N2)) / th]) for d in dirs]
        e = d2[1] - d2[0]
        e = e / np.linalg.norm(e) if np.linalg.norm(e) > 1e-9 else np.array([1.0, 0.0])
        order = np.argsort([float(np.dot(x, e)) for x in d2], kind='stable')
        p = poly @ e
        cuts = np.linspace(p.min(), p.max(), n + 1)
        for j in range(1, n):
            lines.append((e, float(cuts[j])))
        out = [None] * n
        for k, i in enumerate(order):
            band = _clip(poly, e, None if k == 0 else cuts[k], None if k == n - 1 else cuts[k + 1])
            if band is None:
                band = poly
            out[i] = (band, oe, _centroid(band))
        return out
    return split


def _fork_rows(h, root, all_g, drawn, bvh, scene, tol, extra=None, clear=None):
    """The lines of a fork with their rows. extra: guide uid -> fractions along it that need a row (fills);
    clear: guide uid -> [(from, to)] fractions where only those rows are used."""
    extra = extra or {}
    clear = clear or {}

    def rows_fn(g, ex, gs, sn):
        ex = np.concatenate([np.asarray(ex, dtype=float), np.asarray(extra.get(g.uid, []), dtype=float)])
        return build_lock(h, g, bvh, scene, tol, root, ex, gs, sn, rows_only=True, clear=clear.get(g.uid, ()))
    return _fork_nodes(h, root, all_g, drawn, rows_fn)


def _chain(prof, e):
    """The run of cross-section corners facing direction e (profile units): at least two, in ring order."""
    k = len(prof)
    vals = np.asarray(prof, dtype=float) @ e
    top = int(np.argmax(vals))
    thr = vals.max() - 0.15 * (vals.max() - vals.min())
    run = [top]
    j = (top + 1) % k
    while j != top and vals[j] >= thr and len(run) < k - 1:
        run.append(j)
        j = (j + 1) % k
    j = (top - 1) % k
    while j not in run and vals[j] >= thr and len(run) < k - 1:
        run.insert(0, j)
        j = (j - 1) % k
    if len(run) < 2:
        run = [(top - 1) % k, top, (top + 1) % k] if k >= 3 else list(range(k))
    return run


def _fork_mesh(nodes, lk, cut=None, edges=None, island=0):
    """Tube pieces of a fork, not welded: (verts list, faces, corners, next island). cut: guide uid ->
    [(key, rows, partner line point per row)] where a fill meets this curve: the faces there that face the
    partner are left out, and the corners bordering that opening go to edges[key][row]."""
    lines = []
    prof0 = nodes[0].rows['prof']
    spans = _plan(nodes[0], (prof0, np.zeros(2), np.zeros(2)), _lock_split(lines))
    out_v, out_f, out_c, base = [], [], [], 0
    opened = []                 # corners of the openings left for fills
    for node, r0, r1, (poly, os_, oe), from_fork, to_fork in spans:
        R = node.rows
        sl = slice(r0, r1 + 1)
        c, S2, N2, rad, thick = R['c'][sl], R['S2'][sl], R['N2'][sl], R['rad'][sl], R['thick'][sl]
        depth = R['depth'][sl]
        prof = _refine(poly, lines) if lines else poly
        o = os_[None, :] + (oe - os_)[None, :] * _blend(c)[:, None]
        cen = c - S2 * (o[:, 0] * rad)[:, None] - N2 * (o[:, 1] * thick)[:, None]
        cap_root = lk.cap_root and r0 == 0 and not from_fork
        cap_tip = lk.cap_tip and not R['chisel'] and not to_fork
        V, F = geom.tube(cen, S2, N2, rad, prof, cap_root, cap_tip, depth)
        pc = _centroid(prof)
        mid = cen + S2 * (pc[0] * rad)[:, None] + N2 * (pc[1] * thick)[:, None]
        F = _tube_faces_outward(V, F, mid, len(prof))
        k = len(prof)
        ring = np.linalg.norm(np.diff(np.vstack([prof, prof[:1]]), axis=0), axis=1)
        u = np.concatenate([[0.0], np.cumsum(ring)]) * float(np.median(rad))
        C = geom.grid_corners(F, k, True, u, geom.lengths_along(mid), island)
        drop = set()
        openings = []
        for key, rows, partner in (cut or {}).get(node.g.uid, []):
            rs = sorted({int(r) for r in rows if r0 <= r <= r1})
            if not rs:
                continue
            loc = np.array(rs) - r0
            d = np.array([partner[r] for r in rs]) - mid[loc]
            e2 = np.stack([(d * S2[loc]).sum(1) / np.maximum(rad[loc], 1e-9),
                           (d * N2[loc]).sum(1) / np.maximum(rad[loc], 1e-9)], axis=1)
            e2 = e2 / np.maximum(np.linalg.norm(e2, axis=1), 1e-12)[:, None]
            e = e2.mean(0)
            e = e / np.linalg.norm(e) if np.linalg.norm(e) > 1e-9 else np.array([1.0, 0.0])
            openings.append((key, rs, loc, _chain(prof, e)))
        sides = {}
        for n, (_key, rs, _loc, chain) in enumerate(openings):
            for j in chain[:-1]:
                sides.setdefault(j, []).append(n)
        for j, ns in sides.items():
            if len(ns) < 2 or not any(len(set(openings[a][1]) & set(openings[b][1])) > 1 for a in ns for b in ns if a < b):
                continue
            # a side of the curve facing two fills stays closed, so each fill keeps its own opening
            for n in ns:
                chain = openings[n][3]
                if len(chain) > 2 and chain[0] == j:
                    chain.pop(0)
                elif len(chain) > 2 and chain[-2] == j:
                    chain.pop()
        for key, rs, loc, chain in openings:
            rings = V[:len(c) * k].reshape(len(c), k, 3)
            for r, l in zip(rs, loc):
                edges.setdefault(key, {}).setdefault((node.g.uid, r), rings[l, chain].copy())
            rset = set(rs)
            for r, l in zip(rs, loc):
                if r + 1 in rset and r + 1 <= r1:
                    for j in chain[:-1]:
                        drop.add(int(l) * k + j)
        if drop:
            opened.extend(V[i] for d in drop for i in F[d])
            keep = [i for i in range(len(F)) if i not in drop]
            F = [F[i] for i in keep]
            C = [C[i] for i in keep]
        out_c.extend(C)
        island += 1
        out_v.append(V)
        out_f.extend([[i + base for i in f] for f in F])
        base += len(V)
    if edges is not None:
        edges.setdefault('opened', []).extend(opened)
    return out_v, out_f, out_c, island


def build_fork_lock(h, root, all_g, drawn, bvh, scene, tol):
    """One lock for a curve and every arm growing from it (a single curve is a fork with no arms)."""
    nodes = _fork_rows(h, root, all_g, drawn, bvh, scene, tol)
    if not nodes:
        return None
    out_v, out_f, out_c, island = _fork_mesh(nodes, root.lock)
    if not out_v:
        return None
    V, F, _t, C = geom.weld(np.vstack(out_v), out_f, tol, corners=out_c)
    C, _n = geom.flat_corners(V, F, C, island)
    return V, F, C


def _u_frac(g, u):
    """Arc-length fraction along g of the point position u (1.0 = second point; negative = the last point)."""
    P = core.coords(g)
    n = len(P)
    u = n - 1 if u < 0 else min(float(u), n - 1)
    pts, uu = geom.spline(P, 12)
    if n == 2:
        uu = uu * 1.0
    s = geom.arclen(pts)
    return float(np.interp(u, uu, s) / max(s[-1], 1e-12))


def _fill_mesh(w, EA, EB, PA, PB, hint, island):
    """The fill between two curves: a top and a bottom surface from the opening in one curve's mesh to the
    opening in the other's, closed at both ends. EA, EB: the opening's corners per row; PA, PB: the curves' lines.
    Returns (verts, faces, corners, next island)."""
    n = len(PA)
    seg = max(1, int(w.segments))
    cols = seg + 1
    mids = (PA + PB) * 0.5
    T = geom.tangents(mids)
    up = geom.unit(np.cross(T, PB - PA))
    up[(up * hint).sum(1) < 0] *= -1
    s = np.linspace(0, 1, cols)
    bump = 4 * s * (1 - s)
    top, bot, ca_all, cb_all = [], [], [], []
    for k in range(n):
        ca, cb = np.array(EA[k]), np.array(EB[k])
        if np.dot(ca[0] - PA[k], up[k]) < np.dot(ca[-1] - PA[k], up[k]):
            ca = ca[::-1]
        if np.dot(cb[0] - PB[k], up[k]) < np.dot(cb[-1] - PB[k], up[k]):
            cb = cb[::-1]
        width = float(np.linalg.norm(cb[0] - ca[0]))
        lift = ((w.bulge * width + w.offset) * bump)[:, None] * up[k][None, :]
        for out, i in ((top, 0), (bot, -1)):
            # no bulge where the two curves already meet
            gap = float(np.linalg.norm(cb[i] - ca[i]))
            out.append(ca[i] + (cb[i] - ca[i]) * s[:, None] + (lift if gap > 1e-9 else 0.0))
        ca_all.append(ca)
        cb_all.append(cb)
    top, bot = np.array(top), np.array(bot)
    grid = [[k * cols + c, k * cols + c + 1, (k + 1) * cols + c + 1, (k + 1) * cols + c]
            for k in range(n - 1) for c in range(seg)]
    v = geom.lengths_along(mids)
    u = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(top.mean(0), axis=0), axis=1))])
    # the top faces out and the bottom in, judged over the whole surface: single rows can be pinched to nothing
    G = np.array(grid)
    row = G[:, 0] // cols

    def area(Vs):
        q = Vs.reshape(-1, 3)[G]
        return float((np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]) * (up[row] + up[row + 1])).sum())
    turn = area(top) + area(bot) < 0
    back = [list(reversed(f)) for f in grid]
    Ft, Fb = (back, grid) if turn else (grid, back)
    Ct = geom.grid_corners(Ft, cols, False, u, v, island)
    Cb = geom.grid_corners(Fb, cols, False, u, v, island + 1)
    V = [top.reshape(-1, 3), bot.reshape(-1, 3)]
    nb = n * cols
    F = Ft + [[i + nb for i in f] for f in Fb]
    C = Ct + Cb
    base = 2 * nb
    for k in (0, n - 1):
        ia = list(range(base, base + len(ca_all[k]) - 2))
        V.append(ca_all[k][1:-1].reshape(-1, 3))
        base += len(ia)
        ib = list(range(base, base + len(cb_all[k]) - 2))
        V.append(cb_all[k][1:-1].reshape(-1, 3))
        base += len(ib)
        f = ([k * cols + c for c in range(cols)] + ib + [nb + k * cols + c for c in reversed(range(cols))]
             + list(reversed(ia)))
        # the end runs along its shared edges the other way from the top surface
        if (k == 0) != turn:
            f = list(reversed(f))
        F.append(f)
        C.append(None)
    return np.vstack(V), F, C, island + 2


def fill_path(w, side):
    """One side of a fill as [(guide uid, from point, to point)]: it can run on through a split or a branch."""
    txt = w.pa if side == 0 else w.pb
    out = []
    for part in (txt or '').split(';'):
        x = part.split(',')
        if len(x) == 3:
            out.append((int(x[0]), float(x[1]), float(x[2])))
    if not out:
        out = [(w.a, w.ua0, w.ua1)] if side == 0 else [(w.b, w.ub0, w.ub1)]
    return out


def path_text(path):
    return ';'.join(f'{u},{a:g},{b:g}' for u, a, b in path)


def shift_fills(h, uid):
    """A point was added before the first point of this curve: fills stay on the points they were made between."""
    for w in h.walls:
        for s in ('a', 'b'):
            if getattr(w, s) == uid:
                for key in ('u' + s + '0', 'u' + s + '1'):
                    if getattr(w, key) >= 0:
                        setattr(w, key, getattr(w, key) + 1)
        for i, key in ((0, 'pa'), (1, 'pb')):
            if getattr(w, key):
                setattr(w, key, path_text([(u, x + (u == uid and x >= 0), y + (u == uid and y >= 0))
                                           for u, x, y in fill_path(w, i)]))


def _nearest_on(Q, P):
    """The closest place on the polyline Q for each point of P: (positions, segment + fraction along it)."""
    a, d = Q[:-1], np.diff(Q, axis=0)
    t = np.clip(((P[:, None] - a[None]) * d[None]).sum(2) / np.maximum((d * d).sum(1), 1e-18)[None], 0, 1)
    at = a[None] + d[None] * t[..., None]
    j = np.argmin(np.linalg.norm(at - P[:, None], axis=2), axis=1)
    r = np.arange(len(P))
    return at[r, j], j + t[r, j]


def snap_join(h, uid):
    """Fill between a new curve and the nearest curve of its group on each side, along the stretch where the gap
    between their meshes is smaller than a curve's width. A fill that joined those two curves is replaced."""
    gm = core.guide_map(h)
    g = gm[uid]
    if g.lock.braid or len(g.points) < 2:
        return 0
    n = 64

    def line(x):
        pts, u = geom.spline(core.coords(x), 12)
        P, (u,), L = geom.resample(pts, np.linspace(0, 1, n), (u,))
        w = np.interp(u, np.arange(len(x.points)), np.abs([p.width for p in x.points]))
        return P, u, L, w * core.root_of(h, x, gm).lock.radius
    P, u, L, r = line(g)
    if L < 1e-9:
        return 0
    T = geom.tangents(P)
    across = geom.unit(np.cross(T, core.outward(core.head_bvh(h.head), P)))
    near = {-1: [], 1: []}
    for c in h.guides:
        if c.uid == uid or c.group != g.group or len(c.points) < 2 or core.root_of(h, c, gm).lock.braid:
            continue
        Q, uq, Lq, rq = line(c)
        if Lq < 1e-9:
            continue
        at, j = _nearest_on(Q, P)
        d = at - P
        dist = np.linalg.norm(d, axis=1)
        Tq = geom.tangents(Q)[np.clip(np.round(j).astype(int), 0, n - 1)]
        width = r + np.interp(j, np.arange(n), rq)
        # side by side: close, running the same way, and not past the end of the other curve
        ok = (dist < 2 * width) & (np.abs((T * Tq).sum(1)) > 0.5) & (np.abs((d * Tq).sum(1)) < 0.15 * dist + L / n)
        side = np.where((d * across).sum(1) >= 0, 1, -1)
        for s in (-1, 1):
            hit = np.concatenate([[False], ok & (side == s), [False]]).astype(int)
            starts, ends = np.nonzero(np.diff(hit) == 1)[0], np.nonzero(np.diff(hit) == -1)[0] - 1
            if not len(starts):
                continue
            k = int(np.argmax(ends - starts))
            i0, i1 = int(starts[k]), int(ends[k])
            w = float(width[i0:i1 + 1].mean())
            if (i1 - i0) / (n - 1) * L < w:
                continue
            f = np.full(n, np.inf)
            f[i0:i1 + 1] = dist[i0:i1 + 1]
            near[s].append((c.uid, f, i0 / (n - 1), i1 / (n - 1), j[i0] / (n - 1), j[i1] / (n - 1), w, uq, Lq))
    picked = []
    for s in (-1, 1):
        if near[s]:
            D = np.array([x[1] for x in near[s]])
            best = np.argmin(D, axis=0)[np.isfinite(D.min(0))]
            picked.append(near[s][int(np.bincount(best).argmax())])
    if len(picked) == 2 and picked[0][0] == picked[1][0]:
        picked = [max(picked, key=lambda x: x[3] - x[2])]
    style = None
    if len(picked) == 2:
        pair = {core.root_of(h, gm[x[0]], gm).uid for x in picked}
        for i in reversed(range(len(h.walls))):
            w = h.walls[i]
            if len(pair) == 2 and {core.root_of(h, gm[x], gm).uid for x in (w.a, w.b) if x in gm} == pair:
                style = (w.segments, w.bulge, w.offset)
                h.walls.remove(i)

    def end(f, length, w):
        # an end that sticks out by less than a curve's width is taken in, so the ends line up
        return 0.0 if f * length < w else 1.0 if (1 - f) * length < w else f
    at_u = np.linspace(0, 1, n)
    for cu, _f, f0, f1, q0, q1, w, uq, Lq in picked:
        x = h.walls.add()
        x.a, x.b = uid, cu
        x.ua0, x.ua1 = (float(np.interp(end(f, L, w), at_u, u)) for f in (f0, f1))
        x.ub0, x.ub1 = (float(np.interp(end(f, Lq, w), at_u, uq)) for f in (q0, q1))
        if style is not None:
            x.segments, x.bulge, x.offset = style
    return len(picked)


def _side(gm, path):
    """Fractions along each guide of a fill's side, and where each piece starts along the whole side (0..1)."""
    segs = []
    for uid, u0, u1 in path:
        if uid not in gm:
            return None
        g = gm[uid]
        L = float(geom.arclen(geom.spline(core.coords(g), 12)[0])[-1])
        f0, f1 = _u_frac(g, u0), _u_frac(g, u1)
        segs.append([uid, f0, f1, abs(f1 - f0) * L])
    total = sum(x[3] for x in segs)
    if total < 1e-9:
        return None
    at = 0.0
    for x in segs:
        x.append(at / total)
        at += x[3]
        x.append(at / total)
    return segs          # uid, f0, f1, length, t0, t1


def _side_t(segs, nodes):
    """Where the rows of each piece fall along the whole side."""
    out = []
    for uid, f0, f1, L, t0, t1 in segs:
        if L <= 0 or uid not in nodes:
            continue
        fr = nodes[uid][1].rows['fr_rows']
        lo, hi = min(f0, f1), max(f0, f1)
        fr = fr[(fr > lo) & (fr < hi)]
        out.extend(t0 + (fr - f0) / (f1 - f0) * (t1 - t0))
    out.extend(x[4] for x in segs)
    return out


def _side_at(segs, t):
    """(guide uid, fraction along it) at t along the whole side."""
    for uid, f0, f1, L, t0, t1 in segs:
        if t <= t1 + 1e-9 or uid == segs[-1][0]:
            if t1 - t0 < 1e-12:
                continue
            return uid, f0 + (f1 - f0) * min(max((t - t0) / (t1 - t0), 0.0), 1.0)
    return segs[-1][0], segs[-1][2]


def _rows_on(sides, have):
    """Where the rows already set on a fill's curves fall along the fill."""
    out = []
    for sd in sides:
        for uid, f0, f1, _L, t0, t1 in sd:
            if abs(f1 - f0) < 1e-9:
                continue
            for f in have.get(uid, ()):
                x = (f - f0) / (f1 - f0)
                if -1e-9 <= x <= 1 + 1e-9:
                    out.append(t0 + min(max(x, 0.0), 1.0) * (t1 - t0))
    return out


def _fill_order(plans, natural):
    """The fills, each after one it shares a curve with where there is one, with the row distance its joined set uses."""
    left = list(plans)
    while left:
        run, used = [left.pop(0)], set()
        k = 0
        while k < len(run):
            used |= {x[0] for sd in run[k][1] for x in sd}
            for q in list(left):
                if used & {x[0] for sd in q[1] for x in sd}:
                    left = [x for x in left if x is not q]
                    run.append(q)
                    used |= {x[0] for sd in q[1] for x in sd}
            k += 1
        gap = min(max(sum(x[3] for x in sd) for sd in p[1]) / (natural(p[1]) + 1) for p in run)
        for p in run:
            yield p, max(gap, 1e-9)


def _meet(EA, EB, PA, PB, hint):
    """Where two curves' meshes overlap there is no room for a fill: their openings meet halfway instead.
    Returns pairs of opening corners that become one."""
    T = geom.tangents((PA + PB) * 0.5)
    up = geom.unit(np.cross(T, PB - PA))
    up[(up * hint).sum(1) < 0] *= -1
    pairs = []
    for k in range(len(PA)):
        d = PB[k] - PA[k]
        d = d - T[k] * np.dot(d, T[k])      # only the gap sideways counts
        gap = float(np.linalg.norm(d))
        a, b = EA[k], EB[k]
        if gap < 1e-9 or len(a) < 2 or len(b) < 2:
            continue
        if np.dot(a[0] - a[-1], up[k]) < 0:
            a = a[::-1]
        if np.dot(b[0] - b[-1], up[k]) < 0:
            b = b[::-1]
        tight = [np.dot(b[i] - a[i], d) <= 0.05 * gap * gap for i in (0, -1)]
        pairs += [(a[i], b[i]) for i, x in zip((0, -1), tight) if x]
        if all(tight) and len(a) == len(b):
            pairs += list(zip(a[1:-1], b[1:-1]))
    return pairs


def _pull_together(pairs, tol):
    """A function moving every corner in the pairs to the middle of the corners it was paired with."""
    pts = np.array(pairs, dtype=float).reshape(-1, 3)
    kd = KDTree(len(pts))
    for i, p in enumerate(pts):
        kd.insert(p, i)
    kd.balance()
    group = list(range(len(pts)))

    def find(x):
        while group[x] != x:
            x = group[x]
        return x
    for i in range(0, len(pts), 2):
        group[find(i)] = find(i + 1)
    for i, p in enumerate(pts):
        for _c, j, _d in kd.find_range(p, tol):
            group[find(i)] = find(j)
    where = {}
    for i in range(len(pts)):
        where.setdefault(find(i), []).append(pts[i])
    where = {k: np.mean(np.unique(np.round(v, 9), axis=0), axis=0) for k, v in where.items()}

    def move(V):
        V = np.array(V, dtype=float)
        for i in range(len(V)):
            _c, j, d = kd.find(V[i])
            if d is not None and d <= tol:
                V[i] = where[find(j)]
        return V
    return move


def _build_fills(h, gm, all_g, drawn, bvh, scene, tol, emit):
    """Curves joined by fills, each joined set as one mesh. Returns the uids of the curves built here."""
    roots_of = {u: core.root_of(h, gm[u], all_g).uid for u in gm}
    plans = []
    for w in h.walls:
        sides = [_side(gm, fill_path(w, 0)), _side(gm, fill_path(w, 1))]
        if sides[0] is None or sides[1] is None:
            continue
        fams = {roots_of[x[0]] for sd in sides for x in sd}
        if any(gm[f].lock.braid for f in fams):
            continue
        plans.append([w, sides, fams, None])
    if not plans:
        return set()
    fams = sorted(set().union(*[p[2] for p in plans]))

    def node_map(extra, clear=None):
        out = {}
        for f in fams:
            for nd in _fork_rows(h, gm[f], all_g, drawn, bvh, scene, tol, extra, clear) or []:
                out[nd.g.uid] = (f, nd)
        return out
    first = node_map(None)
    extra, clear, have = {}, {}, {}

    def natural(sides):
        return max(max(len(_side_t(sd, first)) - len(sd) for sd in sides), 1)
    for p, gap in _fill_order(plans, natural):
        w, sides, _f, _ = p
        # one set of rows for both curves along the fill, evenly spaced, as many as the curve with more had there,
        # plus a row wherever a split or branch leaves
        n = max(int(round(max(sum(x[3] for x in sd) for sd in sides) / gap)) - 1, 1)
        even = np.linspace(0, 1, n + 2)
        forks = [x[4] for sd in sides for x in sd[1:]]      # where a side turns into a split or branch
        for sd in sides:
            for uid, f0, f1, L, t0, t1 in sd:
                if uid not in first or abs(f1 - f0) < 1e-9:
                    continue
                for _a, fa in _arms(h, gm[uid], all_g, drawn):
                    if min(f0, f1) < fa < max(f0, f1):
                        forks.append(t0 + (fa - f0) / (f1 - f0) * (t1 - t0))
                clear.setdefault(uid, []).append((min(f0, f1), max(f0, f1)))
        for tf in forks:
            # the even row nearest a fork moves onto it, so rows stay evenly spaced
            j = int(np.argmin(np.abs(even[1:-1] - tf))) + 1 if len(even) > 2 else None
            if j is not None:
                even[j] = tf
            else:
                even = np.append(even, tf)
        # where another fill already runs along one of these curves, go on from its rows
        old = np.array(_rows_on(sides, have))
        if len(old):
            lone = np.abs(even[:, None] - old[None]).min(1) > 0.6 / (n + 1)
            even = np.concatenate([old, even[lone], forks, [0.0, 1.0]])
        T = _merge_rows(np.clip(even, 0, 1), 1e-6)
        if len(T) < 2:
            continue
        p[3] = T
        for sd in sides:
            for t in T:
                uid, f = _side_at(sd, t)
                have.setdefault(uid, []).append(f)
    # fills that share a curve need all of its rows, so their openings match
    for _ in range(len(plans) + 1):
        grew = False
        for p in plans:
            if p[3] is None:
                continue
            new = [t for t in _rows_on(p[1], have) if np.abs(p[3] - t).min() > 1e-6]
            if new:
                grew = True
                more = _merge_rows(np.concatenate([p[3], new]), 1e-6)
                for sd in p[1]:
                    for t in more:
                        if np.abs(p[3] - t).min() > 1e-6:
                            uid, f = _side_at(sd, t)
                            if np.abs(np.array(have[uid]) - f).min() > 1e-7:
                                have[uid].append(f)
                p[3] = more
        if not grew:
            break
    extra = {u: list(_merge_rows(np.array(f))) for u, f in have.items()}
    nodes = node_map(extra, clear)
    cut, edges, fill_parts = {}, {}, []
    for i, (w, sides, _f, T) in enumerate(plans):
        if T is None:
            continue
        rows = []
        for sd in sides:
            rr = []
            for t in T:
                uid, f = _side_at(sd, t)
                if uid not in nodes:
                    rr = None
                    break
                R = nodes[uid][1].rows
                rr.append((uid, int(np.argmin(np.abs(R['fr_rows'] - f)))))
            rows.append(rr)
        if rows[0] is None or rows[1] is None:
            continue
        P = [np.array([nodes[u][1].rows['c'][r] for u, r in rr]) for rr in rows]
        for side in (0, 1):
            by = {}
            for k, (u, r) in enumerate(rows[side]):
                by.setdefault(u, {})[r] = P[1 - side][k]
                if k and rows[side][k - 1][0] != u:
                    # the side turns into a split or branch here: open that line's mesh from its first row too
                    seg = next(x for x in sides[side] if x[0] == u)
                    R = nodes[u][1].rows
                    by[u][int(np.argmin(np.abs(R['fr_rows'] - seg[1])))] = P[1 - side][k - 1]
            for u, partner in by.items():
                cut.setdefault(u, []).append(((i, side), list(partner), partner))
        fill_parts.append((i, w, rows, P))
    # joined sets of curves
    parent = {f: f for f in fams}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for _i, w, rows, _P in fill_parts:
        us = [roots_of[u] for rr in rows for u, _r in rr]
        for u in us[1:]:
            parent[find(us[0])] = find(u)
    built = set()
    for comp in {find(f) for f in fams}:
        members = [f for f in fams if find(f) == comp]
        out_v, out_f, out_c, base, island = [], [], [], 0, 0
        for f in members:
            fn = [nd for _u, (ff, nd) in nodes.items() if ff == f]
            fn.sort(key=lambda nd: 0 if nd.g.uid == f else 1)
            if not gm[f].lock.use_profile:
                for nd in fn:
                    for key, rows, _p in cut.get(nd.g.uid, []):
                        for r in rows:
                            edges.setdefault(key, {})[(nd.g.uid, r)] = nd.rows['c'][r][None, :].copy()
                continue
            vs, fs, cs, island = _fork_mesh(fn, gm[f].lock, cut, edges, island)
            for V in vs:
                out_v.append(V)
            out_f.extend([[i + base for i in x] for x in fs])
            out_c.extend(cs)
            base += sum(len(V) for V in vs)
        joins, pairs = [], []
        for i, w, rows, P in fill_parts:
            if find(roots_of[rows[0][0][0]]) != comp or (i, 0) not in edges or (i, 1) not in edges:
                continue
            EA = [edges[(i, 0)].get(x) for x in rows[0]]
            EB = [edges[(i, 1)].get(x) for x in rows[1]]
            if any(e is None for e in EA + EB):
                continue
            NA = np.array([nodes[u][1].rows['N2'][r] for u, r in rows[0]])
            NB = np.array([nodes[u][1].rows['N2'][r] for u, r in rows[1]])
            joins.append((w, EA, EB, P, NA + NB))
            pairs += _meet(EA, EB, P[0], P[1], NA + NB)
        opened = np.array(edges.get('opened', []), dtype=float).reshape(-1, 3)
        if pairs:
            move = _pull_together(pairs, tol)
            out_v = [move(V) for V in out_v]
            joins = [(w, [move(e) for e in EA], [move(e) for e in EB], P, N) for w, EA, EB, P, N in joins]
            opened = np.vstack([opened, move(opened)])
        for w, EA, EB, P, N in joins:
            V, F, C, island = _fill_mesh(w, EA, EB, P[0], P[1], N, island)
            out_v.append(V)
            out_f.extend([[j + base for j in x] for x in F])
            out_c.extend(C)
            base += len(V)
        built.update(members)
        if not out_v:
            continue
        V, F, _t, C = geom.weld(np.vstack(out_v), out_f, tol, corners=out_c)
        # where a curve's mesh divides inside a fill, the opening and the fill can leave small gaps: close them
        near = {tuple(x) for x in np.round(opened / max(tol, 1e-12)).astype(np.int64)}
        q = np.round(V / max(tol, 1e-12)).astype(np.int64)
        count = {}
        for f in F:
            for i in range(len(f)):
                e = frozenset((f[i], f[(i + 1) % len(f)]))
                count[e] = count.get(e, 0) + 1
        for loop in geom.boundary_loops(F):
            ring = [frozenset((loop[i], loop[(i + 1) % len(loop)])) for i in range(len(loop))]
            if all(count.get(e, 0) == 1 for e in ring) and any(tuple(q[i]) in near for i in loop):
                F.append(list(reversed(loop)))
                C.append(None)
        used = sorted({i for f in F for i in f})
        if len(used) < len(V):
            remap = np.full(len(V), -1)
            remap[used] = np.arange(len(used))
            V = V[used]
            F = [[int(remap[i]) for i in f] for f in F]
        C, _n = geom.flat_corners(V, F, C, island)
        if F:
            emit(V, F, C, gm[members[0]], members)
    return built


def build_curves(h, bvh, scene, tol, keys=None):
    """keys, if given, gets the root curves each returned piece was made from."""
    gm = {g.uid: g for g in h.guides if len(g.points) >= 2 and core.visible(h, g)}
    group_index = {grp.uid: i for i, grp in enumerate(h.groups)}
    pieces = []

    def emit(V, F, C, guide, members=None):
        if keys is not None:
            keys.append(sorted(members or [guide.uid]))
        grp = core.group_by_uid(h, guide.group)
        if grp is not None and grp.mirror:
            Vm, Fm, Cm = geom.mirror_piece(V, F, C)
            top = 1 + max((c[2] for f in C for c in f), default=0)
            Cm = [[(x, y, i + top) for x, y, i in f] for f in Cm]
            V, F, _t, C = geom.weld(np.vstack([V, Vm]), F + [[i + len(V) for i in f] for f in Fm], tol, corners=C + Cm)
        pieces.append((V, F, C, group_index.get(guide.group, 0)))

    drawn = set(gm)
    all_g, roots = _families(h, drawn)
    filled = _build_fills(h, gm, all_g, drawn, bvh, scene, tol, emit)
    for root in roots:
        if not root.lock.use_profile or root.uid in filled:
            continue
        if root.lock.braid:
            # a braid is not divided at a fork: each line of it is its own braid
            for x in [root] + [x for x in h.guides if x.uid in drawn and x.uid != root.uid
                               and core.root_of(h, x, all_g).uid == root.uid]:
                res = build_lock(h, x, bvh, scene, tol, root)
                if res is not None and res[1]:
                    emit(res[0], res[1], res[2], root)
            continue
        res = build_fork_lock(h, root, all_g, drawn, bvh, scene, tol)
        if res is not None and res[1]:
            emit(res[0], res[1], res[2], root)
    return pieces


def pack_curve_uvs(pieces):
    """Turn curve-hair corner data (real distances and an island number per corner) into one UV layout in 0..1:
    every island of every piece packed into one square at the same scale."""
    keys, pts = [], []
    for pi, (_V, F, C, _mi) in enumerate(pieces):
        by = {}
        for f in C:
            for x, y, isl in f:
                by.setdefault(isl, []).append((x, y))
        for isl, xy in by.items():
            keys.append((pi, isl))
            pts.append(np.array(xy, dtype=float))
    placed = dict(zip(keys, geom.pack_islands(pts))) if pts else {}
    out = []
    for pi, (V, F, C, mi) in enumerate(pieces):
        used = {}
        UV = []
        for f in C:
            row = []
            for x, y, isl in f:
                n = used.get(isl, 0)
                used[isl] = n + 1
                row.append(tuple(placed[(pi, isl)][n]))
            UV.append(row)
        out.append((V, F, UV, mi))
    return out


def curve_pieces_with_uv(ob):
    return pack_curve_uvs(pieces_for(ob))


def assemble(pieces, with_uv):
    if not pieces:
        return np.zeros((0, 3)), [], [], []
    Vs, Fs, UVs, MI, base = [], [], [], [], 0
    for V, F, UV, mi in pieces:
        Vs.append(V)
        Fs += [[i + base for i in f] for f in F]
        MI += [mi] * len(F)
        if with_uv:
            for uv in UV:
                UVs += uv
        base += len(V)
    return np.vstack(Vs), Fs, UVs, MI


def write_mesh(me, V, F, UVs, MI, smooth, sharp_angle=None):
    me.clear_geometry()
    if len(V) and F:
        me.from_pydata(V.tolist(), [], F)
        if UVs:
            layer = me.uv_layers.new(name='UVMap') if not me.uv_layers else me.uv_layers[0]
            layer.data.foreach_set('uv', np.asarray(UVs, dtype=np.float32).ravel())
        else:
            while me.uv_layers:
                me.uv_layers.remove(me.uv_layers[0])
        me.polygons.foreach_set('material_index', np.asarray(MI, dtype=np.int32))
        me.polygons.foreach_set('use_smooth', np.full(len(F), bool(smooth)))
        if smooth and sharp_angle is not None:
            me.set_sharp_from_angle(angle=sharp_angle)
    me.update()


def pieces_for(ob, keys=None):
    h = ob.stylist
    bvh = core.head_bvh(h.head)
    tol = core.head_size(h.head) * 1e-5
    if h.mode == 'CARDS':
        return build_cards(h, bvh, tol)
    return build_curves(h, bvh, bpy.context.scene, tol, keys)


def sharp_angle_of(h):
    return h.sharp_angle if (h.mode == 'CURVES' and h.smooth and h.sharp) else None


def rebuild(ob, with_uv=False, replace=(), ask_all=False):
    """Rebuild the hair object's mesh from its guides. Curve hair gets UVs only when `with_uv` (the Generate UVs
    button); any other rebuild clears them, as an edit would leave them out of date. Curve hair the user edited in
    Edit Mode is kept (keep.py), except the pieces in `replace`; ask_all asks about every edited piece."""
    global revision
    h = ob.stylist
    if ob.mode in {'EDIT', 'SCULPT'}:
        # the mesh is being edited right now: rebuild once that is done
        from . import props
        props.rebuild_later(ob)
        return
    if h.mode == 'CURVES':
        keys = []
        pieces = pieces_for(ob, keys) if h.show_mesh else []
        some = keep.write(ob, pieces, keys, with_uv, replace, ask_all)
        if h.has_uv != bool(with_uv and some):
            h.has_uv = bool(with_uv and some)
        tris = len(ob.data.loops) - 2 * len(ob.data.polygons)
    else:
        pieces = pieces_for(ob) if h.show_mesh else []
        V, F, UVs, MI = assemble(pieces, True)
        materials.ensure(ob)    # before the polygons: changing the slots resets every polygon's material
        write_mesh(ob.data, V, F, UVs, MI, True, None)
        tris = geom.tri_count(F)
    if h.tri_count != tris:
        h.tri_count = tris
    revision += 1


def rebuild_all():
    for ob in bpy.data.objects:
        if ob.type == 'MESH' and ob.stylist.is_hair:
            try:
                rebuild(ob)
            except Exception:
                import traceback
                traceback.print_exc()
