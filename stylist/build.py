# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn a hair's guides into its mesh. Called after every edit; the result is ordinary polygons."""
import math

import bpy
import numpy as np

from . import core, geom, materials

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
    pos, (wr, tr), L = geom.resample(pts, fr, (wd, td))
    return pos, wr, tr, L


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
    return ((g.uid * 2654435761) >> 7) % nv, nv


def build_cards(h, bvh):
    pieces = []
    for g in h.guides:
        if len(g.points) < 2 or not core.visible(h, g):
            continue
        c = g.card
        fr = _point_fractions(g, c.segments)
        pos, wr, tr, L = _sample(g, fr)
        if L < 1e-9:
            continue
        pos = core.lift(h, bvh, pos)
        T, S, N = geom.frames_hint(pos, core.outward(bvh, pos))
        S2, _N2 = geom.roll(S, N, tr + c.twist * fr)
        width = c.width * (c.taper_root + (c.taper_tip - c.taper_root) * fr) * wr
        lo, hi = geom.no_fold(pos, S2, -0.5 * width, 0.5 * width)
        cols = geom.card_columns(pos, S2, lo, hi, c.strip_ratio, c.max_strips)
        V, F, _k = geom.card_strip_edges(pos, S2, lo, hi, cols)
        vi, nv = _variant_index(h, g)
        u0, u1 = vi / nv, (vi + 1) / nv
        if c.flip:
            u0, u1 = u1, u0
        us = [u0 + (u1 - u0) * j / cols for j in range(cols + 1)]
        UV = [[(us[j], 1 - fr[r]), (us[j + 1], 1 - fr[r]), (us[j + 1], 1 - fr[r + 1]), (us[j], 1 - fr[r + 1])]
              for r in range(len(fr) - 1) for j in range(cols)]
        dist = float(core.surface_distance(bvh, pos).mean())
        pieces.append((dist, V, F, UV))
        grp = core.group_by_uid(h, g.group)
        if grp is not None and grp.mirror:
            Vm, Fm, UVm = geom.mirror_piece(V, F, UV)
            pieces.append((dist, Vm, Fm, UVm))
    if h.sort_cards:
        pieces.sort(key=lambda p: p[0])
    return [(V, F, UV, 0) for _d, V, F, UV in pieces]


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


def _radial(head, p):
    """Away from the head's vertical axis at p: the side a lock lying on the head faces."""
    if head is None:
        c = np.zeros(3)
    else:
        bb = np.array([tuple(v) for v in head.bound_box])
        c = (bb.min(0) + bb.max(0)) * 0.5
    d = np.array(p, dtype=float) - c
    d[2] = 0.0
    if np.linalg.norm(d) < 1e-9:
        return np.array([0.0, -1.0, 0.0])
    return d / np.linalg.norm(d)


def _tube_faces_outward(V, F, centers, k):
    r = max(0, (len(centers) - 1) // 2 - 1)
    f = F[r * k]
    ref = V[f].mean(0) - (centers[r] + centers[r + 1]) * 0.5
    if float(np.dot(geom.face_normal(V, f), ref)) < 0:
        return [list(reversed(x)) for x in F]
    return F


def build_lock(h, g, bvh, scene, tol):
    """Mesh of a single curve with a profile: a swept lock, a curled lock or a braid."""
    lk = g.lock
    rng = np.random.default_rng([lk.vary_seed, g.uid & 0x7fffffff])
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
    pos, wr, tr, L = _sample(g, fr * keep)
    if L < 1e-9:
        return None
    pos = core.lift(h, bvh, pos)
    n0 = _radial(h.head, pos[0])
    T, S, N = geom.frames_transport(pos, n0, up=np.array([0.0, 0.0, 1.0]))
    rot = geom.three(lk.rot_root, lk.rot_mid, lk.rot_end, fr) + lk.twist * fr + lk.vary_rotation * (2 * r_rot - 1)
    rad = _lock_radius(lk, fr, wr) * (1.0 - lk.vary_width * r_width)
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
        depth = _chisel_depth(lk, fr)
        V, F = geom.tube(c, S2, N2, rad, prof, lk.cap_root, lk.cap_tip and depth is None, depth)
        F = _tube_faces_outward(V, F, c, len(prof))
        add_tube(V, F, c, rad, prof)
    V = np.vstack(out_v)
    V, F, _t, C = geom.weld(V, out_f, tol, corners=out_c)
    C, _n = geom.flat_corners(V, F, C, island)
    return V, F, C


def build_curves(h, bvh, scene, tol):
    gm = {g.uid: g for g in h.guides if len(g.points) >= 2 and core.visible(h, g)}
    group_index = {grp.uid: i for i, grp in enumerate(h.groups)}
    pieces = []

    def emit(V, F, C, guide):
        grp = core.group_by_uid(h, guide.group)
        if grp is not None and grp.mirror:
            Vm, Fm, Cm = geom.mirror_piece(V, F, C)
            top = 1 + max((c[2] for f in C for c in f), default=0)
            Cm = [[(x, y, i + top) for x, y, i in f] for f in Cm]
            V, F, _t, C = geom.weld(np.vstack([V, Vm]), F + [[i + len(V) for i in f] for f in Fm], tol, corners=C + Cm)
        pieces.append((V, F, C, group_index.get(guide.group, 0)))

    # locks made of walls: every set of curves joined by walls shares its edge loops
    walls = [w for w in h.walls if w.a in gm and w.b in gm and w.a != w.b]
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for w in walls:
        parent[find(w.a)] = find(w.b)
    comps = {}
    for w in walls:
        comps.setdefault(find(w.a), []).append(w)
    for ws in comps.values():
        uids = []
        for w in ws:
            for u in (w.a, w.b):
                if u not in uids:
                    uids.append(u)
        dense = {u: geom.spline(core.coords(gm[u]), 12)[0] for u in uids}
        even = np.linspace(0, 1, 33)
        mean = np.mean([geom.resample(dense[u], even)[0] for u in uids], axis=0)
        fr = geom.row_fractions(mean, h.loop_step, h.deviation)
        rows = {u: core.lift(h, bvh, geom.resample(dense[u], fr)[0]) for u in uids}
        center = np.mean([rows[u] for u in uids], axis=0)
        m = len(fr)
        out_v, out_f, out_t, out_c, base = [], [], [], [], 0
        along = geom.lengths_along(np.mean([rows[u] for u in uids], axis=0))
        across = 0.0
        for w in ws:
            A, B = rows[w.a], rows[w.b]
            mid = (A + B) * 0.5
            ref = mid - center
            if len(uids) < 3 or float(np.linalg.norm(ref, axis=1).mean()) < 1e-6:
                ref = core.outward(bvh, mid)
            nrm = geom.unit(np.cross(geom.tangents(mid), B - A))
            if float((nrm * ref).sum()) < 0:
                nrm = -nrm
            V, F, k = geom.wall_grid(A, B, nrm, w.segments, w.bulge, w.offset)
            r = (m - 1) // 2
            f = F[min(r, m - 2) * w.segments]
            if float(np.dot(geom.face_normal(V, f), nrm[r])) < 0:
                F = [list(reversed(x)) for x in F]
            tags = np.full(len(V), -1)
            tags[:k] = 0
            tags[-k:] = 1
            G = V.reshape(m, k, 3)
            step = np.linalg.norm(np.diff(G, axis=1), axis=2).mean(0)
            u = across + np.concatenate([[0.0], np.cumsum(step)])
            across = float(u[-1])
            out_c.extend(geom.grid_corners(F, k, False, u, along, 0))
            out_v.append(V)
            out_t.append(tags)
            out_f += [[i + base for i in f] for f in F]
            base += len(V)
        V, F, tags, C = geom.weld(np.vstack(out_v), out_f, tol, np.concatenate(out_t), corners=out_c)
        want = ([0] if h.cap_roots else []) + ([1] if h.cap_tips else [])
        if want and F:
            n0 = len(F)
            V, F, tags = geom.cap_loops(V, F, tags, want)
            C = C + [None] * (len(F) - n0)
        C, _n = geom.flat_corners(V, F, C, 0)
        if F:
            emit(V, F, C, gm[ws[0].a])

    for g in gm.values():
        if g.lock.use_profile:
            res = build_lock(h, g, bvh, scene, tol)
            if res is not None and res[1]:
                emit(res[0], res[1], res[2], g)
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


def pieces_for(ob):
    h = ob.stylist
    bvh = core.head_bvh(h.head)
    tol = core.head_size(h.head) * 1e-5
    if h.mode == 'CARDS':
        return build_cards(h, bvh)
    return build_curves(h, bvh, bpy.context.scene, tol)


def sharp_angle_of(h):
    return h.sharp_angle if (h.mode == 'CURVES' and h.smooth and h.sharp) else None


def rebuild(ob, with_uv=False):
    """Rebuild the hair object's mesh from its guides. Curve hair gets UVs only when `with_uv` (the Generate UVs
    button); any other rebuild clears them, as an edit would leave them out of date."""
    global revision
    h = ob.stylist
    pieces = pieces_for(ob) if h.show_mesh else []
    uv = h.mode == 'CARDS'
    if h.mode == 'CURVES':
        uv = bool(with_uv and pieces)
        if uv:
            pieces = pack_curve_uvs(pieces)
        if h.has_uv != uv:
            h.has_uv = uv
    V, F, UVs, MI = assemble(pieces, uv)
    materials.ensure(ob)        # before the polygons: changing the slots resets every polygon's material
    write_mesh(ob.data, V, F, UVs, MI, h.smooth if h.mode == 'CURVES' else True, sharp_angle_of(h))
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
