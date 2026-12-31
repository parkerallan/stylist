# SPDX-License-Identifier: GPL-3.0-or-later
"""Keeps what the user did to the mesh of curve hair in Edit Mode.

Every rebuild notes, on the mesh, which hair curves each vertex came from and where it was put. The next rebuild
compares: a piece of mesh that was changed since is not built again. It bends along with its curves instead. When a
change needs a new mesh (another shape, more points, a new fill), the user is asked before the edits are replaced.

The notes are attributes of the mesh and text on the object, so undo and saving carry them along."""
import json
import time
import zlib

import bmesh
import bpy
import numpy as np

from . import core, geom

PIECE = '.stylist_piece'    # per vertex: the piece it belongs to, 0 for none
REST = '.stylist_rest'      # per vertex: where the last rebuild put it
BASE = '.stylist_base'      # per vertex of an edited piece: where it was when the edit was found
CORNER = '.stylist_uv'      # per corner: distance around, distance along, island + 1, for Generate UVs

waiting = {}                # object name -> {'t': when, 'pids': pieces whose edits would be replaced}
_binds = {}


# ---------------------------------------------------------------- the curves as plain data

def _names(cls):
    return [p.identifier for p in cls.bl_rna.properties if p.identifier not in {'rna_type', 'name'} and not p.is_readonly
            and p.type in {'BOOLEAN', 'INT', 'FLOAT', 'ENUM', 'STRING'}]


def _floats(g, name):
    a = np.empty(len(g.points))
    g.points.foreach_get(name, a)
    return a.tolist()


def snapshot(h):
    from . import props
    lock, wall = _names(props.StylistLockSettings), _names(props.StylistWall)
    guides = []
    for g in h.guides:
        lk = g.lock
        guides.append({'uid': g.uid, 'group': g.group, 'parent': g.parent, 'co': core.coords(g).ravel().tolist(),
                       'width': _floats(g, 'width'), 'scale_y': _floats(g, 'scale_y'), 'tilt': _floats(g, 'tilt'),
                       'lock': {n: getattr(lk, n) for n in lock}})
    return {'guides': guides, 'walls': [{n: getattr(w, n) for n in wall} for w in h.walls],
            'groups': [{'uid': x.uid, 'name': x.name, 'mirror': x.mirror, 'color': list(x.color)} for x in h.groups]}


def restore(h, snap):
    """Put the hair curves back as they were in the snapshot."""
    have = {x.uid: x for x in h.groups}
    for s in snap['groups']:
        x = have.get(s['uid'])
        if x is None:
            x = h.groups.add()
            x.uid, x.name, x.color = s['uid'], s['name'], s['color']
        x.mirror = s['mirror']
    picked = {g.uid: [bool(p.select) for p in g.points] for g in h.guides}
    h.guides.clear()
    for s in snap['guides']:
        g = h.guides.add()
        g.uid, g.group, g.parent = s['uid'], s['group'], s['parent']
        core.set_coords(g, np.array(s['co']).reshape(-1, 3))
        for name in ('width', 'scale_y', 'tilt'):
            g.points.foreach_set(name, s[name])
        was = picked.get(s['uid'], [])
        g.points.foreach_set('select', was if len(was) == len(g.points) else [any(was)] * len(g.points))
        for n, v in s['lock'].items():
            setattr(g.lock, n, v)
    h.walls.clear()
    for s in snap['walls']:
        w = h.walls.add()
        for n, v in s.items():
            setattr(w, n, v)


def _family(snap, members):
    """The snapshot's guides that make up these curves, with their splits and branches."""
    gm = {g['uid']: g for g in snap['guides']}
    out = []
    for g in snap['guides']:
        u, seen = g['uid'], set()
        while u in gm and u not in seen:
            if u in members:
                out.append(g)
                break
            seen.add(u)
            u = gm[u]['parent']
    return out


def _shape(snap, members):
    """Everything about these curves that the mesh cannot simply bend along with."""
    fam = _family(snap, members)
    uids = {g['uid'] for g in fam}
    mirror = {x['uid']: x['mirror'] for x in snap['groups']}
    walls = sorted(json.dumps({k: v for k, v in w.items() if k != 'select'}, sort_keys=True)
                   for w in snap['walls'] if w['a'] in uids or w['b'] in uids)
    lines = [[g['uid'], g['parent'], len(g['width']), g['lock'], bool(mirror.get(g['group']))]
             for g in sorted(fam, key=lambda g: g['uid'])]
    return zlib.crc32(json.dumps([lines, walls], sort_keys=True).encode())


def _reversed(old, new, members):
    before = {g['uid']: g['co'] for g in _family(old, members)}
    for g in _family(new, members):
        a, b = np.array(before.get(g['uid'], [])).reshape(-1, 3), np.array(g['co']).reshape(-1, 3)
        if len(a) == len(b) and not np.array_equal(a, b) and np.array_equal(a[::-1], b):
            return True
    return False


# ---------------------------------------------------------------- bending a mesh along with its curves

def _frames(h, bvh, fam):
    """uid -> (centre, matrix) in small steps along each curve. The matrix columns are across, away from the head
    and along; the first two are as long as the curve's width and thickness there."""
    out = {}
    todo = list(fam)
    while todo:
        ready = [g for g in todo if g['parent'] in out] or [g for g in todo if g['parent'] not in {x['uid'] for x in todo}] or todo
        for g in ready:
            todo.remove(g)
            P = np.array(g['co']).reshape(-1, 3)
            if len(P) < 2:
                continue
            pts, u = geom.spline(P, 12)
            pts = core.lift(h, bvh, pts)
            up = out.get(g['parent'])
            if up is not None:
                n = up[2][int(np.argmin(np.linalg.norm(up[0] - pts[0], axis=1)))]
            else:
                n = core.outward(bvh, pts[:1])[0]
            T, S, N = geom.frames_transport(pts, n, up=np.array([0.0, 0.0, 1.0]))
            at = np.arange(len(P))
            S2, N2 = geom.roll(S, N, np.interp(u, at, g['tilt']))
            w = np.interp(u, at, g['width'])
            out[g['uid']] = (pts, np.stack([S2, N2, T], axis=2), N, w, w * np.interp(u, at, g['scale_y']))
    return out


def _bind(X, frames):
    """Tie each vertex to the (up to three) curves nearest it."""
    D, I, F = [], [], []
    for pts, _M, _N, _w, _t in frames.values():
        a, d = pts[:-1], np.diff(pts, axis=0)
        dd = np.maximum((d * d).sum(1), 1e-18)
        f = np.clip(((X[:, None] - a[None]) * d[None]).sum(2) / dd, 0, 1)
        dist = np.linalg.norm(a[None] + d[None] * f[:, :, None] - X[:, None], axis=2)
        i = dist.argmin(1)
        r = np.arange(len(X))
        D.append(dist[r, i])
        I.append(i)
        F.append(f[r, i])
    D = np.array(D)
    W = 1.0 / np.maximum(D, max(float(D.max()), 1e-9) * 1e-4) ** 8
    if len(D) > 3:
        W[np.argsort(D, axis=0)[3:], np.arange(D.shape[1])] = 0.0
    return D.min(0), np.array(I), np.array(F), W / W.sum(0)


def _bend(X, bind, old, new):
    _d, I, F, W = bind
    out = np.zeros_like(X)
    for k, uid in enumerate(old):
        i, f = I[k], F[k][:, None]

        def at(fr, scale):
            pts, M, _N, _w, _t = fr
            c = pts[i] * (1 - f) + pts[i + 1] * f
            m = M[i] * (1 - f[:, :, None]) + M[i + 1] * f[:, :, None]
            return c, m, [s[i] * (1 - f[:, 0]) + s[i + 1] * f[:, 0] for s in scale]
        c0, m0, s0 = at(old[uid], old[uid][3:5])
        c1, m1, s1 = at(new[uid], new[uid][3:5])
        loc = np.linalg.solve(m0, (X - c0)[:, :, None])[:, :, 0]
        for j in (0, 1):
            loc[:, j] *= np.where(np.abs(s0[j]) > 1e-4, s1[j] / np.where(np.abs(s0[j]) > 1e-4, s0[j], 1), 1)
        out += W[k][:, None] * (c1 + (m1 @ loc[:, :, None])[:, :, 0])
    return out


def _follow(h, bvh, key, X, ref, now, mirror, tol):
    """Where the vertices X, edited while the curves were as in `ref`, go when the curves are as in `now`."""
    same = ('co', 'width', 'scale_y', 'tilt')
    if not len(X) or [[g[n] for n in same] for g in ref] == [[g[n] for n in same] for g in now]:
        return X
    old, new = _frames(h, bvh, ref), _frames(h, bvh, now)
    if not old or set(old) != set(new):
        return X
    flip = np.array([-1.0, 1.0, 1.0])
    sig = (zlib.crc32(X.tobytes()), zlib.crc32(json.dumps(ref).encode()), mirror)
    hit = _binds.get(key)
    if hit is None or hit[0] != sig:
        bind = _bind(X, old)
        side = np.zeros(len(X), dtype=bool)
        if mirror:
            other = _bind(X * flip, old)
            side = other[0] < bind[0] - tol
            bind = tuple(np.where(side, b, a) for a, b in zip(bind, other))
        _binds[key] = hit = (sig, bind, side)
    _s, bind, side = hit
    Y = X.copy()
    Y[side] *= flip
    Y = _bend(Y, bind, old, new)
    Y[side] *= flip
    if mirror:
        Y[np.abs(X[:, 0]) <= tol, 0] = 0.0      # the seam of a mirrored curve stays in the middle
    return Y


# ---------------------------------------------------------------- the notes on the mesh

def _get(me, name, width, dtype=np.float32):
    a = me.attributes.get(name)
    if a is None:
        return None
    out = np.zeros(len(a.data) * width, dtype=dtype)
    a.data.foreach_get('value' if width == 1 else 'vector', out)
    return out if width == 1 else out.reshape(-1, width)


def _set(me, name, values):
    values = np.asarray(values)
    kind, domain = {PIECE: ('INT', 'POINT'), CORNER: ('FLOAT_VECTOR', 'CORNER')}.get(name, ('FLOAT_VECTOR', 'POINT'))
    a = me.attributes.get(name) or me.attributes.new(name, kind, domain)
    if len(values):
        a.data.foreach_set('value' if kind == 'INT' else 'vector', values.astype(np.int32 if kind == 'INT' else np.float32).ravel())


def _co(me):
    a = np.zeros(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get('co', a)
    return a.reshape(-1, 3)


def _ints(coll, name, width=1):
    a = np.zeros(len(coll) * width, dtype=np.int32)
    coll.foreach_get(name, a)
    return a if width == 1 else a.reshape(-1, width)


def _measure(me, pid):
    """piece -> how its vertices, edges and faces are connected, to notice when that changes."""
    lv, start = _ints(me.loops, 'vertex_index'), _ints(me.polygons, 'loop_start')
    total = _ints(me.polygons, 'loop_total')
    ev = _ints(me.edges, 'vertices', 2)
    lp = np.repeat(pid[lv[start]], total) if len(start) else np.zeros(0, dtype=np.int32)
    order = np.argsort(np.repeat(start, total) + np.concatenate([np.arange(t) for t in total])) if len(start) else lp
    lp = lp[order] if len(start) else lp
    out = {}
    for p in np.unique(pid):
        mine = pid == p
        local = np.cumsum(mine) - 1
        crc = zlib.crc32(local[lv[lp == p]].astype(np.int32).tobytes())
        crc = zlib.crc32(total[pid[lv[start]] == p].tobytes(), crc) if len(start) else crc
        out[int(p)] = [int(mine.sum()), int((pid[ev[:, 0]] == p).sum()), crc]
    return out


def _load(h):
    try:
        st = json.loads(h.mesh_notes) if h.mesh_notes else None
    except ValueError:
        return None
    if st:
        st['pieces'] = {int(k): v for k, v in st['pieces'].items()}
    return st


def _find_edits(me, st, size):
    """Mark the pieces changed since the last rebuild as edited. Returns the piece of every vertex."""
    pieces = st['pieces']
    shown = {p: r for p, r in pieces.items() if not r.get('hidden')}
    co = _co(me)
    pid, rest = _get(me, PIECE, 1, np.int32), _get(me, REST, 3)
    if pid is None or len(pid) != len(co):
        pid = np.zeros(len(co), dtype=np.int32)
    if rest is None or len(rest) != len(co):
        rest = np.full_like(co, 1e9)
    if not shown:
        return pid
    changed = set()
    new = ~np.isin(pid, list(shown))
    if new.any():
        # vertices the user added on their own: they go with the nearest curve
        best = np.full(int(new.sum()), 1e18)
        to = np.zeros(len(best), dtype=np.int32)
        for p, r in shown.items():
            for g in _family(st['snap'], r['m']):
                P = np.array(g['co']).reshape(-1, 3)
                if len(P) < 2:
                    continue
                pts, _u = geom.spline(P, 12)
                d = np.linalg.norm(co[new][:, None] - pts[None], axis=2).min(1)
                to[d < best] = p
                best = np.minimum(d, best)
        pid[new] = to
        changed |= {int(p) for p in np.unique(to)}
    # pieces the user joined together are one piece from here on
    ev = _ints(me.edges, 'vertices', 2)
    into = {p: p for p in shown}

    def find(p):
        while into[p] != p:
            p = into[p]
        return p
    if len(ev):
        for a, b in np.unique(np.sort(pid[ev], axis=1), axis=0):
            a, b = find(int(a)), find(int(b))
            if a != b:
                into[max(a, b)] = min(a, b)
                changed.add(min(a, b))
    for p in list(shown):
        q = find(p)
        if q != p:
            shown[q]['m'] = sorted(set(shown[q]['m']) | set(shown[p]['m']))
            pid[pid == p] = q
            changed.discard(p)
            changed.add(q)
            del shown[p], pieces[p]
    now = _measure(me, pid)
    moved = pid[np.abs(co - rest).max(1) > size * 1e-6] if len(co) else pid
    changed |= {int(p) for p in np.unique(moved)}
    changed |= {p for p, r in shown.items() if now.get(p, [0, 0, 0]) != r['made']}
    base = _get(me, BASE, 3)
    base = co.copy() if base is None or len(base) != len(co) else base
    for p in changed:
        r = pieces[p]
        r['kept'] = True
        r['ref'] = _family(st['snap'], r['m'])
        r['shape'] = _shape(st['snap'], r['m'])
        base[pid == p] = co[pid == p]
    _set(me, PIECE, pid)
    _set(me, BASE, base)
    return pid


def _part(me, pids, out, more=None):
    """Write to `out` only the given pieces of `me`, followed by everything in the mesh `more`."""
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        lay = bm.verts.layers.int.get(PIECE)
        gone = [v for v in bm.verts if lay is None or v[lay] not in pids]
        if gone:
            bmesh.ops.delete(bm, geom=gone, context='VERTS')
        if more is not None:
            bm.from_mesh(more)
        bm.to_mesh(out)
    finally:
        bm.free()


def _corners(me, pid, p):
    """The faces of a piece as (loop indices, corner data), for unwrapping. A face without data of its own, such as
    one the user added, is laid out flat by itself."""
    data, co = _get(me, CORNER, 3), _co(me).astype(float)
    loops, out, own = [], [], 1 << 20
    for f in me.polygons:
        if pid[f.vertices[0]] != p:
            continue
        li = list(f.loop_indices)
        c = data[li].astype(float) if data is not None else np.zeros((len(li), 3))
        isl = np.round(c[:, 2])
        x, y = c[:, 0], c[:, 1]
        area = abs(float((x * np.roll(y, -1) - y * np.roll(x, -1)).sum())) / 2
        if isl.min() != isl.max() or isl[0] < 1 or area < 1e-4 * f.area:
            X = co[list(f.vertices)]
            e = geom.unit(X[1] - X[0])
            n = np.array(f.normal)
            x, y = (X - X[0]) @ e, (X - X[0]) @ np.cross(n, e)
            isl = np.full(len(li), own)
            own += 1
        loops.append(li)
        out.append([(float(a), float(b), int(i)) for a, b, i in zip(x, y, isl)])
    return loops, out


# ---------------------------------------------------------------- rebuilding

def write(ob, pieces, keys, with_uv, replace=(), ask_all=False):
    """Write curve hair's mesh: `pieces` as build.py made them, `keys` the root curves each came from. Edited pieces
    stay and bend with their curves. replace: pieces whose edits are given up. Returns True if there is a mesh."""
    from . import build, materials
    h, me = ob.stylist, ob.data
    size = core.head_size(h.head)
    bvh = core.head_bvh(h.head)
    now = snapshot(h)
    st = _load(h)
    shade = [h.smooth, h.sharp, h.sharp_angle]
    kept, blocked = {}, []
    if st:
        _find_edits(me, st, size)
        alive = {g['uid'] for g in now['guides']}
        for p, r in st['pieces'].items():
            if not r.get('kept') or p in replace:
                continue
            fam = {g['uid'] for g in r['ref']}
            if not fam & alive:
                continue                        # its curves were deleted
            r['fam'] = fam
            kept[p] = r
            if ask_all or _shape(now, r['m']) != r['shape'] or _reversed(st['snap'], now, r['m']):
                blocked.append(p)
    taken = set().union(*[r['fam'] for r in kept.values()]) if kept else set()
    free = [i for i, k in enumerate(keys) if not taken & set(k)]
    fresh = [pieces[i] for i in free]
    ids, nid = {}, max(kept, default=0) + 1
    records = {}
    for i in free:
        k = tuple(keys[i])
        if k not in ids:
            ids[k] = nid
            records[nid] = {'m': sorted(k), 'mi': int(pieces[i][3])}
            nid += 1
    fresh_ids = [ids[tuple(keys[i])] for i in free]

    temp = []

    def mesh():
        m = bpy.data.meshes.new('.stylist')
        temp.append(m)
        return m
    try:
        K, hidden = None, set()
        if kept:
            K = mesh()
            old = h.mesh_hidden
            away = {p for p, r in kept.items() if r.get('hidden')}
            _part(me, set(kept) - away, K)
            if away and old is not None:
                rest = None
                if len(K.vertices):
                    rest = K.copy()
                    temp.append(rest)
                _part(old, away, K, rest)
            pid = _get(K, PIECE, 1, np.int32)
            pid = pid if pid is not None else np.zeros(0, dtype=np.int32)
            co, base = _co(K).astype(float), _get(K, BASE, 3)
            groups = {x.uid: i for i, x in enumerate(h.groups)}
            guides = {g.uid: g for g in h.guides}
            fp, mi = _ints(K.polygons, 'material_index'), None
            if len(fp):
                mi = fp.copy()
                fp = pid[_ints(K.loops, 'vertex_index')[_ints(K.polygons, 'loop_start')]]
            for p, r in kept.items():
                live = [guides[u] for u in r['fam'] if u in guides]
                if not (h.show_mesh and any(core.visible(h, g) for g in live)):
                    hidden.add(p)
                at = groups.get(live[0].group, 0)
                if mi is not None and at != r['mi']:
                    mi[(fp == p) & (mi == r['mi'])] = at
                r['mi'] = at
                if p in blocked:
                    continue
                grp = core.group_by_uid(h, live[0].group)
                mine = pid == p
                co[mine] = _follow(h, bvh, (ob.name, p), base[mine].astype(float), r['ref'], _family(now, r['m']),
                                   grp is not None and grp.mirror, size * 1e-5)
            if len(co):
                K.vertices.foreach_set('co', co.astype(np.float32).ravel())
                _set(K, REST, co)
            if mi is not None:
                K.polygons.foreach_set('material_index', mi)
                if shade != st['shade']:
                    K.polygons.foreach_set('use_smooth', np.full(len(mi), bool(h.smooth)))
                    if h.smooth:
                        K.set_sharp_from_angle(angle=h.sharp_angle if h.sharp else 3.15)
        if h.has_uv and K is not None:
            while K.uv_layers:
                K.uv_layers.remove(K.uv_layers[0])      # any edit clears the UVs from Generate UVs
        materials.ensure(ob)        # before the polygons: changing the slots resets every polygon's material
        shown = set(kept) - hidden
        uv, extra = [], []
        if with_uv:
            packed = list(fresh)
            for p in shown:
                loops, C = _corners(K, pid, p)
                if C:
                    extra.append(loops)
                    packed.append((None, loops, C, 0))
            packed = build.pack_curve_uvs(packed) if packed else []
            uv = [x[2] for x in packed]
        T = mesh() if shown else me
        V, F, _uv, MI = build.assemble(fresh, False)
        UV = [c for piece in uv[:len(fresh)] for f in piece for c in f]
        build.write_mesh(T, V, F, UV, MI, h.smooth, build.sharp_angle_of(h))
        _set(T, PIECE, np.concatenate([np.full(len(x[0]), i) for x, i in zip(fresh, fresh_ids)]) if fresh else [])
        _set(T, REST, V)
        _set(T, BASE, V)
        _set(T, CORNER, np.array([(a, b, i + 1) for x in fresh for f in x[2] for a, b, i in f]).reshape(-1, 3))
        if shown:
            if extra:
                layer = K.uv_layers.new(name='UVMap')
                for loops, piece in zip(extra, uv[len(fresh):]):
                    for li, c in zip(loops, piece):
                        for a, b in zip(li, c):
                            layer.uv[a].vector = b
            _part(K, shown, me, T)
            me.update()
        if hidden:
            stash = h.mesh_hidden
            if stash is None or stash.users > 1:
                stash = h.mesh_hidden = bpy.data.meshes.new(ob.name + ' Hidden')
            _part(K, hidden, stash)
        elif h.mesh_hidden is not None:
            gone = h.mesh_hidden
            h.mesh_hidden = None
            if gone.users == 0:
                bpy.data.meshes.remove(gone)
    finally:
        for m in temp:
            bpy.data.meshes.remove(m)
    pid = _get(me, PIECE, 1, np.int32)
    made = _measure(me, pid) if pid is not None else {}
    for p, r in kept.items():
        r.pop('fam')
        r['hidden'] = p in hidden
        records[p] = r
    for p, r in records.items():
        if not r.get('hidden'):
            r['made'] = made.get(p, [0, 0, 0])
    if blocked:
        waiting[ob.name] = {'t': time.monotonic(), 'pids': blocked}
        now = st['snap']            # what Cancel goes back to
        if not bpy.app.background and not bpy.app.timers.is_registered(_ask):
            bpy.app.timers.register(_ask, first_interval=0.2)
    else:
        waiting.pop(ob.name, None)
    h.mesh_notes = json.dumps({'snap': now, 'shade': shade, 'pieces': records}, separators=(',', ':'))
    return len(me.polygons) > 0


# ---------------------------------------------------------------- asking before edits are replaced

def replace_edits(ob):
    from . import build
    w = waiting.pop(ob.name, None)
    if w:
        build.rebuild(ob, replace=w['pids'])


def keep_edits(ob):
    """Undo the change that needed a new mesh."""
    from . import build
    st = _load(ob.stylist)
    if waiting.pop(ob.name, None) and st:
        restore(ob.stylist, st['snap'])
        build.rebuild(ob)


def _ask():
    """Ask once the change is finished: not while something is still being dragged."""
    for name in list(waiting):
        if bpy.data.objects.get(name) is None:
            waiting.pop(name)
    todo = [(n, w) for n, w in waiting.items() if not w.get('asked')]
    if not todo:
        return None
    wm = bpy.context.window_manager
    if any(time.monotonic() - w['t'] < 0.5 for _n, w in todo) or any(len(win.modal_operators) for win in wm.windows):
        return 0.2
    name, w = todo[0]
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                region = next(r for r in area.regions if r.type == 'WINDOW')
                w['asked'] = True
                with bpy.context.temp_override(window=win, area=area, region=region):
                    bpy.ops.stylist.replace_edits('INVOKE_DEFAULT', name=name)
                return 0.2
    return 0.5
