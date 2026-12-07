"""Mocap object poses: Nokov object rigid bodies (raw/mocap/<Object>.{csv,trc}) -> objects.npz on the body grid.

Stages, all per session except ``calibrate``:

manifest   object list of the take from its rigid-body exports (raw/mocap/<Name>.trc other than Body*/Tracker*),
           names normalised to the objects/index.json spelling and mapped to a mesh; marker spread vs mesh size
           check; declared objects with no rigid body kept as vision-only. Takes without object rigid bodies get
           the objects of their primitive's mocap takes (priors over every input session, from file names).
           -> <work>/<session>/object_manifest.json
clean      template of each marker in the rigid-body frame (dominant cluster), per-frame consistency, pose state
           1 verified (>= 3 markers agree), 2 unverified (< 3, none contradicts), 3 rejected, 0 no pose
           -> mocap_objects_clean.npz (canonical frame, mocap_zup.npz frames)
calibrate  (dataset level, optional) marker positions in each mesh frame from upright rest windows; the release
           ships these as objects/<Object>/markers.json. Writes <work>/objects/<Object>/markers.json, which
           ``apply`` prefers when present.
apply      session template matched to the calibrated layouts (Kabsch over relabellings, <= --match-mm):
           T_world_obj = T_world_rb @ T_rb_obj -> objects/<Object>/poses_mocap.npz
export     objects.npz, object_markers.npz, objects.json (format in metadata/definitions/objects.md); vision
           instances from objects/<Object>/poses_vision_anchored.npz (robomocap.objects, optional) only for object
           types without a mocap track.

    python -m robomocap.export.objects run 'actions/locomanipulation/*/*'          # manifest, clean, apply, export
    python -m robomocap.export.objects calibrate
"""
import argparse
import itertools
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from .. import paths
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..io.nokov_csv import read_body_csv
from ..io.session import Session, discover

NO_POSE, VERIFIED, UNVERIFIED, REJECTED = 0, 1, 2, 3
SKIP = re.compile(r'^(Body\d+|Tracker\d*|Tracker-start|Tracker-end)$')
MARKER_SLACK_M = .06  # markers sit up to a few cm off the surface
SPELLING = {'CcBule': 'CcBlue', 'bigbox1': 'BigBox1', 'desk': 'Desk'}
MOVE_SPEED, MOVE_DILATE_S = 0.05, 0.25
MIN_VALID_S = 1.0
FRAME = 'world = canonical Z-up metres (same frame as smplx.npz, markers.npz, cameras/poses.npz)'
VISION_Q = {'rest': 4, 'hand': 5, 'prev': 5, 'search_keep': 5}   # track_anchored kind -> quality; else WAPR track (3)


def obj_root(data: Path) -> Path:
    return Path(data) / 'objects'


def load_calib(data: Path, work: Path) -> dict:
    """object -> markers.json; <work>/objects overrides the released calibration."""
    out = {p.parent.name: json.loads(p.read_text()) for p in obj_root(data).glob('*/markers.json')}
    out.update({p.parent.name: json.loads(p.read_text()) for p in (Path(work) / 'objects').glob('*/markers.json')})
    return out


# ------------------------------------------------------------------ TRC helpers

def read_trc(path):
    """(rate, xyz (frames, markers, 3) mm) with the header frame count; None for an LFS pointer."""
    path = Path(path)
    with open(path, 'rb') as f:
        head = f.read(64)
    if head.startswith(b'version https://git-lfs'):
        return None
    lines = path.read_text(errors='replace').splitlines()
    rate, frames, markers = float(lines[2].split('\t')[0]), int(lines[2].split('\t')[2]), int(lines[2].split('\t')[3])
    xyz = np.full((frames, markers, 3), np.nan)
    for k, line in enumerate(lines[5:5 + frames]):
        v = line.rstrip('\r').split('\t')[3:3 + 3 * markers]
        for m in range(min(len(v) // 3, markers)):
            a = v[3 * m:3 * m + 3]
            if all(a):
                xyz[k, m] = [float(x) for x in a]
    return rate, xyz


def marker_names(path):
    return [n for n in Path(path).read_text(errors='replace').splitlines()[3].split('\t')[3:] if n.strip()]


def row_offset(body_xyz, names, z, T):
    """(r, median error m): raw TRC row k + r is processed mocap frame k; r is None when nothing matches."""
    mk = list(z['marker_names'])
    cols = [(i, mk.index(n)) for i, n in enumerate(names) if n in mk][:10]
    ks = np.linspace(len(z['t']) * .2, len(z['t']) * .8, 20).astype(int)
    best = None
    for r in range(-5, 6):
        err = []
        for k in ks:
            if 0 <= k + r < len(body_xyz):
                for i, j in cols:
                    p = T[:3, :3] @ body_xyz[k + r, i] + T[:3, 3]
                    err.append(np.linalg.norm(p - z['markers_m'][k, j]))
        e = np.nanmedian(err) if err else np.inf
        if best is None or e < best[1]:
            best = (r, e)
    return best if best[1] < 1e-3 else (None, best[1])


# ------------------------------------------------------------------ manifest

def canonical_name(name, tracks):
    """Index spelling of a rigid/declared name (known misspellings, then a case-only match)."""
    if name in SPELLING:
        return SPELLING[name]
    if name in tracks:
        return name
    low = {k.lower(): k for k in tracks}
    return low.get(name.lower(), name)


def same_but_zero_suffix(a, b):
    """BigBox0 vs BigBox: the index uses both spellings for the first instance."""
    return a != b and (a == b + '0' or b == a + '0')


def spread_m(trc):
    data = read_trc(trc)
    if data is None:
        return None, False
    med = np.nanmedian(data[1], 0)
    ok = np.isfinite(med).all(1)
    if ok.sum() < 2:
        return None, True
    p = med[ok]
    return float(np.linalg.norm(p[:, None] - p[None], axis=2).max() / 1000), True


def rigid_files(s: Session) -> dict:
    """Rigid-body name -> TRC path for the object exports of a take (release names are already de-prefixed)."""
    files = {p.stem: p for p in sorted((s.dir / 'raw' / 'mocap').glob('*.trc')) if not SKIP.match(p.stem)}
    if 'CcBule' in files and 'CcBlue' in files:
        files.pop('CcBule')
    return files


def session_record(s: Session, index: dict, read_spread: bool = True):
    m = s.manifest
    tracks, objects = index['tracks'], index['objects']
    files = rigid_files(s)
    notes, issues = [], []
    declared = []
    for o in m.get('objects', []) or []:
        declared += [o] if isinstance(o, str) else (o.get('rigid_names') or [o.get('name')])
    rigid_listed = [n for n in m.get('mocap_rigid_names', []) if not SKIP.match(n)]
    out = []
    for raw_name, trc in files.items():
        name = canonical_name(raw_name, tracks)
        obj = tracks.get(name, tracks.get(raw_name))
        sp, downloaded = spread_m(trc) if read_spread else (None, True)
        rec = dict(track=raw_name, name=name, object=obj, source='mocap',
                   trc=str(trc.relative_to(s.dir)), csv=str(trc.with_suffix('.csv').relative_to(s.dir)),
                   downloaded=downloaded, marker_spread_m=None if sp is None else round(sp, 3))
        if obj and obj in objects:
            rec['mesh_ply'] = objects[obj]['mesh_ply']
            diag = float(np.linalg.norm(objects[obj]['extent_m']))
            rec['size_check'] = None if sp is None else ('ok' if sp <= diag + MARKER_SLACK_M else 'too_large_for_mesh')
            if rec['size_check'] == 'too_large_for_mesh':
                issues.append(('marker_spread_exceeds_mesh', raw_name, f'{sp:.2f} m > {diag:.2f} m diagonal of {obj}'))
        elif obj is None and name in tracks:
            rec['size_check'] = 'no_scan'
        else:
            rec['size_check'] = 'unknown_object'
            issues.append(('rigid_not_in_objects_index', raw_name, ''))
        if name != raw_name:
            notes.append(f'{raw_name} -> {name}')
            issues.append(('rigid_name_spelling', raw_name, name))
        if raw_name not in rigid_listed:
            issues.append(('export_not_in_mocap_rigid_names', raw_name, ''))
        out.append(rec)
    mocap = list(out)
    recorded = {r['name'] for r in mocap} | {r['track'] for r in mocap}
    rec_objects = {r['object'] for r in mocap}
    for d in declared:
        dn = canonical_name(d, tracks)
        if d in recorded or dn in recorded:
            continue
        dobj = tracks.get(dn, tracks.get(d))
        twin = next((r['name'] for r in mocap if same_but_zero_suffix(r['name'], dn)), None)
        if twin:
            issues.append(('declared_name_suffix_differs', d, twin))
            continue
        entry = dict(track=None, name=dn, object=dobj, source='manifest_only (no mocap rigid body)',
                     mesh_ply=objects.get(dobj, {}).get('mesh_ply'))
        if mocap and dobj not in rec_objects:
            issues.append(('declared_object_not_recorded', d, ', '.join(sorted(r['name'] for r in mocap))))
            entry['doubtful'] = 'take has object rigid bodies but none of this object; manifest list likely wrong'
        out.append(entry)
    status = 'match' if not issues else 'corrected'
    return dict(session=s.rel, source_session=s.source, status=status, objects=out, notes=notes,
                raw_manifest=dict(path='raw/manifest.json', declared=declared,
                                  mocap_rigid_names=m.get('mocap_rigid_names', []))), issues


def primitive_priors(data: Path, index: dict) -> dict:
    """{primitive: (n_takes, {object kind: (presence share, median count)})} from takes with object rigid bodies."""
    takes = {}
    for rel in discover(data):
        s = Session(data, rel)
        kinds = {}
        for raw_name in rigid_files(s):
            name = canonical_name(raw_name, index['tracks'])
            k = index['tracks'].get(name, index['tracks'].get(raw_name)) or name.rstrip('0123456789')
            kinds[k] = kinds.get(k, 0) + 1
        if kinds:
            takes.setdefault(s.primitive, []).append(kinds)
    out = {}
    for prim, ts in takes.items():
        kinds = sorted({k for t in ts for k in t})
        out[prim] = (len(ts), {k: (sum(k in t for t in ts) / len(ts), int(np.median([t[k] for t in ts if k in t])))
                               for k in kinds})
    return out


def apply_prior(rec, prim, priors, index, a):
    """Replace the declared object list of a session without object rigid bodies by its primitive's prior."""
    if any(o['source'] == 'mocap' for o in rec['objects']):
        return
    if prim not in priors:
        for o in rec['objects']:
            o['source'] = 'manifest_only (unverified: no mocap take of this primitive)'
            o['needs_video_check'] = True
        return
    n, kinds = priors[prim]
    objs = []
    for k, (share, count) in sorted(kinds.items()):
        if share < a.prior_maybe:
            continue
        sure = share >= a.prior_sure and n >= a.prior_min
        mesh = index['objects'].get(k, {}).get('mesh_ply')
        for i in range(count):
            e = dict(track=None, name=f'{k}#{i + 1}', object=k if k in index['objects'] else None,
                     source=f'primitive_prior ({k} in {round(share * n)}/{n} {prim} mocap takes)', mesh_ply=mesh,
                     prior_share=round(share, 2))
            if not sure:
                e['needs_video_check'] = True
            objs.append(e)
    declared = sorted({index['tracks'].get(canonical_name(d, index['tracks'])) or d for d in rec['raw_manifest']['declared']})
    if sorted({o['object'] or o['name'].split('#')[0] for o in objs}) != declared:
        rec['notes'].append(f'objects from {prim} mocap takes, declared {declared or "nothing"}')
        rec['status'] = 'corrected'
    rec['objects'] = objs


def write_manifest(s: Session, sd: Path, index: dict, priors: dict | None, a) -> dict:
    rec, issues = session_record(s, index)
    if priors is not None:
        apply_prior(rec, s.primitive, priors, index, a)
    rec.update(issues=[dict(issue=i, name=n, detail=d) for i, n, d in issues],
               generated_at_utc=datetime.now(timezone.utc).isoformat(), generated_by='robomocap.export.objects manifest')
    (sd / 'object_manifest.json').write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


# ------------------------------------------------------------------ clean

def template(local, cluster_mm):
    """Dominant per-marker position (mm) in the rigid-body frame and the fraction of frames supporting it."""
    tpl, support = np.full((local.shape[1], 3), np.nan), np.zeros(local.shape[1])
    for i in range(local.shape[1]):
        pts = local[:, i][np.isfinite(local[:, i]).all(1)]
        if len(pts) < 10:
            continue
        c = np.median(pts, 0)
        for _ in range(5):
            near = np.linalg.norm(pts - c, axis=1) < cluster_mm
            if not near.any():
                break
            c = np.median(pts[near], 0)
        tpl[i], support[i] = c, near.mean()
    return tpl, support


def clean_track(trc, csv_path, rows, tol_mm, cluster_mm):
    """rows: raw TRC row per processed frame (-1 = outside). Returns per-frame raw-frame (Nokov mm) results."""
    xyz = read_trc(trc)[1]
    s = read_body_csv(str(csv_path))
    n_raw = min(len(xyz), s.n_frames)
    p = s.positions[:n_raw, 0]
    ok_pose = s.valid[:n_raw] & np.isfinite(p).all(1) & np.isfinite(s.quaternions[:n_raw, 0]).all(1)
    R = np.full((n_raw, 3, 3), np.nan)
    R[ok_pose] = Rotation.from_quat(s.quaternions[:n_raw, 0][ok_pose]).as_matrix()
    local = np.einsum('nji,nmj->nmi', R, xyz[:n_raw] - p[:, None])          # R^T (m - p)
    tpl, support = template(local, cluster_mm)
    res = np.linalg.norm(local - tpl, axis=2)
    present = np.isfinite(xyz[:n_raw]).all(2) & ok_pose[:, None]
    good = present & (res < tol_mm)
    bad = present & ~good
    nc = good.sum(1)
    state = np.where(~ok_pose, NO_POSE, np.where(nc >= 3, VERIFIED, np.where(bad.any(1), REJECTED, UNVERIFIED)))
    idx = np.clip(rows, 0, n_raw - 1)
    inside = (rows >= 0) & (rows < n_raw)
    T = np.full((len(rows), 4, 4), np.nan)
    T[inside, :3, :3] = R[idx[inside]]
    T[inside, :3, 3] = p[idx[inside]]
    T[inside, 3] = [0, 0, 0, 1]
    st = np.where(inside, state[idx], NO_POSE).astype(np.uint8)
    T[st == NO_POSE] = np.nan
    pick = lambda a, fill: np.where(inside[:, None], a[idx], fill)  # noqa: E731
    return dict(T_nokov=T, state=st, ok=pick(good, False), present=pick(present, False),
                res=pick(np.where(present, res, np.nan), np.nan), template=tpl, support=support)


def clean_session(s: Session, sd: Path, tol_mm=10., cluster_mm=20.) -> list:
    om = json.loads((sd / 'object_manifest.json').read_text())
    tracks = [o for o in om['objects'] if o['source'] == 'mocap' and o.get('downloaded')]
    if not tracks:
        (sd / 'mocap_objects_clean.npz').unlink(missing_ok=True)
        return []
    meta = json.loads((sd / 'meta.json').read_text())
    C = np.array(meta['canonical']['T_canon_nokov_mm'], float)
    z = np.load(sd / 'mocap_zup.npz')
    body = s.mocap(f'{s.main_body()}.trc')
    off, err = row_offset(read_trc(body)[1], marker_names(body), z, C) if body else (None, np.nan)
    if off is None:
        return [dict(session=s.rel, name=o['name'], error=f'raw/processed frame match failed ({err*1000:.1f} mm)')
                for o in tracks]
    rows = np.arange(len(z['t'])) + off
    Ccan = np.eye(4)
    Ccan[:3, :3], Ccan[:3, 3] = C[:3, :3] * 1000., C[:3, 3]           # rotation part of the mm-scaled map
    out, summary = {}, []
    for o in tracks:
        r = clean_track(s.dir / o['trc'], s.dir / o['csv'], rows, tol_mm, cluster_mm)
        T = np.einsum('ij,njk->nik', Ccan, r['T_nokov'])
        T[:, :3, 3] = r['T_nokov'][:, :3, 3] @ C[:3, :3].T + C[:3, 3]
        r['T'] = T.astype(np.float32)
        out[o['name']] = r
        st = r['state']
        summary.append(dict(session=s.rel, name=o['name'], object=o['object'], frames=len(st),
                            verified_pct=round(100 * (st == VERIFIED).mean(), 2),
                            rejected_pct=round(100 * (st == REJECTED).mean(), 2)))
    names = list(out)
    m = max(out[n]['ok'].shape[1] for n in names)
    pad = lambda a, fill: np.concatenate([a, np.full(a.shape[:-1] + (m - a.shape[-1],), fill, a.dtype)], -1)  # noqa: E731
    np.savez_compressed(
        sd / 'mocap_objects_clean.npz', names=np.array(names), t=z['t'], frame_index=z['frame_index'],
        T_world_rb=np.stack([out[n]['T'] for n in names]), state=np.stack([out[n]['state'] for n in names]),
        marker_ok=np.stack([pad(out[n]['ok'], False) for n in names]),
        marker_present=np.stack([pad(out[n]['present'], False) for n in names]),
        marker_residual_mm=np.stack([pad(out[n]['res'], np.nan) for n in names]).astype(np.float16),
        template_mm=np.stack([np.concatenate([out[n]['template'], np.full((m - len(out[n]['template']), 3), np.nan)])
                              for n in names]),
        raw_row_offset=off, tol_mm=tol_mm,
        state_legend=np.array(['0 no pose', '1 verified (>=3 consistent markers)',
                               '2 unverified (<3 markers, none contradicts)', '3 rejected (marker contradiction)']))
    return summary


# ------------------------------------------------------------------ calibrate / apply

def kabsch(P, S):
    """R, t, rms with S ~ R P + t."""
    cp, cs = P.mean(0), S.mean(0)
    U, _, Vt = np.linalg.svd((P - cp).T @ (S - cs))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    t = cs - R @ cp
    return R, t, float(np.sqrt(((P @ R.T + t - S) ** 2).sum(1).mean()))


def best_relabel(P, S):
    """Kabsch over every marker relabelling of S; (R, t, rms, perm). P, S same length."""
    best = None
    for perm in itertools.permutations(range(len(S))):
        R, t, rms = kabsch(P, S[list(perm)])
        if best is None or rms < best[2]:
            best = (R, t, rms, perm)
    return best


class Surface:
    def __init__(self, mesh_path, n=200000):
        import trimesh
        from scipy.spatial import cKDTree
        m = trimesh.load(mesh_path, force='mesh', process=False)
        pts, face = trimesh.sample.sample_surface(m, n, seed=0)
        self.pts, self.nrm = pts, m.face_normals[face]
        self.tree = cKDTree(pts)
        self.lo, self.hi = m.bounds

    def signed(self, X):
        _, i = self.tree.query(X)
        return ((X - self.pts[i]) * self.nrm[i]).sum(1)


def fit_upright(P, surf, radius, base_z):
    """Yaw and xy with the mesh base at base_z; residual: marker signed distance - radius (metres)."""
    from scipy.optimize import least_squares
    tz = base_z - surf.lo[2]

    def pose(x):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler('z', x[0]).as_matrix()
        T[:3, 3] = [x[1], x[2], tz]
        return T

    def res(x):
        T = pose(x)
        return surf.signed((P - T[:3, 3]) @ T[:3, :3]) - radius

    c, best = P.mean(0), None
    for yaw in np.deg2rad(np.arange(0, 360, 15)):
        r = least_squares(res, [yaw, c[0], c[1]], loss='soft_l1', f_scale=.003)
        if best is None or r.cost < best.cost:
            best = r
    return pose(best.x), float(np.sqrt(np.mean(res(best.x) ** 2)))


def disagreement(c, d):
    """Distance (m) between two placements of the same markers in the mesh frame, best over relabelling and turns."""
    A, B = c['markers_obj'], d['markers_obj']
    return min(np.sqrt((((A[list(p)] @ Rotation.from_euler('z', q, degrees=True).as_matrix().T) - B) ** 2).sum(1).mean())
               for p in itertools.permutations(range(len(A))) for q in (0, 90, 180, 270))


def rest_windows(T, state, ok, present, rest_s, top=3):
    """Longest still windows (mocap rows) with a verified pose and every marker consistent."""
    good = (state == VERIFIED) & (ok | ~present).all(1) & (present.sum(1) >= 3)
    c = T[:, :3, 3]
    sp = np.r_[0, np.linalg.norm(np.diff(c, axis=0), axis=1) * 120]
    good &= np.nan_to_num(sp, nan=1e9) < .01
    runs, start = [], None
    for i, g in enumerate(np.r_[good, False]):
        if g and start is None:
            start = i
        if not g and start is not None:
            if i - start >= rest_s * 120:
                runs.append((i - start, start, i))
            start = None
    return [(a, b) for _, a, b in sorted(runs, reverse=True)[:top]]


def calibrate(a):
    data, work = a.data.resolve(), a.work.resolve()
    OBJ = obj_root(data)
    index = json.loads((OBJ / 'index.json').read_text())
    tracks_map, objects = index['tracks'], index['objects']
    cands = defaultdict(list)
    surfs = {}
    for f in sorted(work.glob('actions/*/*/session_*/mocap_objects_clean.npz')):
        z = np.load(f)
        rel = str(f.parent.relative_to(work))
        for i, name in enumerate(z['names']):
            name = str(name)
            obj = tracks_map.get(name)
            if not obj or obj not in objects:
                continue
            tpl = z['template_mm'][i]
            keep = np.isfinite(tpl).all(1)
            tpl = tpl[keep] / 1000.
            if len(tpl) < 3:
                continue
            if obj not in surfs:
                surfs[obj] = Surface(OBJ / objects[obj]['mesh_ply'])
            surf = surfs[obj]
            height = surf.hi[2] - surf.lo[2]
            T = z['T_world_rb'][i].astype(float)
            for r0, r1 in rest_windows(T, z['state'][i], z['marker_ok'][i][:, keep], z['marker_present'][i][:, keep], a.rest_s):
                Tm = T[(r0 + r1) // 2]
                P = tpl @ Tm[:3, :3].T + Tm[:3, 3]
                fits = [(fit_upright(P, surf, a.marker_radius_mm / 1000, k * height), k) for k in range(4)
                        if k * height <= P[:, 2].min() + .01]
                if not fits:
                    continue
                (T_obj, rms), k = min(fits, key=lambda x: x[0][1])
                markers_obj = (P - T_obj[:3, 3]) @ T_obj[:3, :3]
                cands[obj].append(dict(name=name, session=rel, rows=[int(r0), int(r1)], base_k=k, rms_mm=rms * 1000,
                                       centre=P.mean(0), markers_obj=markers_obj, layout=np.sort(np.linalg.norm(
                                           tpl[:, None] - tpl[None], axis=2)[np.triu_indices(len(tpl), 1)])))
    for obj, cs in sorted(cands.items()):
        groups = []
        for c in sorted(cs, key=lambda c: c['rms_mm']):
            g = next((g for g in groups if len(g[0]['layout']) == len(c['layout'])
                      and np.abs(g[0]['layout'] - c['layout']).max() < a.layout_mm / 1000), None)
            (g.append(c) if g is not None else groups.append([c]))
        inst = {}
        for g in groups:
            g = [c for c in g if c['rms_mm'] <= a.max_rms_mm]
            if not g:
                continue
            # Accept only a placement that independent rest windows reproduce (upright fits are ambiguous).
            D = np.array([[disagreement(c, d) for d in g] for c in g])
            indep = np.array([[c['session'] != d['session'] or np.linalg.norm(c['centre'] - d['centre']) > .1
                               for d in g] for c in g])
            support = ((D <= a.agree_mm / 1000) & indep).sum(1)
            i = int(np.lexsort(([c['rms_mm'] for c in g], -support))[0])
            best = g[i]
            if support[i] < 1:
                print(f'{obj:13} {best["name"]:12} {len(g)} window(s), no independent agreement; left to vision calibration')
                continue
            agree = [dict(session=c['session'], name=c['name'], fit_rms_mm=round(c['rms_mm'], 2),
                          marker_disagreement_mm=round(float(D[i, j]) * 1000, 1), independent=bool(indep[i, j]))
                     for j, c in enumerate(g) if j != i]
            key = best['name'] if best['name'] not in inst else f"{best['name']}_{len(inst)}"
            inst[key] = dict(markers_obj_m=best['markers_obj'].round(5).tolist(), from_session=best['session'],
                             rest_rows=best['rows'], base_on_stack_of=best['base_k'], fit_rms_mm=round(best['rms_mm'], 2),
                             layout_m=best['layout'].round(4).tolist(), windows_same_layout=len(g),
                             independent_windows_agreeing=int(support[i]), agree_mm=a.agree_mm, cross_check=agree)
            print(f'{obj:13} {key:12} fit {best["rms_mm"]:4.1f} mm from {best["session"]}  '
                  f'{int(support[i])} independent of {len(g) - 1} other window(s) agree within {a.agree_mm:.0f} mm')
        if inst:
            dst = work / 'objects' / obj / 'markers.json'
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps(dict(
                object=obj, mesh=objects[obj]['mesh_ply'], marker_radius_mm=a.marker_radius_mm,
                method='upright-at-rest fit of marker centres to the mesh surface', instances=inst), indent=1))


def apply_session(sd: Path, index: dict, calib: dict, obj_dir: Path, match_mm=5., carry_speed=.05) -> list:
    tracks_map, objects = index['tracks'], index['objects']
    report = []
    z = np.load(sd / 'mocap_objects_clean.npz')
    meta = json.loads((sd / 'meta.json').read_text())
    C = np.array(meta['canonical']['T_canon_nokov_mm'], float)
    Ccan = np.eye(4)
    Ccan[:3, :3], Ccan[:3, 3] = C[:3, :3] * 1000., C[:3, 3]
    Cinv = np.linalg.inv(Ccan)
    tv = np.load(sd / 'video_left_eye.npz')['t']
    k = np.clip(np.searchsorted(z['t'], tv), 1, len(z['t']) - 1)
    k = np.where(np.abs(z['t'][k - 1] - tv) < np.abs(z['t'][k] - tv), k - 1, k)
    per_obj = defaultdict(list)
    for i, name in enumerate(z['names']):
        name = str(name)
        obj = tracks_map.get(name)
        if not obj or obj not in objects:
            report.append(f'{name}: no mesh, rigid-body pose only')
            continue
        obj = objects[obj].get('alias_of', obj)
        tpl = z['template_mm'][i]
        tpl = tpl[np.isfinite(tpl).all(1)] / 1000.
        best = None
        for iname, c in (calib.get(obj, {}).get('instances') or {}).items():
            if c.get('visual_check', {}).get('ok') is False:
                continue
            M = np.array(c['markers_obj_m'])
            if len(M) != len(tpl):
                continue
            R, t, rms, perm = best_relabel(tpl, M)
            if best is None or rms < best[2]:
                best = (R, t, rms, iname)
        if best is None or best[2] * 1000 > match_mm:
            report.append(f'{name}: no calibrated {obj} layout within {match_mm} mm '
                          f'({"none" if best is None else f"{best[2]*1000:.1f} mm"})')
            continue
        T_obj_rb = np.eye(4)
        T_obj_rb[:3, :3], T_obj_rb[:3, 3] = best[0], best[1]
        T_rb_obj = np.linalg.inv(T_obj_rb)
        Tc = z['T_world_rb'][i].astype(float)[k] @ T_rb_obj
        vs = z['state'][i][k]
        Tc[vs != VERIFIED] = np.nan
        per_obj[obj].append(dict(name=name, T_canon=Tc, verify=vs, T_rb_obj=T_rb_obj, rms=best[2] * 1000, inst=best[3]))
    for obj, items in per_obj.items():
        Tc = np.stack([x['T_canon'] for x in items])
        Tn = np.einsum('ij,bnjk->bnik', Cinv, Tc)
        state = np.zeros(Tc.shape[:2], np.int8)
        for b in range(len(Tc)):
            fin = np.isfinite(Tc[b]).all((1, 2))
            c = Tc[b, :, :3, 3]
            sp = np.r_[0, np.linalg.norm(np.diff(c, axis=0), axis=1) / np.maximum(np.diff(tv), 1e-3)]
            mv = np.nan_to_num(sp) > carry_speed
            mv = np.convolve(mv.astype(float), np.ones(31), 'same') > 0
            state[b] = np.where(fin, np.where(mv, 2, 1), 0)
        out = sd / 'objects' / obj
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / 'poses_mocap.npz', T_world_obj=Tn.astype(np.float32), T_canon_obj=Tc.astype(np.float32),
            state=state, verify_state=np.stack([x['verify'] for x in items]).astype(np.uint8),
            t=tv, frame=np.arange(len(tv)), mesh=str(obj_dir / objects[obj]['mesh_ply']),
            instance_names=np.array([x['name'] for x in items]),
            T_rb_obj=np.stack([x['T_rb_obj'] for x in items]), calib_rms_mm=np.array([x['rms'] for x in items]),
            calib_instance=np.array([x['inst'] for x in items]), source='mocap rigid body, verified frames only',
            state_note='0 no verified pose, 1 resting, 2 moving (carried / pushed); verify_state from '
                       'mocap_objects_clean.npz (1 verified, 2 unverified, 3 rejected, 0 no pose)',
            frame_note='T_world_obj: mesh frame -> Nokov raw world (Y-up, metres); '
                       'T_canon_obj: mesh frame -> canonical Z-up metres; index = left_eye video frame')
        for x in items:
            report.append(f'{x["name"]}: {obj} via {x["inst"]} ({x["rms"]:.1f} mm), '
                          f'verified {np.mean(x["verify"] == VERIFIED):.0%} of video frames')
    return report


# ------------------------------------------------------------------ export

def canon_map(sd):
    """Nokov metres -> canonical metres (4x4) from meta.json T_canon_nokov_mm (mm in, m out)."""
    C = np.array(json.loads((sd / 'meta.json').read_text())['canonical']['T_canon_nokov_mm'], float)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = C[:3, :3] * 1000., C[:3, 3]
    return M


def motion_state(T, t):
    c = T[:, :3, 3]
    fin = np.isfinite(c).all(1)
    dt = float(np.median(np.diff(t)))
    h = max(1, int(round(0.05 / dt)))                       # speed over 0.1 s: 120 Hz jitter reaches 0.1 m/s
    sp = np.zeros(len(c))
    sp[h:-h] = np.linalg.norm(c[2 * h:] - c[:-2 * h], axis=1) / (2 * h * dt)
    w = max(1, int(round(MOVE_DILATE_S / dt)))
    mv = np.convolve((np.nan_to_num(sp) > MOVE_SPEED).astype(float), np.ones(2 * w + 1), 'same') > 0
    return np.where(fin, np.where(mv, 2, 1), 0).astype(np.int8)


def mocap_instances(sd, index, calib_by_name):
    """Instances from mocap_objects_clean.npz, mesh frame where a calibration (poses_mocap.npz) exists."""
    z = np.load(sd / 'mocap_objects_clean.npz')
    out = []
    for i, name in enumerate(z['names']):
        name = str(name)
        typ = index['tracks'].get(name) or name.rstrip('0123456789')
        st = z['state'][i]
        T = z['T_world_rb'][i].astype(float)
        cal = calib_by_name.get(name)
        if cal is not None:
            T = T @ cal['T_rb_obj']
        valid = np.isin(st, (1, 2)) & np.isfinite(T).all((1, 2))
        T[~valid] = np.nan
        out.append(dict(name=name, object_type=typ, source='mocap', T=T, valid=valid,
                        quality=np.where(valid, st, 0).astype(np.uint8),
                        pose_frame='mesh' if cal is not None else 'rigid_body',
                        mesh='objects/' + index['objects'][typ]['mesh_ply'] if cal is not None else '',
                        T_rb_obj=cal['T_rb_obj'] if cal is not None else np.full((4, 4), np.nan),
                        calib_rms_mm=cal['rms'] if cal is not None else np.nan,
                        calib_instance=cal['inst'] if cal is not None else None, clean_index=i))
    return z, out


def vision_instances(sd, typ, t_grid, Cm, index):
    """poses_vision_anchored.npz (30 Hz, Nokov frame) -> canonical, interpolated onto the body grid."""
    v = np.load(sd / 'objects' / typ / 'poses_vision_anchored.npz')
    tv, out = v['t'], []
    for b in range(len(v['T_world_obj'])):
        Tv = np.einsum('ij,njk->nik', Cm, v['T_world_obj'][b].astype(float))
        kinds = v['kind'][b]
        q = np.array([0 if not k else VISION_Q.get(str(k).split(':')[-1], 3) for k in kinds], np.uint8)
        ok = (q > 0) & np.isfinite(Tv).all((1, 2))
        T = np.full((len(t_grid), 4, 4), np.nan)
        Q = np.zeros(len(t_grid), np.uint8)
        k1 = np.clip(np.searchsorted(tv, t_grid), 1, len(tv) - 1)
        k0 = k1 - 1
        both = ok[k0] & ok[k1] & (tv[k1] - tv[k0] < 0.1) & (t_grid >= tv[k0] - 1e-6) & (t_grid <= tv[k1] + 1e-6)
        for j in np.flatnonzero(both):
            a, c = k0[j], k1[j]
            u = (t_grid[j] - tv[a]) / max(tv[c] - tv[a], 1e-6)
            R = Slerp([0, 1], Rotation.from_matrix([Tv[a, :3, :3], Tv[c, :3, :3]]))([u]).as_matrix()[0]
            T[j, :3, :3], T[j, :3, 3], T[j, 3] = R, (1 - u) * Tv[a, :3, 3] + u * Tv[c, :3, 3], [0, 0, 0, 1]
            Q[j] = max(q[a], q[c])
        valid = Q > 0
        out.append(dict(name=f'{typ}#{b + 1}', object_type=typ, source='vision', T=T, valid=valid, quality=Q,
                        pose_frame='mesh', mesh='objects/' + index['objects'][typ]['mesh_ply'], T_rb_obj=np.full((4, 4), np.nan),
                        calib_rms_mm=np.nan, calib_instance=None, vision_source=str(v['source'])))
    return out


def held_labels(sd, inst, t_grid, Cm, obj_dir):
    """held_by per instance: each mocap hand carry goes to the nearest moving instance at its middle.

    Carry detection from the mocap hands (objects/vision/carries.py); None when its deps are missing.
    """
    vision = str(Path(__file__).resolve().parents[1] / 'objects' / 'vision')
    if vision not in sys.path:
        sys.path.insert(0, vision)
    try:
        from carries import Hands, carry_args, find_carries
    except ImportError:  # trimesh / joblib / scikit-learn missing
        return None
    h = Hands(sd)
    if len(h.t) != len(t_grid):
        return None
    car = find_carries(h, carry_args(), mesh=obj_dir / 'BigBox/bigbox.ply')
    to_c = lambda P: P @ Cm[:3, :3].T + Cm[:3, 3]  # noqa: E731
    held = np.zeros((len(inst), len(t_grid)), np.int8)
    bits = {'L': 1, 'R': 2, 'both': 3}
    for t0, t1, grip in car:
        k = np.flatnonzero((t_grid >= t0) & (t_grid <= t1))
        if not len(k):
            continue
        g = to_c(np.array([h.point(float(t_grid[j]), grip) for j in k[:: max(1, len(k) // 20)]]))
        best, bd = None, 0.6
        for i, x in enumerate(inst):
            c = x['T'][k[:: max(1, len(k) // 20)], :3, 3]
            moving = (x['motion'][k] == 2).mean() > 0.3
            d = np.nanmedian(np.linalg.norm(c - g, axis=1)) if np.isfinite(c).any() else np.inf
            if moving and d < bd:
                best, bd = i, d
        if best is not None:
            held[best, k] |= bits[grip]
    return held


def object_markers(s: Session, sd, z, mocap):
    """Raw object marker trajectories in the canonical frame on the body grid."""
    om = {o['name']: o for o in json.loads((sd / 'object_manifest.json').read_text())['objects'] if o['source'] == 'mocap'}
    C = np.array(json.loads((sd / 'meta.json').read_text())['canonical']['T_canon_nokov_mm'], float)
    rows = np.arange(len(z['t'])) + int(z['raw_row_offset'])
    k = z['template_mm'].shape[1]
    ci = [x['clean_index'] for x in mocap]
    M = np.full((len(mocap), len(rows), k, 3), np.nan, np.float32)
    names = np.full((len(mocap), k), '', dtype=object)
    for i, x in enumerate(mocap):
        o = om.get(x['name'])
        if not o:
            continue
        trc = s.dir / o['trc']
        r = read_trc(trc)
        if r is None:
            continue
        xyz = r[1]
        inside = (rows >= 0) & (rows < len(xyz))
        P = np.full((len(rows), xyz.shape[1], 3), np.nan)
        P[inside] = xyz[rows[inside]]
        P = P @ C[:3, :3].T + C[:3, 3]
        M[i, :, :P.shape[1]] = P[:, :k]
        mn = marker_names(trc)[:k]
        names[i, :len(mn)] = mn
    return dict(t=z['t'], frame_index=z['frame_index'], names=np.array([x['name'] for x in mocap]),
                marker_names=names.astype(str), markers_m=M, template_m=(z['template_mm'][ci] / 1000.).astype(np.float32),
                consistent=z['marker_ok'][ci])


def export(s: Session, sd: Path, index: dict, obj_dir: Path, held_on=True):
    grid = np.load(sd / 'mocap_zup.npz')
    t, fi = grid['t'], grid['frame_index']
    Cm = canon_map(sd)
    inst, z, notes = [], None, []
    calib = {}
    for f in sorted(sd.glob('objects/*/poses_mocap.npz')):
        p = np.load(f)
        for j, n in enumerate(p['instance_names']):
            calib[str(n)] = dict(T_rb_obj=p['T_rb_obj'][j], rms=float(p['calib_rms_mm'][j]), inst=str(p['calib_instance'][j]))
    if (sd / 'mocap_objects_clean.npz').is_file():
        z, inst = mocap_instances(sd, index, calib)
        if len(z['t']) != len(t):
            return f'grid mismatch clean {len(z["t"])} vs body {len(t)}'
    dt = float(np.median(np.diff(t)))
    absent = [dict(name=x['name'], object_type=x['object_type'], valid_s=round(float(x['valid'].sum()) * dt, 2))
              for x in inst if x['valid'].sum() * dt < MIN_VALID_S]
    inst = [x for x in inst if x['valid'].sum() * dt >= MIN_VALID_S]
    have = {x['object_type'] for x in inst}
    for f in sorted(sd.glob('objects/*/poses_vision_anchored.npz')):
        typ = f.parent.name
        if typ in have:
            notes.append(f'{typ}: mocap tracked, vision run not exported')
            continue
        inst += vision_instances(sd, typ, t, Cm, index)
    if not inst:
        for f in ('objects.npz', 'object_markers.npz', 'objects.json'):
            (sd / f).unlink(missing_ok=True)
        return 'no objects'
    for x in inst:
        x['motion'] = motion_state(x['T'], t)
    held = held_labels(sd, inst, t, Cm, obj_dir) if held_on else None
    n = len(inst)
    np.savez_compressed(
        sd / 'objects.npz', t=t, frame_index=fi, names=np.array([x['name'] for x in inst]),
        object_type=np.array([x['object_type'] for x in inst]), mesh=np.array([x['mesh'] for x in inst]),
        pose_frame=np.array([x['pose_frame'] for x in inst]), source=np.array([x['source'] for x in inst]),
        T_world_obj=np.stack([x['T'] for x in inst]).astype(np.float32), frame=FRAME, valid=np.stack([x['valid'] for x in inst]),
        quality=np.stack([x['quality'] for x in inst]), motion=np.stack([x['motion'] for x in inst]),
        held_by=held if held is not None else np.zeros((n, len(t)), np.int8),
        T_rb_obj=np.stack([x['T_rb_obj'] for x in inst]).astype(np.float32),
        calib_rms_mm=np.array([x['calib_rms_mm'] for x in inst]))
    mocap = [x for x in inst if x['source'] == 'mocap']
    if mocap:
        np.savez_compressed(sd / 'object_markers.npz', **object_markers(s, sd, z, mocap))
    else:
        (sd / 'object_markers.npz').unlink(missing_ok=True)
    om = json.loads((sd / 'object_manifest.json').read_text()) if (sd / 'object_manifest.json').is_file() else {}
    pct = lambda m: round(100 * float(np.mean(m)), 2)  # noqa: E731
    meta = dict(
        session=s.rel, generated_at_utc=datetime.now(timezone.utc).isoformat(), generated_by='robomocap.export.objects',
        frame=FRAME, grid='body grid (smplx.npz t / frame_index)',
        held_by='from mocap hands' if held is not None else 'not computed',
        instances=[dict(name=x['name'], object_type=x['object_type'], source=x['source'], pose_frame=x['pose_frame'],
                        mesh=x['mesh'] or None, calibration=None if x['calib_instance'] is None else
                        dict(instance=x['calib_instance'], rms_mm=round(x['calib_rms_mm'], 2)),
                        valid_pct=pct(x['valid']), verified_pct=pct(x['quality'] == 1) if x['source'] == 'mocap' else None,
                        moving_pct=pct(x['motion'] == 2), vision_source=x.get('vision_source')) for x in inst],
        absent=absent,
        object_list=dict(status=om.get('status'), notes=om.get('notes'),
                         declared=(om.get('raw_manifest') or {}).get('declared'),
                         listed=[dict(name=o.get('name'), object=o.get('object'), source=o.get('source'),
                                      needs_video_check=o.get('needs_video_check', False)) for o in om.get('objects', [])]),
        notes=notes)
    (sd / 'objects.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False) + '\n')
    return f'{n} instances ({len(mocap)} mocap)'


def run_session(args):
    data, rel, work, priors, a = args
    s, sd = Session(Path(data), rel), Path(work) / rel
    if not (sd / 'mocap_zup.npz').is_file():
        return rel, 'not canonicalised'
    obj_dir = obj_root(data)
    index = json.loads((obj_dir / 'index.json').read_text())
    write_manifest(s, sd, index, priors, a)
    rows = clean_session(s, sd, a.tol_mm, a.cluster_mm)
    err = [r['error'] for r in rows if 'error' in r]
    if err:
        return rel, err[0]
    if (sd / 'mocap_objects_clean.npz').is_file():
        apply_session(sd, index, load_calib(Path(data), Path(work)), obj_dir, a.match_mm, a.carry_speed)
    return rel, export(s, sd, index, obj_dir, not a.no_held)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['run', 'calibrate'])
    ap.add_argument('patterns', nargs='*')
    ap.add_argument('--data', type=Path, default=paths.DATA)
    ap.add_argument('--work', type=Path, default=paths.WORK)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--no-held', action='store_true', help='skip held_by (needs robomocap.objects)')
    ap.add_argument('--no-priors', action='store_true', help='keep the declared object list for takes without rigid bodies')
    ap.add_argument('--prior-sure', type=float, default=0.8)
    ap.add_argument('--prior-maybe', type=float, default=0.2)
    ap.add_argument('--prior-min', type=int, default=3)
    ap.add_argument('--tol-mm', type=float, default=10.)
    ap.add_argument('--cluster-mm', type=float, default=20.)
    ap.add_argument('--rest-s', type=float, default=2.)
    ap.add_argument('--marker-radius-mm', type=float, default=8.)
    ap.add_argument('--max-rms-mm', type=float, default=4.)
    ap.add_argument('--layout-mm', type=float, default=4., help='marker layouts closer than this are one object')
    ap.add_argument('--agree-mm', type=float, default=10., help='independent rest windows must agree within this')
    ap.add_argument('--match-mm', type=float, default=5.)
    ap.add_argument('--carry-speed', type=float, default=.05)
    a = ap.parse_args()
    if a.cmd == 'calibrate':
        calibrate(a)
        return 0
    data, work = a.data.resolve(), a.work.resolve()
    rels = discover(data, a.patterns)
    index = json.loads((obj_root(data) / 'index.json').read_text())
    priors = None if a.no_priors else primitive_priors(data, index)
    counts = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for rel, msg in ex.map(run_session, [(str(data), r, str(work), priors, a) for r in rels], chunksize=2):
            key = 'exported' if 'instances' in msg else msg.split(' (')[0]
            counts[key] = counts.get(key, 0) + 1
            print(f'  {rel:52} {msg}', flush=True)
    print(f'{len(rels)} sessions: {counts}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
