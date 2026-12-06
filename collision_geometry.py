"""
collision_geometry.py -- exact distance between the Panda's collision shapes and a sphere obstacle,
in numpy (no MuJoCo needed). Like MuJoCo, every collision mesh is replaced by its convex hull.

Used to (1) analyse the clearance of the gripper and of the whole arm offline and (2) cross-check
MuJoCo's mj_geomDistance in main.py.
"""
import os
import struct
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull


def _read_mesh(path):
    if path.lower().endswith('.obj'):
        V = [list(map(float, l.split()[1:4])) for l in open(path) if l.startswith('v ')]
        return np.array(V)
    data = open(path, 'rb').read()
    if data[:5] == b'solid' and b'facet' in data[:300]:              # ascii STL
        V = [list(map(float, l.split()[1:4])) for l in data.decode(errors='ignore').splitlines()
             if l.strip().startswith('vertex')]
        return np.array(V)
    n = struct.unpack('<I', data[80:84])[0]                           # binary STL
    rec = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')]))
    return rec['v'].reshape(-1, 3).astype(float)


def _box_vertices(size, pos):
    s = np.array(size); c = np.array(pos)
    return c + np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s


def _point_triangle_dist(P, A, B, C, return_points=False):
    """Distance from one point P (3,) to many triangles (T,3) each; vectorised (Ericson)."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = np.einsum('ij,ij->i', ab, ap), np.einsum('ij,ij->i', ac, ap)
    bp = P - B; d3, d4 = np.einsum('ij,ij->i', ab, bp), np.einsum('ij,ij->i', ac, bp)
    cp = P - C; d5, d6 = np.einsum('ij,ij->i', ab, cp), np.einsum('ij,ij->i', ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    denom = va + vb + vc
    with np.errstate(divide='ignore', invalid='ignore'):
        v = vb / denom; w = vc / denom
    Q = A + ab * v[:, None] + ac * w[:, None]                         # inside the face
    # vertex / edge regions
    m = (d1 <= 0) & (d2 <= 0); Q[m] = A[m]
    m = (d3 >= 0) & (d4 <= d3); Q[m] = B[m]
    m = (d6 >= 0) & (d5 <= d6); Q[m] = C[m]
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t = np.where(m, d1 / np.where(d1 - d3 == 0, 1, d1 - d3), 0); Q[m] = (A + ab * t[:, None])[m]
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t = np.where(m, d2 / np.where(d2 - d6 == 0, 1, d2 - d6), 0); Q[m] = (A + ac * t[:, None])[m]
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    den = (d4 - d3) + (d5 - d6)
    t = np.where(m, (d4 - d3) / np.where(den == 0, 1, den), 0); Q[m] = (B + (C - B) * t[:, None])[m]
    D = np.linalg.norm(Q - P, axis=1)
    return (D, Q) if return_points else D


class PandaCollisionModel:
    """Convex hulls of all collision geoms, grouped by body."""

    def __init__(self, mjcf_path):
        root = ET.parse(mjcf_path).getroot()
        mdir = os.path.join(os.path.dirname(mjcf_path), root.find('compiler').get('meshdir', ''))
        meshes = {}
        for m in root.find('asset').findall('mesh'):
            name = m.get('name') or os.path.splitext(m.get('file'))[0]
            meshes[name] = os.path.join(mdir, m.get('file'))
        pads = {}
        for d in root.iter('default'):
            if d.get('class', '').startswith('fingertip_pad_collision'):
                g = d.find('geom'); pads[d.get('class')] = (list(map(float, g.get('size').split())),
                                                          list(map(float, g.get('pos').split())))
        self.hulls = {}                                               # body -> list of (A, B, C, verts)
        for body in root.iter('body'):
            for g in body.findall('geom'):
                cls = g.get('class', '')
                if cls == 'collision' and g.get('mesh'):
                    V = _read_mesh(meshes[g.get('mesh')])
                elif cls in pads:
                    V = _box_vertices(*pads[cls])
                else:
                    continue
                h = ConvexHull(V)
                T = V[h.simplices]
                self.hulls.setdefault(body.get('name'), []).append((T[:, 0], T[:, 1], T[:, 2], V[h.vertices], h))

    def distances(self, poses, center, radius):
        """Signed distance (m) between each body's hull and the sphere (negative = penetration)."""
        out = {}
        for body, hulls in self.hulls.items():
            if body not in poses:
                continue
            p, R = poses[body]
            c_local = R.T @ (np.asarray(center) - p)                  # sphere centre in the body frame
            dmin = np.inf
            for A, B, C, V, h in hulls:
                inside = np.all(h.equations[:, :3] @ c_local + h.equations[:, 3] <= 0)
                d = -np.min(np.abs(h.equations[:, :3] @ c_local + h.equations[:, 3])) if inside \
                    else _point_triangle_dist(c_local, A, B, C).min()
                dmin = min(dmin, d - radius)
            out[body] = dmin
        return out

