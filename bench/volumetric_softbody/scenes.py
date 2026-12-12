"""Prescribed tetrahedral fixtures. Coordinates in mm here, metres on disk."""
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys

R = 7.37
STEPS = 25


def det(a, b, c, d):
    u, v, w = [[q[i] - a[i] for i in range(3)] for q in (b, c, d)]
    return (u[0] * (v[1]*w[2] - v[2]*w[1]) - u[1] * (v[0]*w[2] - v[2]*w[0])
            + u[2] * (v[0]*w[1] - v[1]*w[0]))


class Volume:
    def __init__(self):
        self.vertices, self.tets = [], []

    def grid(self, body, axes, keep=lambda i, j, k: True):
        ids = {}

        def vertex(ijk):
            if ijk not in ids:
                ids[ijk] = len(self.vertices)
                self.vertices.append((tuple(axis[i] for axis, i in zip(axes, ijk)), body))
            return ids[ijk]

        for cell in itertools.product(*(range(len(axis)-1) for axis in axes)):
            if not keep(*cell):
                continue
            for order in itertools.permutations(range(3)):
                corner = list(cell)
                tet = [vertex(tuple(corner))]
                for axis in order:
                    corner[axis] += 1
                    tet.append(vertex(tuple(corner)))
                if det(*(self.vertices[i][0] for i in tet)) < 0:
                    tet[1], tet[2] = tet[2], tet[1]
                self.tets.append(tet)

    def extract(self, name, deform, label, ratio=None):
        # Cancel shared tet faces. Oriented faces of a positive tetrahedron.
        faces = defaultdict(list)
        edges = set()
        for a, b, c, d in self.tets:
            for face in ((b,c,d), (a,d,c), (a,b,d), (a,c,b)):
                faces[tuple(sorted(face))].append(face)
            edges.update(tuple(sorted(e)) for e in itertools.combinations((a,b,c,d), 2))
        boundary = []
        for pair in faces.values():
            if len(pair) == 1:
                boundary.append(pair[0])
            else:
                assert len(pair) == 2 and any(pair[0] == tuple(reversed(pair[1][i:]+pair[1][:i]))
                                               for i in range(3))
        ids = sorted({v for f in boundary for v in f})
        local = {v: i for i, v in enumerate(ids)}
        directed = Counter((f[i], f[(i+1)%3]) for f in boundary for i in range(3))
        assert all(n == 1 and directed[b,a] == 1 for (a,b), n in directed.items())
        frames = []
        minimum = math.inf
        for t in range(STEPS):
            load = math.sin(math.pi * t / (STEPS-1))**2
            xyz = [deform(*p, body, load) for p, body in self.vertices]
            for tet in self.tets:
                minimum = min(minimum, det(*(xyz[i] for i in tet)))
            frames.append([coord / 1000 for i in ids for coord in xyz[i]])
        assert minimum > 1e-5, (name, minimum)
        return dict(name=name, radius=R/1000, thicknessOverR=ratio,
                    tetCount=len(self.tets), volumeVertices=len(self.vertices),
                    minSixVolumeMM3=minimum, faces=[local[v] for f in boundary for v in f],
                    body=[self.vertices[i][1] for i in ids],
                    patch=[label(*self.vertices[i][0], self.vertices[i][1]) for i in ids],
                    tetEdges=[[local[a], local[b]] for a, b in sorted(edges) if a in local and b in local],
                    frames=frames)


def pinch():
    v = Volume()
    xs = [-16.6,-14.5,-12.4,-7.3,-2.2,0,2.2,7.3,12.4,14.5,16.6]
    v.grid(0, (xs, [-6.3,-2.1,2.1,6.3], [i*4.1 for i in range(10)]),
           lambda i,j,k: k < 2 or i in (0,1,4,5,8,9))

    def lobe(x):
        return -1 if x < -10 else (1 if x > 10 else 0)

    def deform(x,y,z,body,s):
        bend = min(1, max(0, (z-8.2)/23)) ** 1.25
        return (x-s*8.9*bend*lobe(x), y+0.35*s*math.sin(z/10), z*(1-0.28*s))

    def patch(x,y,z,body):
        return 2+lobe(x) if z > 12 else 0

    return v.extract("fold", deform, patch)


def shell(ratio):
    v = Volume()
    t = R*ratio
    xy = [(i-5)*4.23 for i in range(11)]
    zs = [-32,-27,-t,0]
    # Sealed cavity. Both top skins span the indentation footprint.
    v.grid(0, (xy, xy, zs), lambda i,j,k: k != 1 or i in (0,9) or j in (0,9))
    pad = [-8.38,-4.12,0.14,4.40,8.66]
    v.grid(1, (pad, [x+0.53 for x in pad], [12.7,17.1,21.6]))

    def deform(x,y,z,body,s):
        sag = 4.8*s*math.exp(-(x*x+y*y)/230)
        if body == 1:
            return (x,y,z-9.8*s-sag)
        return (x,y,z-sag*max(0, min(1, (z+27)/(27-t))))

    def patch(x,y,z,body):
        if body == 1 and z == 12.7:
            return 6
        if body == 0 and max(abs(x),abs(y)) <= xy[-2]+1e-8:
            if z == 0:
                return 4
            if z == -t:
                return 5
        return 0

    return v.extract("wall_"+str(ratio).replace(".","p"), deform, patch, ratio)


def twist():
    v = Volume()
    for body, cx in enumerate((-13.4,13.4)):
        v.grid(body, ([cx+x for x in (-6,-2,2,6)], [-4.4,0,4.4],
                      [4.2*i for i in range(-5,6)]))

    def deform(x,y,z,body,s):
        sign = 2*body-1
        cx = sign*13.4
        theta = sign*s*(0.37 + 0.92*z/21)
        return (cx-sign*6.05*s + (x-cx)*math.cos(theta)-y*math.sin(theta),
                (x-cx)*math.sin(theta)+y*math.cos(theta)+sign*0.39*s, z*(1-0.08*s))

    return v.extract("twist", deform, lambda *args: 0)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for scene in (pinch(), shell(0.20), shell(0.72), shell(1.35), twist()):
        (out / (scene["name"]+".json")).write_text(json.dumps(scene, separators=(",", ":")))
