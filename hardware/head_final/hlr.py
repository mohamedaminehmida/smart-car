"""Hidden-line projection of exact solids (OpenCascade HLR) -> 2D polylines for the drawings.

A view is given by N (unit vector from the part TOWARDS the viewer) and X (screen right). Screen up is N x X.
Every 2D coordinate is in millimetres of the part (scale is applied by the sheet).
"""
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

# first-angle (ISO E) views of a part in its working frame (x forward / front of the car, y left, z up)
VIEWS = {
    "front": ((1, 0, 0), (0, 1, 0)),      # seen from the front of the car
    "rear": ((-1, 0, 0), (0, -1, 0)),
    "left": ((0, 1, 0), (-1, 0, 0)),      # seen from the car's LEFT side (+y)
    "right": ((0, -1, 0), (1, 0, 0)),     # seen from the car's RIGHT side (-y)
    "top": ((0, 0, 1), (0, 1, 0)),
    "bottom": ((0, 0, -1), (0, 1, 0)),
}


def iso_view(azim_deg=35.0, elev_deg=25.0):
    a, e = np.radians(azim_deg), np.radians(elev_deg)
    n = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    x = np.cross([0, 0, 1], n)
    x /= np.linalg.norm(x)
    return tuple(n), tuple(x)


def basis(view):
    n, x = (VIEWS[view] if isinstance(view, str) else view)
    n, x = np.asarray(n, float), np.asarray(x, float)
    n /= np.linalg.norm(n)
    x /= np.linalg.norm(x)
    return n, x, np.cross(n, x)


def project(pts, view):
    """3D points (N, 3) -> 2D (N, 2) for that view."""
    _, x, y = basis(view)
    pts = np.atleast_2d(np.asarray(pts, float))
    return np.stack([pts @ x, pts @ y], 1)


def _edges_2d(compound, defl):
    out = []
    if compound is None or compound.IsNull():
        return out
    exp = TopExp_Explorer(compound, TopAbs_EDGE)
    while exp.More():
        e = TopoDS.Edge_s(exp.Current())
        try:
            c = BRepAdaptor_Curve(e)
            d = GCPnts_QuasiUniformDeflection(c, defl)
            if d.IsDone() and d.NbPoints() >= 2:
                pts = [d.Value(i) for i in range(1, d.NbPoints() + 1)]
                out.append(np.array([[q.X(), q.Y()] for q in pts]))
        except Exception:
            pass
        exp.Next()
    return out


def hlr(shape, view, defl=0.01, hidden=True):
    """{"visible": [polylines], "hidden": [polylines]} in view coordinates (mm). shape: cadquery Shape."""
    n, x, _ = basis(view)
    ax = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*n), gp_Dir(*x))
    algo = HLRBRep_Algo()
    algo.Add(shape.wrapped)
    algo.Projector(HLRAlgo_Projector(ax))
    algo.Update()
    algo.Hide()
    h = HLRBRep_HLRToShape(algo)
    vis = _edges_2d(h.VCompound(), defl) + _edges_2d(h.OutLineVCompound(), defl)
    hid = (_edges_2d(h.HCompound(), defl) + _edges_2d(h.OutLineHCompound(), defl)) if hidden else []
    return {"visible": vis, "hidden": hid}


def section_faces(shape, origin, normal, view):
    """Closed polygons (2D, view coordinates) of the cut of `shape` by the plane (for hatching a section view)."""
    import cadquery as cq
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    pl = cq.Face.makePlane(1000, 1000, cq.Vector(*origin), cq.Vector(*normal))
    common = cq.Shape.cast(BRepAlgoAPI_Common(shape.wrapped, pl.wrapped).Shape())
    polys = []
    for f in common.Faces():
        for w in [f.outerWire()] + list(f.innerWires()):
            pts = []
            for e in w.Edges():
                ps = [e.positionAt(t).toTuple() for t in np.linspace(0, 1, 24)]
                if pts and np.linalg.norm(np.subtract(pts[-1], ps[0])) > 1e-3 and np.linalg.norm(np.subtract(pts[-1], ps[-1])) < 1e-3:
                    ps = ps[::-1]
                pts += ps
            polys.append((project(pts, view), w is f.outerWire() or w.isSame(f.outerWire())))
    return common, polys
