"""How low the fingers reach, from the arm's model."""

import numpy as np
from scipy.spatial import ConvexHull


class Fingers:
    """How far the lowest point of the fingers hangs below the fingertip point (m). The jaws swing
    on an arc, so half open they reach lower than closed, and a tilted hand lowers one of them."""

    def __init__(self, fk):
        self.fk, self.ends = fk, []
        for side in ("left", "right"):
            body = fk.m.body(f"pinc_{side}_finger").id
            for g in np.flatnonzero((fk.m.geom_bodyid == body) & (fk.m.geom_contype > 0)):
                k = fk.m.geom_dataid[g]
                at = fk.m.mesh_vertadr[k]
                points = fk.m.mesh_vert[at : at + fk.m.mesh_vertnum[k]]
                self.ends.append((g, points[ConvexHull(points).vertices]))
        assert self.ends, "no finger shapes in the model"

    def drop(self, q):
        tip = self.fk.tip(q)[2]  # also puts the model in this pose
        d = self.fk.d
        low = min((d.geom_xpos[g][2] + v @ d.geom_xmat[g][6:9]).min() for g, v in self.ends)
        return max(0.0, tip - low)
