"""Live terrain-elevation lookup for Spot.

Spot is a Supervisor, so instead of baking the heightmap into a constant
(which would silently go stale the moment anyone edits the world), we
walk the scene tree once at start-up, pull the *live* ElevationGrid field
values straight out of the running simulation, and work out how the
grid's local frame maps onto world (x, y, z) from the enclosing
Transform's rotation field. From then on, height/slope queries are plain
bilinear interpolation against that live data.
"""

import math


class TerrainGrid:
    def __init__(self, supervisor):
        self.ok = False
        self.heights = []
        self.x_dim = self.z_dim = 0
        self.x_spacing = self.z_spacing = 1.0
        self.t_total = [0.0, 0.0, 0.0]
        self.local_to_world_axis = [0, 1, 2]
        self.local_to_world_sign = [1.0, 1.0, 1.0]
        self.world_to_local_axis = [0, 1, 2]
        self.world_to_local_sign = [1.0, 1.0, 1.0]
        try:
            self._locate(supervisor)
            self.ok = True
        except Exception as exc:
            print("[SPOT] TerrainGrid: could not locate ElevationGrid ({}); "
                  "falling back to flat-ground assumption.".format(exc))

    # ------------------------------------------------------------------
    def _locate(self, supervisor):
        root_children = supervisor.getRoot().getField('children')
        forest_solid = None
        for i in range(root_children.getCount()):
            node = root_children.getMFNode(i)
            name_field = node.getField('name')
            if name_field is not None and name_field.getSFString() == 'uneven forest':
                forest_solid = node
                break
        if forest_solid is None:
            raise RuntimeError("'uneven forest' solid not found")

        t_solid_f = forest_solid.getField('translation')
        r_solid_f = forest_solid.getField('rotation')
        t_solid = t_solid_f.getSFVec3f() if t_solid_f else [0.0, 0.0, 0.0]
        r_solid = r_solid_f.getSFRotation() if r_solid_f else [0.0, 0.0, 1.0, 0.0]

        grid_node = None
        grid_transform = None
        forest_children = forest_solid.getField('children')
        for i in range(forest_children.getCount()):
            child = forest_children.getMFNode(i)
            if child.getTypeName() != 'Transform':
                continue
            shape_children = child.getField('children')
            if shape_children is None:
                continue
            for j in range(shape_children.getCount()):
                shape = shape_children.getMFNode(j)
                geometry_field = shape.getField('geometry')
                if geometry_field is None:
                    continue
                geometry = geometry_field.getSFNode()
                if geometry is not None and geometry.getTypeName() == 'ElevationGrid':
                    grid_node = geometry
                    grid_transform = child
                    break
            if grid_node is not None:
                break
        if grid_node is None:
            raise RuntimeError('ElevationGrid not found under "uneven forest"')

        t_xform_f = grid_transform.getField('translation')
        r_xform_f = grid_transform.getField('rotation')
        t_xform = t_xform_f.getSFVec3f() if t_xform_f else [0.0, 0.0, 0.0]
        r_xform = r_xform_f.getSFRotation() if r_xform_f else [0.0, 0.0, 1.0, 0.0]

        r_solid_m = self._rodrigues(r_solid)
        r_xform_m = self._rodrigues(r_xform)
        r_total = self._matmul(r_solid_m, r_xform_m)
        t_total = [
            t_solid[i] + sum(r_solid_m[i][j] * t_xform[j] for j in range(3))
            for i in range(3)
        ]

        self.x_dim = grid_node.getField('xDimension').getSFInt32()
        self.z_dim = grid_node.getField('zDimension').getSFInt32()
        self.x_spacing = grid_node.getField('xSpacing').getSFFloat()
        self.z_spacing = grid_node.getField('zSpacing').getSFFloat()
        height_field = grid_node.getField('height')
        self.heights = [height_field.getMFFloat(i) for i in range(height_field.getCount())]

        self.t_total = t_total

        # Work out, for each *local* axis (0=x, 1=y/height, 2=z), which
        # *world* axis it lands on (and with what sign) by inspecting the
        # rotation matrix's columns. This world's grid Transform rotates
        # by a multiple of 90 degrees about a body diagonal, so each
        # world axis ends up fed by exactly one local axis.
        self.local_to_world_axis = []
        self.local_to_world_sign = []
        for local_axis in range(3):
            column = [r_total[row][local_axis] for row in range(3)]
            best_row = max(range(3), key=lambda r: abs(column[r]))
            self.local_to_world_axis.append(best_row)
            self.local_to_world_sign.append(1.0 if column[best_row] >= 0 else -1.0)

        self.world_to_local_axis = [None, None, None]
        self.world_to_local_sign = [1.0, 1.0, 1.0]
        for local_axis, world_axis in enumerate(self.local_to_world_axis):
            self.world_to_local_axis[world_axis] = local_axis
            self.world_to_local_sign[world_axis] = self.local_to_world_sign[local_axis]

    @staticmethod
    def _rodrigues(axis_angle):
        x, y, z, angle = axis_angle
        norm = math.sqrt(x * x + y * y + z * z)
        if norm < 1e-9:
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        x, y, z = x / norm, y / norm, z / norm
        c, s = math.cos(angle), math.sin(angle)
        t = 1 - c
        return [
            [c + x * x * t,     x * y * t - z * s, x * z * t + y * s],
            [y * x * t + z * s, c + y * y * t,     y * z * t - x * s],
            [z * x * t - y * s, z * y * t + x * s, c + z * z * t],
        ]

    @staticmethod
    def _matmul(a, b):
        return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    # ------------------------------------------------------------------
    def _world_xy_to_local(self, wx, wy):
        local_for_x = self.world_to_local_axis[0]
        local_for_y = self.world_to_local_axis[1]
        solved = {
            local_for_x: (wx - self.t_total[0]) * self.world_to_local_sign[0],
            local_for_y: (wy - self.t_total[1]) * self.world_to_local_sign[1],
        }
        local_x = solved.get(0, 0.0)
        local_z = solved.get(2, 0.0)
        return local_x, local_z

    def height_at(self, wx, wy):
        """Bilinear-interpolated ground height (world z) at world (x, y)."""
        if not self.ok:
            return 0.0
        local_x, local_z = self._world_xy_to_local(wx, wy)

        fi = local_x / self.x_spacing
        fk = local_z / self.z_spacing
        fi = min(max(fi, 0.0), self.x_dim - 1.0001)
        fk = min(max(fk, 0.0), self.z_dim - 1.0001)
        i0, k0 = int(fi), int(fk)
        i1 = min(i0 + 1, self.x_dim - 1)
        k1 = min(k0 + 1, self.z_dim - 1)
        tx, tz = fi - i0, fk - k0

        def h(i, k):
            return self.heights[k * self.x_dim + i]

        h0 = h(i0, k0) * (1 - tx) + h(i1, k0) * tx
        h1 = h(i0, k1) * (1 - tx) + h(i1, k1) * tx
        local_height = h0 * (1 - tz) + h1 * tz

        local_y_world_axis = self.local_to_world_axis[1]
        if local_y_world_axis == 2:
            return self.t_total[2] + self.local_to_world_sign[1] * local_height
        return self.t_total[2] + local_height

    def slope_at(self, wx, wy, eps=0.3):
        """Finite-difference ground slope (dz/dx, dz/dy) at world (x, y)."""
        if not self.ok:
            return 0.0, 0.0
        h0 = self.height_at(wx, wy)
        hx = self.height_at(wx + eps, wy)
        hy = self.height_at(wx, wy + eps)
        return (hx - h0) / eps, (hy - h0) / eps
