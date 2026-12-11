import numpy as np

class FlatPanel:

    def __init__(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray):
        """
        A planar quadrilateral defined by four corner points in 3D space.
        The points should be ordered in counter-clockwise order
        when viewed from the outside surface (the normal is pointing there).
        """
        if p1.shape == (3,):
            self.p1 = np.array(p1)
        else:
            raise ValueError("p1 must be a 3D point - (3,) numpy array")
        if p2.shape == (3,):
            self.p2 = np.array(p2)
        else:
            raise ValueError("p2 must be a 3D point - (3,) numpy array")
        if p3.shape == (3,):
            self.p3 = np.array(p3)
        else:
            raise ValueError("p3 must be a 3D point - (3,) numpy array")
        if p4.shape == (3,):
            self.p4 = np.array(p4)
        else:
            raise ValueError("p4 must be a 3D point - (3,) numpy array")
        self.points = [self.p1, self.p2, self.p3, self.p4]
        # Triangulate the convex panel from the vertex average to each edge.
        center_estimate = np.mean(self.points, axis=0)
        area = 0.0
        first_moment = np.zeros(3)
        for i in range(4):
            start, end = self.points[i], self.points[(i + 1) % 4]
            triangle_area = 0.5 * np.linalg.norm(np.cross(start - center_estimate, end - center_estimate))
            if triangle_area == 0:
                raise ValueError("panel has zero length edge or is degenerate")
            triangle_center = (center_estimate + start + end) / 3
            area += triangle_area
            first_moment += triangle_area * triangle_center
        self.area = area
        self.center = first_moment / area
        # compute normal
        self.normal = np.cross(self.p1 - self.center, self.p2 - self.center)
        self.normal /= np.linalg.norm(self.normal)
        self._sanity_check()
        # compute edge properties
        self.edge_lengths = []
        self.edge_tangents = []
        self.edge_outwards = []
        for i in range(4):
            start, end = self.points[i], self.points[(i + 1) % 4]
            edge = end - start
            length = np.linalg.norm(edge)
            self.edge_lengths.append(length)
            tangent = edge / length
            self.edge_tangents.append(tangent)
            outward = np.cross(tangent, self.normal)
            self.edge_outwards.append(outward)

    def report(self):
        print(f"Panel corners: {self.p1}, {self.p2}, {self.p3}, {self.p4}")
        print(f"Panel center: {self.center}")
        print(f"Panel normal: {self.normal}")
        print(f"Panel area: {self.area}")

    def _sanity_check(self):
        # check planarity
        for i, p in enumerate(self.points):
            if abs(np.dot(p - self.center, self.normal)) > 1e-6*np.sqrt(self.area):
                self.report()
                raise ValueError(f"Point {i} is not in the plane of the panel.")
        # check for zero-length edges
        e_vecs = []
        for i in range(4):
            edge = self.points[(i+1) % 4] - self.points[i]
            length = np.linalg.norm(edge)
            if length < 1e-3*np.sqrt(self.area):
                self.report()
                raise ValueError(f"near degenerate edge from P({i}) to P({(i+1) % 4})")
            e_vecs.append(edge/length)
        # compute edge-to-edge turning angles
        angles = []
        for i in range(4):
            cross_vec = np.dot(self.normal, np.cross(e_vecs[i], e_vecs[(i+1) % 4]))
            dot_vec = np.dot(e_vecs[i], e_vecs[(i+1) % 4])
            turn_angle = np.arctan2(cross_vec, dot_vec)         # range (-pi, pi]
            angles.append(turn_angle)
        angles = np.array(angles)
        # check convexity
        if np.any(angles < 0):
            self.report()
            print(f'angles: {angles}')
            for k in range(4):
                print(list(e_vecs[k]))
            raise ValueError(f"panel is not convex")
        if np.any(angles > np.pi):
            self.report()
            print(f'angles: {angles}')
            for k in range(4):
                print(list(e_vecs[k]))
            raise ValueError(f"panel is not convex or self-intersecting")
        if abs(np.sum(angles) - 2*np.pi) > 1e-6:
            self.report()
            print(f'angles: {angles}')
            for k in range(4):
                print(list(e_vecs[k]))
            raise ValueError(f"panel is degenerate (angle-sum mismatch)")
        
    def one_over_R_integral(self, point: np.ndarray) -> float:
        """Analytically integrate 1/|point-r'| over this convex planar panel [m].

        Coplanar points, including edges and vertices, use the continuous
        limit. Far from the panel, cancellation may reduce accuracy.
        """
        r = np.asarray(point, dtype=float)
        if r.shape != (3,) or not np.all(np.isfinite(r)):
            raise ValueError("point must contain three finite coordinates")

        height = np.dot(r - self.p1, self.normal)
        w = abs(height)
        projection = r - height * self.normal

        # Sum d_e times the integral of 1/R along each edge.
        edge_sum = 0.0
        for i in range(4):
            offset = self.points[i] - projection
            d = np.dot(offset, self.edge_outwards[i])
            s1 = np.dot(offset, self.edge_tangents[i])
            s2 = s1 + self.edge_lengths[i]
            rho = np.hypot(d, w)
            # If d and w both vanish, the entire edge term tends to zero.
            if d != 0 and rho != 0:
                edge_sum += d * (np.arcsinh(s2 / rho) - np.arcsinh(s1 / rho))

        # The solid angle is the sum of those of two triangles. At w=0,
        # w*Omega vanishes even when the projection lies on the panel.
        solid_angle = 0.0
        if w != 0:
            vectors = [p - r for p in self.points]
            vlens = [np.linalg.norm(v) for v in vectors]
            for i in (1, 2):
                v0, v1, v2 = vectors[0], vectors[i], vectors[i + 1]
                l0, l1, l2 = vlens[0], vlens[i], vlens[i + 1]
                numerator = abs(np.dot(v0, np.cross(v1, v2)))
                denominator = (l0*l1*l2 + np.dot(v0, v1)*l2
                               + np.dot(v1, v2)*l0 + np.dot(v2, v0)*l1)
                solid_angle += 2 * np.arctan2(numerator, denominator)

        return edge_sum - w * solid_angle
