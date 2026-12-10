import numpy as np
import scipy.constants as sc

class Wire:
    """
    Straight current-carrying filament between two points.
    all length values are in meters.
    """

    def __init__(self, p1: np.ndarray,  p2: np.ndarray, I: float = 1.0):
        """
        Current I [A] is positive from r1 to r2.
        """
        if p1.shape != (3,):
            raise ValueError("p1 must contain three coordinates")
        if p2.shape != (3,):
            raise ValueError("p2 must contain three coordinates")
        self.p1 = np.array(p1, dtype=np.float64, copy=True)
        self.p2 = np.array(p2, dtype=np.float64, copy=True)
        if np.linalg.norm(self.p2 - self.p1) < 1e-6:
            raise ValueError("p1 and p2 must be distinct")
        self.I = float(I)
        if not np.isfinite(self.I):
            raise ValueError("I must be finite")
        segment = self.p2 - self.p1
        self.length = np.linalg.norm(segment)
        self.u = segment / self.length

    def B_field(self, point):
        """
        Compute the magnetic flux density B [T] ([V s/m²]) at point [m].
        Closed analytic formula for a finite straight filament.
        Observation points on the segment, including endpoints, are excluded.
        """
        r = np.asarray(point, dtype=float)
        if r.shape != (3,) or not np.all(np.isfinite(r)):
            raise ValueError("point must contain three finite coordinates")

        a = np.dot(r - self.p1, self.u)
        b = a - self.length
        rho_vec = (r - self.p1) - a * self.u
        rho = np.linalg.norm(rho_vec)

        if rho <= 1e-6 and -1e-6 <= a <= self.length+1e-6:
            raise ValueError("point must not lie on the wire segment")
        if rho <= 1e-6:
            return np.zeros(3)

        prefactor = np.cross(self.u, rho_vec)
        scale = (a / (rho**2 * np.sqrt(rho**2 + a**2)))
        scale -= (b / (rho**2 * np.sqrt(rho**2 + b**2)))
        
        return sc.mu_0 * self.I * prefactor * scale / (4 * np.pi)