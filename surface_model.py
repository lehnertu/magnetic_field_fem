from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from math import acos, degrees, sqrt
from typing import Optional

import vtkmodules.all as vtk


class SurfaceModel(vtk.vtkPolyData):
    """Surface model wrapper for STL import, cleanup, and sanity checks."""

    POINT_MERGE_TOL_REL = 1e-6
    _last_cleanup_error: str | None = None

    def __init__(self, initial_polydata: Optional[vtk.vtkPolyData] = None) -> None:
        super().__init__()
        self._not_two_neighbor_edge_refs: list[tuple[int, int]] = []
        self._feature_edge_refs: list[tuple[int, int]] = []
        if initial_polydata is not None:
            self.DeepCopy(initial_polydata)

    @classmethod
    def from_stl(cls, stl_path: Path) -> "SurfaceModel":
        """Read an STL file and return a SurfaceModel."""
        stl_path = stl_path.resolve()
        if not stl_path.exists():
            raise FileNotFoundError(f"STL file not found: {stl_path}")

        reader = vtk.vtkSTLReader()
        reader.SetFileName(str(stl_path))
        reader.Update()

        polydata = reader.GetOutput()
        if polydata is None or polydata.GetNumberOfPoints() == 0:
            raise ValueError(f"Failed to read STL or STL is empty: {stl_path}")

        return cls(polydata)

    @classmethod
    def from_file(cls, file_path: Path) -> "SurfaceModel":
        """Read supported geometry formats and return a SurfaceModel."""
        ext = file_path.suffix.lower()
        if ext == ".stl":
            return cls.from_stl(file_path)

        raise ValueError(f"Unsupported geometry format: {file_path.suffix}. Only .stl is supported.")

    @classmethod
    def triangulate_and_clean(
        cls,
        source_model: vtk.vtkPolyData,
        merge_tol_rel: float = POINT_MERGE_TOL_REL,
    ) -> Optional["SurfaceModel"]:
        """Factory utility to build a cleaned model suitable for Gmsh.

        `merge_tol_rel` is a fraction of bounding-box diagonal used for point
        unification. Increase it slightly if the STL has tiny seam gaps.

        Returns `None` when the cleaned model is not Gmsh-ready. In that case,
        call `get_last_cleanup_error()` for a compact reason string.
        """
        triangle_filter = vtk.vtkTriangleFilter()
        triangle_filter.SetInputData(source_model)
        triangle_filter.PassLinesOff()
        triangle_filter.PassVertsOff()
        triangle_filter.Update()

        tri = triangle_filter.GetOutput()
        bounds = tri.GetBounds()
        dx = bounds[1] - bounds[0]
        dy = bounds[3] - bounds[2]
        dz = bounds[5] - bounds[4]
        diag = (dx * dx + dy * dy + dz * dz) ** 0.5
        abs_tol = max(diag * merge_tol_rel, 1e-15)

        clean_filter = vtk.vtkCleanPolyData()
        clean_filter.SetInputData(tri)
        clean_filter.PointMergingOn()
        clean_filter.ToleranceIsAbsoluteOn()
        clean_filter.SetAbsoluteTolerance(abs_tol)
        clean_filter.ConvertLinesToPointsOff()
        clean_filter.ConvertPolysToLinesOff()
        clean_filter.ConvertStripsToPolysOn()
        clean_filter.Update()

        cleaned = cls(clean_filter.GetOutput())
        report = cleaned.sanity_check()
        if report["is_gmsh_ready"]:
            cls._last_cleanup_error = None
            return cleaned

        reasons = cls._gmsh_readiness_failure_reasons(report)
        cls._last_cleanup_error = "; ".join(reasons)
        print(f"Cleanup failed: {cls._last_cleanup_error}")
        return None

    @classmethod
    def get_last_cleanup_error(cls) -> str | None:
        """Return the reason from the last failed `triangulate_and_clean` call."""
        return cls._last_cleanup_error

    @staticmethod
    def _gmsh_readiness_failure_reasons(report: dict) -> list[str]:
        """Create readable reasons why `is_gmsh_ready` is false."""
        reasons: list[str] = []
        if not report.get("is_single_component", False):
            reasons.append(f"connected_components={report.get('connected_components')}")
        if not report.get("has_no_isolated_geometry", False):
            reasons.append(
                f"isolated topology present (verts={report.get('verts')}, lines={report.get('lines')}, strips={report.get('strips')}, isolated_points={report.get('isolated_points')})"
            )
        if not report.get("is_two_manifold_surface", False):
            reasons.append(f"edges_not_two_triangles={report.get('edges_not_two_triangles')}")
        if int(report.get("duplicate_faces", 0)) > 0:
            reasons.append(f"duplicate_faces={report.get('duplicate_faces')}")
        if int(report.get("non_triangle_cells", 0)) > 0:
            reasons.append(f"non_triangle_cells={report.get('non_triangle_cells')}")
        if not reasons:
            reasons.append("unknown cleanup failure")
        return reasons

    def to_actor(self) -> vtk.vtkActor:
        """Create a VTK actor for this surface model."""
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(self)
        mapper.SetScalarModeToUseCellData()
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        return actor

    def export_stl(self, stl_path: Path) -> None:
        """Export the current surface model to an STL file."""
        stl_path = stl_path.resolve()
        if not stl_path.parent.exists():
            stl_path.parent.mkdir(parents=True, exist_ok=True)

        writer = vtk.vtkSTLWriter()
        writer.SetFileName(str(stl_path))
        writer.SetInputData(self)
        if writer.Write() != 1:
            raise RuntimeError(f"Failed to export STL: {stl_path}")

    def get_not_two_neighbor_edge_refs(self) -> list[tuple[int, int]]:
        """Return cached edges that do not have exactly two neighboring triangles."""
        return list(self._not_two_neighbor_edge_refs)

    def get_feature_edge_refs(self) -> list[tuple[int, int]]:
        """Return cached feature/sharp edges as point-id pairs."""
        return list(self._feature_edge_refs)

    def _build_edge_polydata(self, edge_refs: list[tuple[int, int]]) -> vtk.vtkPolyData:
        """Build a line-only PolyData from point-id edge references."""
        edge_poly = vtk.vtkPolyData()
        edge_poly.SetPoints(self.GetPoints())

        lines = vtk.vtkCellArray()
        for p0, p1 in edge_refs:
            line = vtk.vtkLine()
            line.GetPointIds().SetId(0, p0)
            line.GetPointIds().SetId(1, p1)
            lines.InsertNextCell(line)

        edge_poly.SetLines(lines)
        return edge_poly

    def make_feature_edge_actor(
        self,
        color: tuple[float, float, float] = (1.0, 0.0, 1.0),
        line_width: float = 3.0,
    ) -> Optional[vtk.vtkActor]:
        """Create an actor that visualizes sharp/feature edges in a distinct color."""
        edge_refs = self.get_feature_edge_refs()
        if not edge_refs:
            return None

        edge_poly = self._build_edge_polydata(edge_refs)

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(edge_poly)

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        actor.GetProperty().SetLineWidth(line_width)
        actor.GetProperty().SetRenderLinesAsTubes(True)
        return actor

    @staticmethod
    def _triangle_normal(p0: tuple[float, float, float], p1: tuple[float, float, float], p2: tuple[float, float, float]) -> tuple[float, float, float]:
        """Compute normalized triangle normal."""
        ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]

        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx

        n = sqrt(nx * nx + ny * ny + nz * nz)
        if n == 0.0:
            return (0.0, 0.0, 0.0)
        return (nx / n, ny / n, nz / n)

    def extract_feature_edge_refs(self, feature_angle_deg: float = 20.0) -> list[tuple[int, int]]:
        """Extract sharp edges where the dihedral angle exceeds `feature_angle_deg`."""
        edge_to_cells: dict[tuple[int, int], list[int]] = defaultdict(list)
        cell_normals: dict[int, tuple[float, float, float]] = {}

        for cell_id in range(self.GetNumberOfCells()):
            cell = self.GetCell(cell_id)
            if cell.GetNumberOfPoints() != 3:
                continue

            p0_id = cell.GetPointId(0)
            p1_id = cell.GetPointId(1)
            p2_id = cell.GetPointId(2)

            p0 = self.GetPoint(p0_id)
            p1 = self.GetPoint(p1_id)
            p2 = self.GetPoint(p2_id)
            cell_normals[cell_id] = self._triangle_normal(p0, p1, p2)

            for a, b in ((p0_id, p1_id), (p1_id, p2_id), (p2_id, p0_id)):
                edge = (a, b) if a < b else (b, a)
                edge_to_cells[edge].append(cell_id)

        feature_edges: list[tuple[int, int]] = []
        for edge, cells in edge_to_cells.items():
            if len(cells) != 2:
                continue

            n0 = cell_normals.get(cells[0], (0.0, 0.0, 0.0))
            n1 = cell_normals.get(cells[1], (0.0, 0.0, 0.0))
            dot = max(-1.0, min(1.0, n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2]))
            angle = degrees(acos(dot))

            if angle >= feature_angle_deg:
                feature_edges.append(edge)

        self._feature_edge_refs = feature_edges
        return self.get_feature_edge_refs()

    def sanity_check(self) -> dict:
        """Run mesh sanity checks relevant for watertight volume meshing."""
        report: dict[str, int | bool] = {}
        report["points"] = self.GetNumberOfPoints()
        report["cells"] = self.GetNumberOfCells()
        report["verts"] = self.GetNumberOfVerts()
        report["lines"] = self.GetNumberOfLines()
        report["strips"] = self.GetNumberOfStrips()
        report["polys"] = self.GetNumberOfPolys()

        connectivity = vtk.vtkPolyDataConnectivityFilter()
        connectivity.SetInputData(self)
        connectivity.SetExtractionModeToAllRegions()
        connectivity.ColorRegionsOn()
        connectivity.Update()
        report["connected_components"] = connectivity.GetNumberOfExtractedRegions()

        edge_use_count: dict[tuple[int, int], int] = defaultdict(int)
        used_points: set[int] = set()
        face_count: Counter[tuple[int, int, int]] = Counter()
        non_triangle_cells = 0

        num_cells = self.GetNumberOfCells()
        for cell_id in range(num_cells):
            cell = self.GetCell(cell_id)
            npts = cell.GetNumberOfPoints()
            if npts != 3:
                non_triangle_cells += 1
                continue

            p0 = cell.GetPointId(0)
            p1 = cell.GetPointId(1)
            p2 = cell.GetPointId(2)

            used_points.update((p0, p1, p2))
            face_count[tuple(sorted((p0, p1, p2)))] += 1

            for a, b in ((p0, p1), (p1, p2), (p2, p0)):
                edge = (a, b) if a < b else (b, a)
                edge_use_count[edge] += 1

        report["non_triangle_cells"] = non_triangle_cells
        report["isolated_points"] = self.GetNumberOfPoints() - len(used_points)

        not_two_neighbor_edges = sum(1 for c in edge_use_count.values() if c != 2)
        duplicate_faces = sum(1 for c in face_count.values() if c > 1)

        report["edges_not_two_triangles"] = not_two_neighbor_edges
        report["duplicate_faces"] = duplicate_faces

        self._not_two_neighbor_edge_refs = [edge for edge, count in edge_use_count.items() if count != 2]
        self.extract_feature_edge_refs()
        report["not_two_neighbor_edge_refs"] = self.get_not_two_neighbor_edge_refs()
        report["feature_edge_refs"] = self.get_feature_edge_refs()
        report["feature_edges"] = len(report["feature_edge_refs"])

        report["is_single_component"] = report["connected_components"] == 1
        report["is_watertight"] = not_two_neighbor_edges == 0
        report["has_no_isolated_geometry"] = (
            report["isolated_points"] == 0
            and report["lines"] == 0
            and report["verts"] == 0
            and report["strips"] == 0
        )
        report["has_only_polys"] = report["verts"] == 0 and report["lines"] == 0 and report["strips"] == 0
        report["is_two_manifold_surface"] = not_two_neighbor_edges == 0
        report["is_gmsh_ready"] = (
            report["is_single_component"]
            and report["has_no_isolated_geometry"]
            and report["is_two_manifold_surface"]
            and duplicate_faces == 0
            and non_triangle_cells == 0
        )

        return report

    def quality_check(
        self,
        max_aspect_ratio: float = 25.0,
        min_triangle_area_rel: float = 1e-14,
    ) -> tuple[bool, dict]:
        """Run topology + triangle quality checks.

        Returns:
            (`is_good`, `report`)
        """
        topo_report = self.sanity_check()

        bounds = self.GetBounds()
        dx = bounds[1] - bounds[0]
        dy = bounds[3] - bounds[2]
        dz = bounds[5] - bounds[4]
        diag = (dx * dx + dy * dy + dz * dz) ** 0.5
        area_eps = max((diag * diag) * min_triangle_area_rel, 1e-30)

        triangle_cells = 0
        degenerate_triangles = 0
        large_aspect_triangles = 0

        min_area = float("inf")
        max_area = 0.0
        area_sum = 0.0

        min_aspect = float("inf")
        max_aspect = 0.0
        aspect_sum = 0.0
        aspect_count = 0

        for cell_id in range(self.GetNumberOfCells()):
            cell = self.GetCell(cell_id)
            if cell.GetNumberOfPoints() != 3:
                continue

            triangle_cells += 1
            p0 = self.GetPoint(cell.GetPointId(0))
            p1 = self.GetPoint(cell.GetPointId(1))
            p2 = self.GetPoint(cell.GetPointId(2))

            e01 = sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2)
            e12 = sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2 + (p2[2] - p1[2]) ** 2)
            e20 = sqrt((p0[0] - p2[0]) ** 2 + (p0[1] - p2[1]) ** 2 + (p0[2] - p2[2]) ** 2)

            ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
            vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
            cx = uy * vz - uz * vy
            cy = uz * vx - ux * vz
            cz = ux * vy - uy * vx
            area = 0.5 * sqrt(cx * cx + cy * cy + cz * cz)

            min_area = min(min_area, area)
            max_area = max(max_area, area)
            area_sum += area

            if area <= area_eps:
                degenerate_triangles += 1

            shortest = min(e01, e12, e20)
            longest = max(e01, e12, e20)
            aspect = float("inf") if shortest <= 1e-30 else longest / shortest

            if aspect > max_aspect_ratio:
                large_aspect_triangles += 1

            if aspect < float("inf"):
                min_aspect = min(min_aspect, aspect)
                max_aspect = max(max_aspect, aspect)
                aspect_sum += aspect
                aspect_count += 1

        if triangle_cells == 0:
            min_area = 0.0

        if aspect_count == 0:
            min_aspect = 0.0

        mean_area = area_sum / triangle_cells if triangle_cells > 0 else 0.0
        mean_aspect = aspect_sum / aspect_count if aspect_count > 0 else 0.0

        report = {
            "topology": topo_report,
            "triangle_cells": triangle_cells,
            "degenerate_triangles": degenerate_triangles,
            "large_aspect_triangles": large_aspect_triangles,
            "max_aspect_ratio_allowed": max_aspect_ratio,
            "min_triangle_area_eps": area_eps,
            "min_triangle_area": min_area,
            "max_triangle_area": max_area,
            "mean_triangle_area": mean_area,
            "min_aspect_ratio": min_aspect,
            "max_aspect_ratio": max_aspect,
            "mean_aspect_ratio": mean_aspect,
        }

        is_good = (
            bool(topo_report.get("is_gmsh_ready", False))
            and degenerate_triangles == 0
            and large_aspect_triangles == 0
        )
        report["is_good"] = is_good

        return is_good, report

    @staticmethod
    def print_sanity_report(report: dict) -> None:
        """Print a compact, human-readable sanity report."""
        print("\nSurface sanity check")
        print("-" * 60)
        print(f"Points:                 {report['points']}")
        print(f"Cells:                  {report['cells']}")
        print(f"Verts:                  {report['verts']}")
        print(f"Lines:                  {report['lines']}")
        print(f"Strips:                 {report['strips']}")
        print(f"Only polys topology:    {report['has_only_polys']}")
        print(f"Connected components:   {report['connected_components']}")
        print(f"Isolated points:        {report['isolated_points']}")
        print(f"Feature edges (>20°):   {report['feature_edges']}")
        print(f"Edges != 2 triangles:   {report['edges_not_two_triangles']}")
        print(f"Duplicate faces:        {report['duplicate_faces']}")
        print(f"Non-triangle cells:     {report['non_triangle_cells']}")
        print(f"GMsh-ready surface:     {report['is_gmsh_ready']}")
        print("-" * 60)
