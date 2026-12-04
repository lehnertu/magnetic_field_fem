from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

import vtkmodules.all as vtk

from surface_model import SurfaceModel


class VolumeModel(vtk.vtkUnstructuredGrid):
    """Volume tetra mesh generated from a cleaned `SurfaceModel`."""

    def __init__(self, initial_grid: Optional[vtk.vtkUnstructuredGrid] = None) -> None:
        super().__init__()
        if initial_grid is not None:
            self.DeepCopy(initial_grid)

    @classmethod
    def from_surface_model(
        cls,
        surface_model: SurfaceModel,
        element_size: Optional[float] = None,
        surface_angle_deg: float = 40.0,
        curve_angle_deg: float = 180.0,
    ) -> "VolumeModel":
        """Create a tetrahedral volume mesh from a surface model using Gmsh.

        Args:
            surface_model: Input closed surface.
            element_size: Global mesh size target. If None, Gmsh default sizing is used.
            surface_angle_deg: Angle used by `classifySurfaces`.
            curve_angle_deg: Curve extraction angle used by `classifySurfaces`.
        """
        try:
            import gmsh
        except ImportError as exc:
            raise RuntimeError("gmsh Python package is required for volume meshing") from exc

        writer_input = vtk.vtkPolyData()
        writer_input.DeepCopy(surface_model)

        started_here = False
        with tempfile.TemporaryDirectory(prefix="surface_to_volume_") as tmp_dir:
            stl_path = Path(tmp_dir) / "surface_input.stl"
            SurfaceModel(writer_input).export_stl(stl_path)

            if not gmsh.isInitialized():
                gmsh.initialize()
                started_here = True

            try:
                gmsh.option.setNumber("General.Terminal", 0)
                gmsh.clear()
                gmsh.model.add("volume_model")
                gmsh.merge(str(stl_path))

                gmsh.model.mesh.classifySurfaces(
                    surface_angle_deg * 3.141592653589793 / 180.0,
                    True,
                    True,
                    curve_angle_deg * 3.141592653589793 / 180.0,
                )
                gmsh.model.mesh.createGeometry()

                surfaces = gmsh.model.getEntities(2)
                if not surfaces:
                    raise RuntimeError("No surfaces found after STL import/classification")

                surface_tags = [tag for _, tag in surfaces]
                surf_loop = gmsh.model.geo.addSurfaceLoop(surface_tags)
                gmsh.model.geo.addVolume([surf_loop])
                gmsh.model.geo.synchronize()

                if element_size is not None and element_size > 0:
                    points = gmsh.model.getEntities(0)
                    if points:
                        gmsh.model.mesh.setSize(points, element_size)

                gmsh.option.setNumber("Mesh.ElementOrder", 1)
                gmsh.model.mesh.generate(3)

                grid = cls._gmsh_to_vtk_unstructured_grid(gmsh)
            finally:
                if started_here:
                    gmsh.finalize()

        return cls(grid)

    @staticmethod
    def _gmsh_to_vtk_unstructured_grid(gmsh_module) -> vtk.vtkUnstructuredGrid:
        """Convert current Gmsh model mesh into a VTK unstructured tetra grid."""
        node_tags, node_coords, _ = gmsh_module.model.mesh.getNodes()
        if len(node_tags) == 0:
            raise RuntimeError("Gmsh generated no mesh nodes")

        points = vtk.vtkPoints()
        points.SetNumberOfPoints(len(node_tags))

        node_to_pid: dict[int, int] = {}
        for i, node_tag in enumerate(node_tags):
            node_to_pid[int(node_tag)] = i
            points.SetPoint(
                i,
                float(node_coords[3 * i]),
                float(node_coords[3 * i + 1]),
                float(node_coords[3 * i + 2]),
            )

        cell_array = vtk.vtkCellArray()
        elem_types, _, elem_node_tags = gmsh_module.model.mesh.getElements(3)

        tet_count = 0
        for elem_type, connectivity in zip(elem_types, elem_node_tags):
            _, dim, _, num_nodes_per_elem, _, _ = gmsh_module.model.mesh.getElementProperties(elem_type)
            if dim != 3 or num_nodes_per_elem != 4:
                continue

            elem_count = len(connectivity) // num_nodes_per_elem
            for elem_idx in range(elem_count):
                start = elem_idx * num_nodes_per_elem
                n0 = node_to_pid[int(connectivity[start])]
                n1 = node_to_pid[int(connectivity[start + 1])]
                n2 = node_to_pid[int(connectivity[start + 2])]
                n3 = node_to_pid[int(connectivity[start + 3])]

                tet = vtk.vtkTetra()
                tet.GetPointIds().SetId(0, n0)
                tet.GetPointIds().SetId(1, n1)
                tet.GetPointIds().SetId(2, n2)
                tet.GetPointIds().SetId(3, n3)
                cell_array.InsertNextCell(tet)
                tet_count += 1

        if tet_count == 0:
            raise RuntimeError("Gmsh generated no linear tetra elements")

        grid = vtk.vtkUnstructuredGrid()
        grid.SetPoints(points)
        grid.SetCells(vtk.VTK_TETRA, cell_array)
        return grid

    def to_actor(self) -> vtk.vtkActor:
        """Create an actor for the volume mesh (surface rendering of tets)."""
        mapper = vtk.vtkDataSetMapper()
        mapper.SetInputData(self)

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        return actor
