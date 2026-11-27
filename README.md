# magnetic_field_FEM

FEM method for the computation of magnetic fields of arbitrary magnet geometries.

## Current capabilities

- Load STL geometry into VTK (`SurfaceModel`)
- Triangulate + clean surface mesh
- Run sanity checks for FEM/Gmsh readiness
- Extract and visualize feature edges
- Interactive VTK window with mouse-over face highlighting

## Requirements

- Python 3.10+
- `vtk`

## Run

From the project folder:

```bash
python3 geometry_preparation.py
```

The script will:

1. Read `test_part.stl`
2. Build a cleaned surface model
3. Verify Gmsh-readiness (single connected, 2-neighbor edges, no isolated topology, no duplicate faces)
4. Open an interactive VTK window and draw detected feature edges

## Notes

- If cleanup cannot produce a Gmsh-ready model, execution stops with a diagnostic reason.
- Feature edge detection threshold is currently configured in `surface_model.py`.
