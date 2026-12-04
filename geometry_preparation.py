from pathlib import Path

import vtkmodules.all as vtk
from surface_model import SurfaceModel
from volume_model import VolumeModel

GEOMETRY_FILE = Path(__file__).with_name("test_part.stl")


def enable_mouse_over_face_highlight(
    interactor: vtk.vtkRenderWindowInteractor,
    renderer: vtk.vtkRenderer,
    actor: vtk.vtkActor,
    polydata: vtk.vtkPolyData,
) -> None:
    """Highlight the hovered face by changing cell color on mouse move."""
    base_color = (180, 180, 185)
    hover_color = (255, 215, 0)

    cell_colors = vtk.vtkUnsignedCharArray()
    cell_colors.SetName("CellColors")
    cell_colors.SetNumberOfComponents(3)
    cell_count = polydata.GetNumberOfCells()
    cell_colors.SetNumberOfTuples(cell_count)
    for i in range(cell_count):
        cell_colors.SetTuple3(i, *base_color)

    polydata.GetCellData().SetScalars(cell_colors)

    picker = vtk.vtkCellPicker()
    picker.SetTolerance(0.0005)

    state = {"last_cell_id": -1}
    style = interactor.GetInteractorStyle()

    def on_mouse_move(_obj, _event) -> None:
        x, y = interactor.GetEventPosition()
        picker.Pick(x, y, 0, renderer)

        picked_cell_id = -1
        if picker.GetActor() == actor:
            picked_cell_id = picker.GetCellId()

        if picked_cell_id != state["last_cell_id"]:
            last_cell_id = state["last_cell_id"]
            if last_cell_id >= 0:
                cell_colors.SetTuple3(last_cell_id, *base_color)

            if picked_cell_id >= 0:
                cell_colors.SetTuple3(picked_cell_id, *hover_color)

            state["last_cell_id"] = picked_cell_id
            cell_colors.Modified()
            polydata.Modified()
            interactor.GetRenderWindow().Render()

        style.OnMouseMove()

    style.AddObserver("MouseMoveEvent", on_mouse_move)


if __name__ == "__main__":
    part_raw = SurfaceModel.from_file(GEOMETRY_FILE)
    part = SurfaceModel.triangulate_and_clean(part_raw)
    if part is None:
        reason = SurfaceModel.get_last_cleanup_error() or "unknown reason"
        raise RuntimeError(f"Could not produce GMsh-ready model: {reason}")

    is_good, quality_report = part.quality_check()
    SurfaceModel.print_sanity_report(quality_report["topology"])
    print(f"Quality check passed: {is_good}")
    print(f"Degenerate triangles: {quality_report['degenerate_triangles']}")
    print(f"Large-aspect triangles: {quality_report['large_aspect_triangles']}")
    if not is_good:
        raise RuntimeError("Surface quality check failed. See reported metrics above.")

    # Surface rendering (kept for later re-activation)
    # actor = part.to_actor()
    # feature_edge_actor = part.make_feature_edge_actor(color=(1.0, 0.0, 1.0), line_width=4.0)

    volume = VolumeModel.from_surface_model(part)

    # To make internal cell edges visible, render a shrunk-cell wireframe.
    shrink = vtk.vtkShrinkFilter()
    shrink.SetInputData(volume)
    shrink.SetShrinkFactor(0.999)
    shrink.Update()

    volume_mapper = vtk.vtkDataSetMapper()
    volume_mapper.SetInputConnection(shrink.GetOutputPort())

    volume_actor = vtk.vtkActor()
    volume_actor.SetMapper(volume_mapper)
    volume_actor.GetProperty().SetRepresentationToWireframe()
    volume_actor.GetProperty().SetColor(0.15, 0.15, 0.2)
    volume_actor.GetProperty().SetLineWidth(1.0)

    print(
        f"Loaded geometry: {GEOMETRY_FILE} | "
        f"points={part.GetNumberOfPoints()} cells={part.GetNumberOfCells()}"
    )

    feature_refs = part.get_feature_edge_refs()
    print(f"Feature edge refs: {len(feature_refs)}")
    print(
        f"Volume mesh: points={volume.GetNumberOfPoints()} cells={volume.GetNumberOfCells()}"
    )

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(0.12, 0.12, 0.30)
    renderer.AddActor(volume_actor)
    # Surface rendering (kept for later re-activation)
    # renderer.AddActor(actor)
    # if feature_edge_actor is not None:
    #     renderer.AddActor(feature_edge_actor)

    render_window = vtk.vtkRenderWindow()
    render_window.AddRenderer(renderer)
    render_window.SetSize(1400, 900)
    render_window.SetPosition(100, 100)
    render_window.SetWindowName(f"Geometry Viewer - {GEOMETRY_FILE.name}")

    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
    interactor.SetRenderWindow(render_window)

    # Surface rendering (kept for later re-activation)
    # enable_mouse_over_face_highlight(interactor, renderer, actor, part)

    renderer.ResetCamera()
    renderer.SetBackground(0.50, 0.80, 0.90)
    render_window.Render()
    interactor.Initialize()
    interactor.Start()