"""
mesh_from_step.py — Этап 2: загрузка model.stp и построение Sweep-блока
по методике surface_face_sweep_widget-v18 (Face Patch: 4 угла + сплайны
границы + Coons-патч с точной проекцией наtriangles + выдавливание вглубь).

Работает headless (без интерактивного виджета ПКМ): углы/промежуточные точки
задаются параметрически, все вычислительные ядра v18 используются как есть.
Результат: sweep_block.vtu (hexes) + patch_surface.vtu.
"""
import os
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
os.environ.setdefault("DISPLAY", "")

import numpy as np
import pyvista as pv
import vtk
import warnings

import sw18_module as sw


# ---------- tessellation STEP -> PolyData (OCP BRepMesh, точная сетка) ----------
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_ShapeEnum
from OCP.TopoDS import TopoDS
from OCP.BRep import BRep_Tool
from OCP.Mesh import Mesh_Builder


def _face_to_polydata(face):
    """TopoDS_Face (уже тесселирован) -> vtkPolyData с меткой FaceId."""
    builder = Mesh_Builder()
    exp = TopExp_Explorer(face, TopAbs_ShapeEnum.TopAbs_TRIANGLE)
    while exp.More():
        builder.Add(TopoDS.Face_s(exp.Current()))
        exp.Next()
    n_tri = builder.NbTriangles()
    n_nodes = builder.NbNodes()
    if n_tri == 0:
        return None
    vtk_pts = vtk.vtkPoints()
    vtk_pts.SetNumberOfPoints(n_nodes)
    for i in range(1, n_nodes + 1):
        p = builder.Node(i)
        vtk_pts.SetPoint(i - 1, p.X(), p.Y(), p.Z())
    cells = vtk.vtkCellArray()
    face_ids = vtk.vtkIntArray()
    face_ids.SetName("FaceId")
    for t in range(1, n_tri + 1):
        n1, n2, n3 = builder.Triangle(t)
        tri = vtk.vtkTriangle()
        tri.GetPointIds().SetId(0, n1 - 1)
        tri.GetPointIds().SetId(1, n2 - 1)
        tri.GetPointIds().SetId(2, n3 - 1)
        cells.InsertNextCell(tri)
        face_ids.InsertNextValue(-1)  # заполняется вызывающим
    pd = vtk.vtkPolyData()
    pd.SetPoints(vtk_pts)
    pd.SetPolys(cells)
    return pd, n_tri


def load_step_polydata(path: str, lin_defl: float = 0.05, ang_defl: float = 0.25):
    """Точная тесселяция STEP: facet на каждую CAD-грань, поле FaceId."""
    import cadquery as cq
    solid = cq.importers.importStep(path).val()
    shape = solid.wrapped
    BRepMesh_IncrementalMesh(shape, lin_defl, False, ang_defl, True)
    app = vtk.vtkAppendPolyData()
    faces = solid.Faces()
    for fi, f in enumerate(faces):
        res = _face_to_polydata(f.wrapped)
        if res is None:
            continue
        pd, n_tri = res
        ids = pd.GetCellData().GetArray("FaceId")
        for c in range(n_tri):
            ids.SetValue(c, fi)
        app.AddInputDataObject(pd)
    app.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(app.GetOutput())
    return pv.PolyData(out), faces


def main():
    stp = "model.stp"
    mesh, faces = load_step_polydata(stp)
    mesh = mesh.clean(point_merging=True).triangulate()
    mesh.compute_normals(consistent_normals=True, auto_orient_normals=True, inplace=True)
    print(f"[load] PolyData: points={mesh.n_points}, cells(tri)={mesh.n_cells}")

    # --- соответствие CAD-граней триангуляции: по центрам ячеек ---
    import cadquery as cq
    solid = cq.importers.importStep(stp).val()
    faces = solid.Faces()
    centers = np.asarray(mesh.cell_centers().points)
    blk = np.asarray(mesh.cell_data["BlockId"]) if "BlockId" in mesh.cell_data else None

    face_of_cell = np.full(mesh.n_cells, -1, dtype=int)
    if blk is not None:
        # маппинг: блок vtk -> ближайшая CAD-грань по центру
        from scipy.spatial import cKDTree
        fc = []
        for f in faces:
            bb = f.CenterOfMass()
            fc.append([bb.x(), bb.y(), bb.z()])
        fc = np.array(fc)
        for bi in np.unique(blk):
            sel = blk == bi
            c = centers[sel].mean(axis=0)
            d = np.linalg.norm(fc - c, axis=1)
            fi = int(np.argmin(d))
            face_of_cell[sel] = fi
    kinds = [str(f.geomType()) for f in faces]
    print("[faces]", {i: k for i, k in enumerate(kinds)})

    # --- классификация граней модели ---
    cyl_big = [i for i, f in enumerate(faces) if f.geomType() == "CYLINDER" and abs(f.Area() - 14148.4) < 50]
    tor_faces = [i for i, f in enumerate(faces) if f.geomType() == "TORUS"]
    assert cyl_big, "Не найдена боковая поверхность C1"
    F1 = cyl_big[0]
    print(f"[select] C1 side face idx={F1}, торы: {tor_faces}")

    # Виртуальный widget: конструктор Plotter может требовать рендер; off-screen безопасен
    w = sw.FacePatchSweepWidget.__new__(sw.FacePatchSweepWidget)
    # минимальная инициализация без GUI
    w.mesh = mesh
    if "Normals" not in w.mesh.point_data:
        w.mesh.compute_normals(consistent_normals=True, auto_orient_normals=True, inplace=True)
    w.projector = sw.ExactSurfaceProjector(w.mesh)
    w.snap_tol = 1.2
    w.snap_mode = "SURFACE_ONLY"
    w.corner_points = []
    w.mid_points = [[], [], [], []]
    w.seg_counts = [[16], [12], [16], [12]]
    w.internal_splines = []
    w.active_internal_idx = None
    w.spline_bias = 1.0
    w.ortho_enabled = True
    w.ortho_iters = 14
    w.ortho_step = 0.22
    w.ortho_smooth = 0.12
    w.ortho_max_move = 0.20
    w.ortho_max_w = 4.0
    w.ortho_guard = 2.0
    w.ortho_score_w = 0.35
    w.ortho_jit_w = 0.5
    w.ortho_jit_guard = 1.5
    w.equipart = 0.7
    w.max_layer_turn = 12.0
    w.plane_snap_enabled = True
    w.plane_snap_tol = 1.0
    w.limit_planes = w._detect_limit_planes()
    print(f"[planes] обнаружено опорных плоскостей: {len(w.limit_planes)}")
    for pl in w.limit_planes:
        print(f"   n={np.round(pl.normal,3)} d={pl.d:.2f} area={pl.area:.0f}")
    w._patch_cache_key = None
    w._patch_cache_val = None
    w._boundary_cache = None
    w.block_height = 3.0
    w.n_h = 4
    w.depth_bias = 1.25

    # --- Face Patch на боковой поверхности C1: кольцо вокруг присоединения C2 ---
    # Углы: (y=-14,z=+14),(y=+14,z=+14),(y=+14,z=-14),(y=-14,z=-14) на цилиндре R=20 (x>0)
    def on_c1(y, z):
        x = np.sqrt(20.0**2 - y**2 - z**2)
        return w.projector.project_single(np.array([x, y, z]))

    corners = [on_c1(-14, 14), on_c1(14, 14), on_c1(14, -14), on_c1(-14, -14)]
    for c in corners:
        w.corner_points.append(c)

    # Промежуточная точка на каждом ребре — «прижать» к зоне тора (перетянуть границу через скругление)
    edge_mid_targets = [
        on_c1(0, 14.0),      # ребро 0: верхняя образующая — к касательной тора
        on_c1(14.0, 0),      # ребро 1: правая
        on_c1(0, -14.0),     # ребро 2: нижняя
        on_c1(-14.0, 0),     # ребро 3: левая
    ]
    # сместим середины чуть наружу (к x большего охвата), чтобы патч покрыл торы:
    # цели задаём на цилиндре R=20 при |y|,|z| <= 14 — уже покрывает зону контакта (y,z ∈ ±12)
    for e in range(4):
        w.mid_points[e].append(edge_mid_targets[e])

    grid, es, dr, cons = w._compute_coons_surface_patch(k_neighbors=16, optimize=True)
    print(f"[patch] узлы {grid.shape[0]}x{grid.shape[1]}, snapped-to-plane границы: "
          f"{int(np.count_nonzero(cons >= 0))}")

    # --- sweep-блок (выдавливание внутрь с трассировкой толщины) ---
    # воспроизводим build_sweep_block без Plotter-акторов
    inward, rcurv = w.projector.get_smooth_inward_normals_and_curvatures_batch(grid.reshape(-1, 3))
    n_u, n_v, _ = grid.shape
    inward = inward.reshape(n_u, n_v, 3)
    for pi in np.unique(cons[cons >= 0]):
        sel = cons == pi
        nrm = w.limit_planes[int(pi)].normal
        d = inward[sel]
        d = d - (d @ nrm)[:, None] * nrm
        nn = np.linalg.norm(d, axis=1)
        good = nn > 0.35
        d[good] /= nn[good, None]
        d[~good] = inward[sel][~good]
        inward[sel] = d
    used = np.unique(cons[cons >= 0])
    safe = w.projector.compute_safe_extrusion_depths_batch(
        grid.reshape(-1, 3), inward.reshape(-1, 3), w.block_height, rcurv).reshape(n_u, n_v)
    lfr = w._compute_graded_layer_fractions(w.n_h, w.depth_bias)
    nodes = np.zeros((n_u, n_v, w.n_h + 1, 3))
    offs = inward * safe[..., None]
    for m, frac in enumerate(lfr):
        nodes[:, :, m, :] = grid + offs * frac
    for m in range(1, w.n_h + 1):
        alpha = 0.35 * (m / w.n_h)
        for _ in range(3):
            L = nodes[:, :, m, :].copy()
            lap = 0.25 * (L[:-2, 1:-1] + L[2:, 1:-1] + L[1:-1, :-2] + L[1:-1, 2:])
            nodes[1:-1, 1:-1, m, :] = (1 - alpha) * L[1:-1, 1:-1] + alpha * lap
        for pi in used:
            sel = cons == pi
            pl = w.limit_planes[int(pi)]
            p = nodes[sel, m, :]
            nodes[sel, m, :] = p - (p @ pl.normal - pl.d)[:, None] * pl.normal
    w._limit_layer_turning(nodes, cons)

    sg = pv.StructuredGrid()
    sg.dimensions = (n_u, n_v, w.n_h + 1)
    jq = None
    for flip in (False, True):
        G = np.ascontiguousarray(nodes[::-1, :, :, :]) if flip else nodes
        sgt = pv.StructuredGrid()
        sgt.dimensions = (n_u, n_v, w.n_h + 1)
        sgt.points = G.reshape(-1, 3, order="F")
        hm = sgt.cast_to_unstructured_grid()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            q = hm.compute_cell_quality(quality_measure="scaled_jacobian")
        jqa = np.asarray(q["CellQuality"])
        if float(np.mean(jqa)) < 0.0:
            continue
        jq = jqa
        nodes_out, hex_mesh = G, hm
        if flip:
            print("[orient] i-axis flipped")
        break
    if jq is None:  # оба варианта не дали mean>0 — берём первый
        G = nodes
        sgt = pv.StructuredGrid(); sgt.dimensions = (n_u, n_v, w.n_h + 1)
        sgt.points = G.reshape(-1, 3, order="F")
        hex_mesh = sgt.cast_to_unstructured_grid()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            jq = np.asarray(hex_mesh.compute_cell_quality("scaled_jacobian")["CellQuality"])
        nodes_out = G
    print(f"[block] hexes={hex_mesh.n_cells}, ScaledJ min={jq.min():.3f} mean={jq.mean():.3f}")

    hex_mesh.cell_data["RegionID"] = np.ones(hex_mesh.n_cells, dtype=np.int32)
    hex_mesh.save("sweep_block.vtu")

    surf = pv.StructuredGrid()
    surf.dimensions = (n_u, n_v, 1)
    surf.points = grid.reshape(-1, 3, order="F")
    surf.save("patch_surface.vtu")
    print("[save] sweep_block.vtu, patch_surface.vtu")

    # контроль: максимальное отклонение узлов блока от поверхности (для поверхностного слоя)
    d_proj = np.linalg.norm(surf.points - w.projector.project_array(surf.points), axis=1)
    print(f"[check] max отклонение узлов патча от CAD-поверхности: {d_proj.max():.4f} мм")


if __name__ == "__main__":
    main()
