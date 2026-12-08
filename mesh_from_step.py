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
# Примечание по совместимости: в cadquery-ocp >= 7.7 класс Mesh_Builder и метод
# Poly_Triangulation.Nodes() недоступны — используется BRep_Tool.Triangulation_s
# + Node(i)/Triangle(i).
#
# Кроссплатформенный импорт OCP: пакет устанавливается как "cadquery-ocp"
# и импортируется как "OCP". Если его нет — пытаемся "ocp" (bitwheel),
# причём битые сборки (их __init__ сам падает с ModuleNotFoundError)
# тоже корректно перехватываются и приводят к fallback на vtkSTEPReader.
_OCP_OK = False
try:
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location
    _OCP_OK = True
except Exception:
    try:
        from ocp.BRepMesh import BRepMesh_IncrementalMesh
        from ocp.BRep import BRep_Tool
        from ocp.TopLoc import TopLoc_Location
        _OCP_OK = True
    except Exception:
        pass


def _face_to_polydata(face):
    """TopoDS_Face (уже тесселирован) -> vtkPolyData; метку FaceId ставит вызывающий."""
    tri_mesh = BRep_Tool.Triangulation_s(face, TopLoc_Location())
    if tri_mesh is None:
        return None
    n_nodes = tri_mesh.NbNodes()
    n_tri = tri_mesh.NbTriangles()
    if n_tri == 0 or n_nodes == 0:
        return None
    vtk_pts = vtk.vtkPoints()
    vtk_pts.SetNumberOfPoints(n_nodes)
    for i in range(1, n_nodes + 1):
        p = tri_mesh.Node(i)
        vtk_pts.SetPoint(i - 1, p.X(), p.Y(), p.Z())
    cells = vtk.vtkCellArray()
    for t in range(1, n_tri + 1):
        tr = tri_mesh.Triangle(t)
        vt = vtk.vtkTriangle()
        vt.GetPointIds().SetId(0, tr.Value(1) - 1)
        vt.GetPointIds().SetId(1, tr.Value(2) - 1)
        vt.GetPointIds().SetId(2, tr.Value(3) - 1)
        cells.InsertNextCell(vt)
    pd = vtk.vtkPolyData()
    pd.SetPoints(vtk_pts)
    pd.SetPolys(cells)
    ids = vtk.vtkIntArray()
    ids.SetName("FaceId")
    for _ in range(n_tri):
        ids.InsertNextValue(-1)  # заполняется вызывающим
    pd.GetCellData().AddArray(ids)
    return pd, n_tri


def _load_step_vtk(path: str):
    """Fallback без OCP/cadquery: загрузка STEP через VTK + triangle filter, поле FaceId."""
    # В разных сборках VTK STEP-ридер живёт в разных модулях
    reader = None
    for mod_name in ("vtkmodules.vtkio_geometry", "vtkIOGeometry"):
        try:
            mod = __import__(mod_name, fromlist=["vtkSTEPReader"])
            reader = mod.vtkSTEPReader()
            break
        except Exception:
            continue
    if reader is not None:
        reader.SetFileName(path)
        try:
            reader.ReadAsPart()  # отдельные CAD-сущности -> Piece/Block Ids
        except Exception:
            pass
        reader.Update()
        raw = reader.GetOutput()
    else:
        # PyVista может нести свой ридер STEP (через trimesh/occ, если собрано)
        try:
            g = pv.read(path)
            raw = g.extract_polygons().cast_to_polydata() if g.n_cells else None
        except Exception:
            raw = None
        if raw is None or raw.GetNumberOfCells() == 0:
            raise RuntimeError(
                "OCP не установлен и STEP-ридер VTK недоступен. Установите:\n"
                "  python -m pip install cadquery-ocp==7.9.3.1.1")
    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(raw)
    tri.PassVertsOff()
    tri.PassLinesOff()
    tri.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(tri.GetOutput())
    if out.GetNumberOfCells() == 0:
        raise RuntimeError("Тесселяция STEP вернула пустую геометрию")
    # FaceId: из массива поля "Piece Id" / "Block Id", иначе по сегменту ячеек
    fid = None
    for nm in ("Piece Id", "Block Id", "Segment Id"):
        arr = out.GetFieldData().GetArray(nm) if out.GetFieldData() else None
        if arr is not None and arr.GetNumberOfTuples() > 0:
            fid = arr
            break
    ids = vtk.vtkIntArray()
    ids.SetName("FaceId")
    n = out.GetNumberOfCells()
    if fid is not None and fid.GetLength() == n:
        for c in range(n):
            ids.InsertNextValue(int(fid.GetValue(c)))
    else:
        # одна деталь: FaceId=-1 (классификация ниже идёт по триангуляции)
        for c in range(n):
            ids.InsertNextValue(-1)
    out.GetCellData().AddArray(ids)
    return pv.PolyData(out), None


def load_step_polydata(path: str, lin_defl: float = 0.05, ang_defl: float = 0.25):
    """Точная тесселяция STEP: facet на каждую CAD-грань, поле FaceId."""
    if not _OCP_OK:
        print("[load] OCP/cadquery недоступны — fallback: vtkSTEPReader")
        return _load_step_vtk(path)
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


def main(stp: str = "model.stp"):
    import sys
    for a in sys.argv[1:]:
        if a.lower().endswith((".stp", ".step")):
            stp = a
            break
    mesh, faces = load_step_polydata(stp)
    mesh = mesh.clean(point_merging=True).triangulate()
    mesh.compute_normals(consistent_normals=True, auto_orient_normals=True, inplace=True)
    print(f"[load] PolyData: points={mesh.n_points}, cells(tri)={mesh.n_cells}")

    # --- соответствие CAD-граней триангуляции: по центрам ячеек ---
    centers = np.asarray(mesh.cell_centers().points)

    if faces is not None:
        import cadquery as cq  # noqa: F401  (нужен только для ветки OCP)
        blk = np.asarray(mesh.cell_data["BlockId"]) if "BlockId" in mesh.cell_data else None
        face_of_cell = np.full(mesh.n_cells, -1, dtype=int)
        if blk is not None:
            # маппинг: блок vtk -> ближайшая CAD-грань по центру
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
    else:
        # Фallback vtkSTEPReader: CAD-тип граней недоступен — ищем носитель G1
        # геометрически: facet с центрами на цилиндре r=20 (C1), ось OY.
        print("[select] cadquery недоступен — поиск G1 по геометрии триангуляции")

    # Виртуальный widget: конструктор Plotter может требовать рендер; off-screen безопасен
    w = sw.FacePatchSweepWidget.__new__(sw.FacePatchSweepWidget)
    # минимальная инициализация без GUI
    w.mesh = mesh
    if "Normals" not in w.mesh.point_data:
        w.mesh.compute_normals(consistent_normals=True, auto_orient_normals=True, inplace=True)
    # Ограничиваем поверхность-носитель патча гранью G1 (цилиндр C1): иначе
    # проекция узлов у шва x=0 «перескакивает» на противоположную сторону цилиндра
    # (нормали там противоположны) и сетка становится вырожденной.
    cen_all = np.asarray(mesh.cell_centers().points)
    on_g1 = (np.abs(np.linalg.norm(cen_all[:, [0, 2]], axis=1) - 20.0) < 0.3) & \
            (cen_all[:, 1] > -58.5) & (cen_all[:, 1] < 58.5)
    cells_g1 = np.flatnonzero(on_g1)
    # Извлекаем полигоны граней G1 через массивы связности VTK 9.4
    # (GetOffsetsArray/GetConnectivityArray; без устаревшего GetData)
    import vtk.util.numpy_support as vnp
    polys = mesh.GetPolys()
    offsets = vnp.vtk_to_numpy(polys.GetOffsetsArray())      # [0, n0, n0+n1, ...]
    conn = vnp.vtk_to_numpy(polys.GetConnectivityArray())   # flat point ids
    cells_g1_list = []
    for cid in np.flatnonzero(on_g1):
        a, b = int(offsets[cid]), int(offsets[cid + 1])
        cells_g1_list.append(conn[a:b])
    ca = vtk.vtkCellArray()
    for cids in cells_g1_list:
        ca.InsertNextCell(len(cids), cids.astype(np.int64))
    g1_pd = vtk.vtkPolyData()
    g1_pd.SetPoints(mesh.GetPoints())
    g1_pd.SetPolys(ca)
    g1_raw = pv.PolyData(g1_pd)
    g1 = g1_raw.clean(point_merging=True)
    g1.compute_normals(consistent_normals=True, auto_orient_normals=True, inplace=True)
    print(f"[G1] facet гранёного носителя: points={g1.n_points}, tris={g1.n_cells}")
    w.projector = sw.ExactSurfaceProjector(g1)
    w.snap_tol = 1.2
    w.snap_mode = "SURFACE_ONLY"
    w.corner_points = []
    w.mid_points = [[], [], [], []]
    w.seg_counts = [[16], [16], [16], [16]]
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
    # Fallback: носитель G1 — только цилиндр C1 (без торцевых плоскостей PLANE),
    # поэтому автодетект опорных плоскостей пуст. Добавляем торцы модели
    # y=-60/+60 вручную (для снапа границы патча к рёбрам G1|G2, G1|G3).
    if not w.limit_planes:
        for ny, dy in ((-1.0, -60.0), (1.0, 60.0)):
            n = np.array([0.0, ny, 0.0])
            d = dy * ny  # центр масс точек торца на n·x = d
            pts = cen_all[np.abs(cen_all[:, 1] - dy) < 0.5]
            if len(pts) == 0:
                pts = cen_all[(np.abs(np.linalg.norm(cen_all[:, [0, 2]], axis=1) - 20.0) < 0.3) &
                              (np.abs(cen_all[:, 1] - dy) < 2.0)]
            w.limit_planes.append(sw.LimitPlane(n, float(d), pts, area=400.0))
        print(f"[planes] fallback: добавлены торцевые плоскости y=±60")
    print(f"[planes] обнаружено опорных плоскостей: {len(w.limit_planes)}")
    for pl in w.limit_planes:
        print(f"   n={np.round(pl.normal,3)} d={pl.d:.2f} area={pl.area:.0f}")
    w._patch_cache_key = None
    w._patch_cache_val = None
    w._boundary_cache = None
    w.block_height = 3.0
    w.n_h = 4
    w.depth_bias = 1.25

    # --- Face Patch на боковой поверхности C1: квадрат вокруг присоединения C2 ---
    # Геометрия (по факту model.stp): C1 — цилиндр R=20, ось OY; C2 — цилиндр r=10,
    # ось OX (x∈[18.4,50]); тороидальные скругления R2 у C1位于 y=±58 (грани 2,3),
    # зона примыкания C2 к C1 — тор BSPLINE-граней 1/4 в плоскости x≈16.8..22.
    # Патч строится на G1 (x>0) так, чтобы его границы ложились на рёра
    # G1|G2 (y=-58), G1|G3 (y=+58), G1|G4 (x=16.8, z<0), G1|G5 (x=16.8, z>0).
    w._patch_cache_key = None
    w._patch_cache_val = None
    w._boundary_cache = None

    def ring_c1(y, phi):
        """Точка на C1: y вдоль оси, phi — азимут от +OX (x=20cos, z=20sin)."""
        return w.projector.project_single(
            np.array([20.0 * np.cos(phi), y, 20.0 * np.sin(phi)]))

    def ring_bsp(phi):
        """Точка на ребре G1|G4/G5: пересечение C1 (R20) с плоскостью x=16.8."""
        x = 16.8
        rho = np.sqrt(max(20.0**2 - x**2, 0.0))          # 10.91
        return w.projector.project_single(np.array([x, rho * np.cos(phi), rho * np.sin(phi)]))

    Y_E, Y_F = -58.0, 58.0            # рёбра торцевых скруглений C1
    PHI_D = np.arccos(16.8 / 20.0)    # ≈ 0.6067 рад — азимут рёбер G1|G4/G5
    PHI_M = 0.0                       # середина дуги G1|G4 (z=0)
    N_ARC = 7                         # сегментов дуговых рёбер (шаг ~2.6 мм < snap_tol)

    # углы: 0=(yE,phiD) 1=(yF,phiD) 2=(yF,-phiD) 3=(yE,-phiD)  [обход против часовой в (y,phi)]
    corners = [ring_c1(Y_E, PHI_D), ring_c1(Y_F, PHI_D), ring_c1(Y_F, -PHI_D), ring_c1(Y_E, -PHI_D)]
    for c in corners:
        w.corner_points.append(c)

    # Середины рёбер. Нумерация рёбер v18: ребро i идёт от угла i к углу i+1.
    # edge0: 0->1 : y от -58 до +58 при phi=+phiD  (ребро G1|G4, x=16.8, z>0)
    # edge1: 1->2 : phi от +phiD к -phiD при y=+58 (дуга G1|G3)
    # edge2: 2->3 : y от +58 до -58 при phi=-phiD  (ребро G1|G5, x=16.8, z<0)
    # edge3: 3->0 : phi от -phiD к +phiD при y=-58 (дуга G1|G2)
    mids = {
        0: ring_c1(0.0, PHI_D),
        1: ring_c1(Y_F, 0.0),
        2: ring_c1(0.0, -PHI_D),
        3: ring_c1(Y_E, 0.0),
    }
    # ЧИСТЫЙ ПРЯМОУГОЛЬНЫЙ ПАТЧ: ровно одна середина на ребро, без dense-цепочек.
    # Углы лежат точно на пересечениях CAD-рёбер (y=±58 × x=16.8), поэтому границы
    # сплайнов совпадают с рёбрами G1|G2..G5; внутренние узлы проектируются на G1.
    for e in range(4):
        w.mid_points[e].append(mids[e])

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

    jq = None

    def _scaled_jacobian(hm):
        """ScaledJacobian для hex-сетки через vtkMeshQuality (независимо от версии pyvista)."""
        qm = vtk.vtkMeshQuality()
        qm.SetInputDataObject(hm)
        qm.SetHexQualityMeasureToScaledJacobian()
        qm.Update()
        arr = qm.GetOutput().GetCellData().GetArray(0)
        return np.array([arr.GetValue(i) for i in range(arr.GetNumberOfTuples())])

    for flip in (False, True):
        G = np.ascontiguousarray(nodes[::-1, :, :, :]) if flip else nodes
        sgt = pv.StructuredGrid()
        sgt.dimensions = (n_u, n_v, w.n_h + 1)
        sgt.points = G.reshape(-1, 3, order="F")
        hm = sgt.cast_to_unstructured_grid()
        jqa = _scaled_jacobian(hm)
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
        jq = _scaled_jacobian(hex_mesh)
        nodes_out = G
    print(f"[block] hexes={hex_mesh.n_cells}, ScaledJ min={jq.min():.3f} mean={jq.mean():.3f}")

    hex_mesh.cell_data["RegionID"] = np.ones(hex_mesh.n_cells, dtype=np.int32)
    hex_mesh.save("sweep_block.vtu")

    surf = pv.StructuredGrid()
    surf.dimensions = (n_u, n_v, 1)
    surf.points = grid.reshape(-1, 3, order="F")
    # StructuredGrid не сохраняет .vtu — конвертируем в UnstructuredGrid (полигоны)
    surf.cast_to_unstructured_grid().save("patch_surface.vtu")
    print("[save] sweep_block.vtu, patch_surface.vtu")

    # контроль: максимальное отклонение узлов блока от поверхности (для поверхностного слоя)
    d_proj = np.linalg.norm(surf.points - w.projector.project_array(surf.points), axis=1)
    print(f"[check] max отклонение узлов патча от CAD-поверхности: {d_proj.max():.4f} мм")


if __name__ == "__main__":
    main()
