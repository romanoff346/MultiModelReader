"""
Интерактивный виджет задания проекционной грани (Face Patch) Sweep-блока
на 3D-геометрии и построения регулярной гексаэдральной сетки (Sweep-блока).

Исправлено и оптимизировано (v9):
1. Устранена ошибка `AttributeError: 'vtkPointPicker' object has no attribute 'GetCellId'`:
   в `_on_vtk_right_click` вместо `self.plotter.iren.picker` (который по умолчанию
   является `vtkPointPicker` и не имеет метода `GetCellId()`) теперь создаётся и
   используется выделенный `vtk.vtkCellPicker` с проверкой `GetCellId() >= 0`.
2. Сохранена вся оптимизация скорости из v8:
   - Векторизованная барицентрическая проекция узлов сплайнов и Coons-патча на
     треугольники (NumPy `einsum`, ускорение в 30–50 раз).
   - Аппаратный C++ `vtkStaticCellLocator` для мгновенного Ray-Tracing (контроль
     толщины стенки и защита от выхода за торцы).
   - Двухфазное обновление (`fast_preview=True` во время движения мыши + полный
     пересчёт 3D-блока и Якобиана по `EndInteractionEvent`) и in-place обновление
     геометрии патча без пересоздания VTK-акторов.
3. Геометрия: два полуцилиндра R = 20 мм под углом 45°, скругление R = 5 мм,
   промежуточные контрольные точки на рёбрах, поучастковое разбиение, регулировка
   глубины блока и количества слоёв по глубине.

Зависимости:
    pip install pyvista numpy scipy vtk
"""

import numpy as np
import pyvista as pv
import vtk
import time
import warnings
import faulthandler
import traceback

faulthandler.enable()
from scipy.spatial import cKDTree
from scipy.interpolate import splprep, splev


if hasattr(pv, "set_new_attribute") and not hasattr(pv.Plotter, "pickpoint"):
    try:
        pv.set_new_attribute(pv.Plotter, "pickpoint", None)
    except Exception:
        pass


def create_half_cylinders_fillet_part(
    radius: float = 20.0,
    fillet_radius: float = 5.0,
    angle_deg: float = 45.0,
    length: float = 65.0,
) -> pv.PolyData:
    """
    Создаёт 3D-модель соединения двух полуцилиндров радиусом 20 мм,
    пересекающихся под углом 45 градусов, со скруглением 5 мм между ними.
    """
    theta = np.deg2rad(angle_deg)
    d1 = np.array([1.0, 0.0, 0.0])
    d2 = np.array([np.cos(theta), np.sin(theta), 0.0])

    x_min, x_max = -12.0, length + 8.0
    y_min, y_max = -radius - 8.0, length * np.sin(theta) + radius + 8.0
    z_min, z_max = -4.0, radius + 6.0

    nx, ny, nz = 230, 230, 88
    grid = pv.ImageData(
        dimensions=(nx, ny, nz),
        spacing=(
            (x_max - x_min) / (nx - 1),
            (y_max - y_min) / (ny - 1),
            (z_max - z_min) / (nz - 1),
        ),
        origin=(x_min, y_min, z_min),
    )

    pts = grid.points
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

    t1 = np.clip(x * d1[0] + y * d1[1], 0.0, length)
    dist_cyl1 = np.sqrt((x - t1 * d1[0]) ** 2 + (y - t1 * d1[1]) ** 2 + z**2) - radius

    t2 = np.clip(x * d2[0] + y * d2[1], 0.0, length)
    dist_cyl2 = np.sqrt((x - t2 * d2[0]) ** 2 + (y - t2 * d2[1]) ** 2 + z**2) - radius

    h = np.clip(0.5 + 0.5 * (dist_cyl2 - dist_cyl1) / fillet_radius, 0.0, 1.0)
    dist_filleted_cyls = (
        dist_cyl1 * (1.0 - h)
        + dist_cyl2 * h
        - fillet_radius * h * (1.0 - h)
    )

    u1_raw = x * d1[0] + y * d1[1]
    u2_raw = x * d2[0] + y * d2[1]

    sdf_bottom = -z
    sdf_end1 = u1_raw - length
    sdf_end2 = u2_raw - length
    sdf_start = -np.maximum(u1_raw, u2_raw) - 5.0

    sdf = np.maximum(dist_filleted_cyls, sdf_bottom)
    sdf = np.maximum(sdf, sdf_end1)
    sdf = np.maximum(sdf, sdf_end2)
    sdf = np.maximum(sdf, sdf_start)

    grid.point_data["SDF"] = sdf

    surface = grid.contour(isosurfaces=[0.0], scalars="SDF").extract_surface().triangulate()
    surface = surface.clean(tolerance=1e-4)
    surface = surface.smooth_taubin(n_iter=40, pass_band=0.06)
    surface.compute_normals(consistent_normals=True, auto_orient_normals=True, inplace=True)
    return surface


class ExactSurfaceProjector:
    """
    Высокоскоростной векторизованный проектор точек на треугольную поверхность
    и C++ vtkStaticCellLocator для мгновенного Ray-Tracing.
    """

    def __init__(self, mesh: pv.PolyData):
        self.tri_mesh = mesh if mesh.is_all_triangles else mesh.triangulate()
        self.tri_mesh.compute_normals(
            cell_normals=True,
            point_normals=True,
            consistent_normals=True,
            auto_orient_normals=True,
            inplace=True,
        )

        self.cell_locator = vtk.vtkStaticCellLocator()
        self.cell_locator.SetDataSet(self.tri_mesh)
        self.cell_locator.BuildLocator()

        smoothed = self.tri_mesh.smooth_taubin(n_iter=25, pass_band=0.10)
        smoothed.compute_normals(
            point_normals=True,
            consistent_normals=True,
            auto_orient_normals=True,
            inplace=True,
        )
        self.smooth_normals = smoothed.point_normals.copy()

        curv = np.abs(self.tri_mesh.curvature(curv_type="mean"))
        curv = np.nan_to_num(curv, nan=0.0, posinf=1.0, neginf=0.0)
        self.point_min_radius = np.clip(1.0 / np.maximum(curv, 0.02), 1.5, 50.0)

        self.verts = np.ascontiguousarray(self.tri_mesh.points, dtype=np.float64)
        self.faces = self.tri_mesh.faces.reshape(-1, 4)[:, 1:4]
        self.v0 = self.verts[self.faces[:, 0]]
        self.v1 = self.verts[self.faces[:, 1]]
        self.v2 = self.verts[self.faces[:, 2]]
        self.ab = self.v1 - self.v0
        self.ac = self.v2 - self.v0
        self.centers = (self.v0 + self.v1 + self.v2) / 3.0

        self.center_tree = cKDTree(self.centers)
        self.vert_tree = cKDTree(self.verts)

    @staticmethod
    def _closest_points_on_triangles_vec(
        p: np.ndarray,
        a: np.ndarray,
        ab: np.ndarray,
        ac: np.ndarray,
    ) -> np.ndarray:
        """Полностью векторизованная проекция точек p (N, K, 3) на треугольники (N, K, 3)."""
        b = a + ab
        c = a + ac
        ap = p - a

        d1 = np.einsum("nki,nki->nk", ab, ap)
        d2 = np.einsum("nki,nki->nk", ac, ap)

        bp = p - b
        d3 = np.einsum("nki,nki->nk", ab, bp)
        d4 = np.einsum("nki,nki->nk", ac, bp)

        cp = p - c
        d5 = np.einsum("nki,nki->nk", ab, cp)
        d6 = np.einsum("nki,nki->nk", ac, cp)

        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4

        denom = 1.0 / np.where(np.abs(va + vb + vc) < 1e-18, 1.0, va + vb + vc)
        v_in = vb * denom
        w_in = vc * denom
        res = a + ab * v_in[..., None] + ac * w_in[..., None]

        mask_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
        if np.any(mask_bc):
            denom_bc = (d4 - d3) + (d5 - d6)
            w_bc = np.where(np.abs(denom_bc) < 1e-18, 0.0, (d4 - d3) / denom_bc)
            res = np.where(mask_bc[..., None], b + w_bc[..., None] * (c - b), res)

        mask_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
        if np.any(mask_ac):
            denom_ac = d2 - d6
            w_ac = np.where(np.abs(denom_ac) < 1e-18, 0.0, d2 / denom_ac)
            res = np.where(mask_ac[..., None], a + w_ac[..., None] * ac, res)

        mask_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
        if np.any(mask_ab):
            denom_ab = d1 - d3
            v_ab = np.where(np.abs(denom_ab) < 1e-18, 0.0, d1 / denom_ab)
            res = np.where(mask_ab[..., None], a + v_ab[..., None] * ab, res)

        mask_c = (d6 >= 0.0) & (d5 <= d6)
        if np.any(mask_c):
            res = np.where(mask_c[..., None], c, res)

        mask_b = (d3 >= 0.0) & (d4 <= d3)
        if np.any(mask_b):
            res = np.where(mask_b[..., None], b, res)

        mask_a = (d1 <= 0.0) & (d2 <= 0.0)
        if np.any(mask_a):
            res = np.where(mask_a[..., None], a, res)

        return res

    def project_array(self, pts: np.ndarray, k_neighbors: int = 16) -> np.ndarray:
        """Мгновенная векторизованная проекция массива точек (N, 3) на поверхность."""
        pts_2d = np.ascontiguousarray(np.atleast_2d(pts), dtype=np.float64)
        n_pts = len(pts_2d)
        if n_pts == 0:
            return pts_2d.copy()

        k = min(k_neighbors, len(self.centers))
        _, c_ids = self.center_tree.query(pts_2d, k=k, workers=-1)
        if k == 1:
            c_ids = c_ids[:, None]

        p_exp = pts_2d[:, None, :]
        a_cand = self.v0[c_ids]
        ab_cand = self.ab[c_ids]
        ac_cand = self.ac[c_ids]

        proj_cand = self._closest_points_on_triangles_vec(p_exp, a_cand, ab_cand, ac_cand)
        dist2 = np.sum((p_exp - proj_cand) ** 2, axis=-1)
        best_k = np.argmin(dist2, axis=-1)
        return proj_cand[np.arange(n_pts), best_k]

    def project_single(self, pt: np.ndarray) -> np.ndarray:
        return self.project_array(np.asarray(pt, dtype=np.float64)[None, :], k_neighbors=24)[0]

    def get_smooth_inward_normals_and_curvatures_batch(
        self, surf_pts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        k = min(8, len(self.verts))
        dists, v_ids = self.vert_tree.query(surf_pts, k=k, workers=-1)
        weights = 1.0 / np.maximum(dists, 1e-6) ** 2
        weights /= np.sum(weights, axis=1, keepdims=True)

        n_out = np.sum(self.smooth_normals[v_ids] * weights[..., None], axis=1)
        norms = np.linalg.norm(n_out, axis=1, keepdims=True)
        n_out = np.where(norms > 1e-8, n_out / norms, np.array([[0.0, 0.0, 1.0]]))

        r_curv = np.sum(self.point_min_radius[v_ids] * weights, axis=1)
        return -n_out, r_curv

    def compute_safe_extrusion_depths_batch(
        self,
        surf_pts: np.ndarray,
        inward_dirs: np.ndarray,
        requested_depth: float,
        r_curvs: np.ndarray,
    ) -> np.ndarray:
        n_pts = len(surf_pts)
        safe_depths = np.empty(n_pts, dtype=np.float64)
        max_ray = requested_depth * 3.0 + 25.0

        t = vtk.mutable(0.0)
        x_hit = [0.0, 0.0, 0.0]
        pcoords = [0.0, 0.0, 0.0]
        sub_id = vtk.mutable(0)
        cell_id = vtk.mutable(0)

        for i in range(n_pts):
            p0 = surf_pts[i] + inward_dirs[i] * 0.08
            p1 = surf_pts[i] + inward_dirs[i] * max_ray
            hit = self.cell_locator.IntersectWithLine(
                p0, p1, 1e-5, t, x_hit, pcoords, sub_id, cell_id
            )
            if hit:
                wall_thickness = float(t) * max_ray + 0.08
            else:
                wall_thickness = requested_depth * 0.45

            max_by_thickness = 0.65 * wall_thickness
            max_by_curvature = 0.72 * float(r_curvs[i])
            safe_depths[i] = max(0.25, min(requested_depth, max_by_thickness, max_by_curvature))

        return safe_depths


class LimitPlane:
    # Опорная ограничивающая плоскость детали (торец, низ, стартовая плоскость)
    def __init__(self, normal, d, centers, area):
        self.normal = np.asarray(normal, dtype=np.float64)
        self.d = float(d)
        self.area = float(area)
        self.center_tree = cKDTree(np.asarray(centers, dtype=np.float64))


class InternalSpline:
    # Внутренний сплайн грани. U: left->right (v~const), V: bottom->top (u~const)
    def __init__(self, direction, t_start, t_end, default_count=12):
        self.direction = direction
        self.t_start = float(np.clip(t_start, 0.02, 0.98))
        self.t_end = float(np.clip(t_end, 0.02, 0.98))
        self.mid_points = []
        self.seg_counts = [int(default_count)]
        self.endpoint_widgets = [None, None]
        self.mid_widgets = []

    @property
    def start_curve_name(self):
        return "left" if self.direction == "U" else "bottom"

    @property
    def end_curve_name(self):
        return "right" if self.direction == "U" else "top"


class FacePatchSweepWidget:
    """
    Виджет для рисования контактной грани Sweep-блока на поверхности детали,
    добавления промежуточных контрольных точек на рёбрах, настройки поучасткового
    разбиения и регулировки глубины / числа слоёв по глубине.
    """

    def __init__(self, mesh: pv.PolyData, snap_tolerance: float = 1.2):
        self.mesh = mesh.copy()
        if "Normals" not in self.mesh.point_data:
            self.mesh.compute_normals(consistent_normals=True, auto_orient_normals=True, inplace=True)

        self.projector = ExactSurfaceProjector(self.mesh)
        self.snap_tol = snap_tolerance
        self.snap_mode = "FULL_TOPOLOGY"

        self.corner_points: list[np.ndarray] = []
        self.corner_widgets: list = []

        self.mid_points: list[list[np.ndarray]] = [[], [], [], []]
        self.mid_widgets: list[list] = [[], [], [], []]
        self.seg_counts: list[list[int]] = [[14], [10], [14], [10]]
        self.internal_splines = []
        self.active_internal_idx = None
        self.internal_create_mode = False
        self.pending_internal_anchor = None
        self._boundary_cache = None
        self._patch_dims = None
        self.plane_snap_enabled = True
        self.plane_snap_tol = 1.0
        self.limit_planes = self._detect_limit_planes()
        self.spline_bias = 1.0
        self.ortho_enabled = True
        self.ortho_iters = 14
        self.ortho_step = 0.22
        self.ortho_smooth = 0.12
        self.ortho_max_move = 0.20
        self.ortho_max_w = 4.0
        self.ortho_guard = 2.0
        self.ortho_score_w = 0.35
        self.ortho_jit_w = 0.5
        self.ortho_jit_guard = 1.5
        self.equipart = 0.7
        self._corner_label_actors = []
        self._last_ang_dev = None
        self.max_layer_turn = 12.0
        self._patch_cache_key = None
        self._patch_cache_val = None
        self._hover_key = None
        self._hover_keys = []
        self._hover_A = None
        self._hover_B = None
        self._hover_own = None
        self._seg_actor_map = {}
        self._last_hover_t = 0.0
        self._mouse_down = False

        self.active_edge_idx = 0
        self.active_seg_idx = 0

        self.block_height = 3.5
        self.n_h = 4
        self.depth_bias = 1.25

        self.edge_actors: list = []
        self.patch_mesh_actor = None
        self.patch_grid_cache: pv.StructuredGrid | None = None
        self.block_actor = None
        self.generated_block: pv.UnstructuredGrid | None = None

        self._cell_picker = vtk.vtkCellPicker()
        self._cell_picker.SetTolerance(0.002)

        self._build_feature_trees()

        self.plotter = pv.Plotter(title="Surface Face Patch & Sweep Block Builder v18")
        if hasattr(pv, "set_new_attribute"):
            try:
                pv.set_new_attribute(self.plotter, "pickpoint", None)
            except Exception:
                pass

        self.plotter.add_mesh(
            self.mesh,
            color="lightgray",
            show_edges=False,
            opacity=0.92,
            pickable=True,
        )

        self.edges_mesh = self.mesh.extract_feature_edges(feature_angle=35.0)
        if self.edges_mesh.n_cells > 0:
            self.plotter.add_mesh(
                self.edges_mesh, color="dimgray", line_width=2, pickable=False
            )

        self._setup_ui()

    def _remove_sphere_widget(self, widget):
        if widget is None:
            return
        try:
            widget.Off()
        except Exception:
            pass
        try:
            widget.SetInteractor(None)
        except Exception:
            pass
        if hasattr(self.plotter, "sphere_widgets") and widget in self.plotter.sphere_widgets:
            self.plotter.sphere_widgets.remove(widget)

    def _build_feature_trees(self):
        edges = self.mesh.extract_feature_edges(feature_angle=35.0)
        if edges.n_cells > 0:
            edge_pts = []
            for i in range(edges.n_cells):
                cell_pts = edges.get_cell(i).points
                t = np.linspace(0, 1, 30)[:, None]
                interp = cell_pts[0] * (1 - t) + cell_pts[-1] * t
                edge_pts.append(interp)
            self.edge_points = self.projector.project_array(np.vstack(edge_pts))
            self.edge_tree = cKDTree(self.edge_points)

            self.vertex_points = self.projector.project_array(np.unique(edges.points, axis=0))
            self.vertex_tree = cKDTree(self.vertex_points)
        else:
            self.edge_tree = None
            self.vertex_tree = None

    def snap_point(self, raw_pt: np.ndarray) -> tuple[np.ndarray, str]:
        if self.snap_mode == "FULL_TOPOLOGY" and self.vertex_tree is not None:
            dist_v, idx_v = self.vertex_tree.query(raw_pt)
            if dist_v < self.snap_tol * 1.4:
                return self.vertex_points[idx_v].copy(), "VERTEX"

            dist_e, idx_e = self.edge_tree.query(raw_pt)
            if dist_e < self.snap_tol:
                return self.edge_points[idx_e].copy(), "EDGE"

        exact_pt = self.projector.project_single(raw_pt)
        return exact_pt, "SURFACE"

    def _get_edge_endpoints(self, edge_idx: int) -> tuple[np.ndarray, np.ndarray]:
        p_start = self.corner_points[edge_idx]
        p_end = self.corner_points[(edge_idx + 1) % 4]
        return p_start, p_end

    def _get_edge_control_chain(self, edge_idx: int) -> list[np.ndarray]:
        p_start, p_end = self._get_edge_endpoints(edge_idx)
        return [p_start] + self.mid_points[edge_idx] + [p_end]

    def _resample_curve_to_n_points(self, curve_pts: np.ndarray, target_n: int) -> np.ndarray:
        if len(curve_pts) == target_n:
            return curve_pts.copy()
        diffs = np.linalg.norm(np.diff(curve_pts, axis=0), axis=1)
        cum_len = np.hstack(([0.0], np.cumsum(diffs)))
        total_len = cum_len[-1]
        if total_len < 1e-8:
            return np.repeat(curve_pts[:1], target_n, axis=0)

        u_norm = cum_len / total_len
        u_target = np.linspace(0.0, 1.0, target_n)
        resampled = np.column_stack([
            np.interp(u_target, u_norm, curve_pts[:, dim]) for dim in range(3)
        ])
        projected = self.projector.project_array(resampled, k_neighbors=12)
        projected[0] = curve_pts[0]
        projected[-1] = curve_pts[-1]
        return projected

    def _find_closest_edge_and_segment(self, pt: np.ndarray) -> tuple[int, int, float, np.ndarray]:
        best_edge = 0
        best_seg = 0
        best_dist = np.inf
        best_proj_pt = pt

        for e_idx in range(4):
            _, seg_arrays = self._build_piecewise_edge_spline(e_idx)
            for s_idx, seg_pts in enumerate(seg_arrays):
                a = seg_pts[:-1]
                b = seg_pts[1:]
                ab = b - a
                ab_len2 = np.sum(ab * ab, axis=1)
                t = np.where(
                    ab_len2 < 1e-12,
                    0.0,
                    np.clip(np.sum((pt[None, :] - a) * ab, axis=1) / np.maximum(ab_len2, 1e-12), 0.0, 1.0),
                )
                cands = a + t[:, None] * ab
                dists = np.linalg.norm(cands - pt[None, :], axis=1)
                min_k = int(np.argmin(dists))
                if float(dists[min_k]) < best_dist:
                    best_dist = float(dists[min_k])
                    best_edge = e_idx
                    best_seg = s_idx
                    best_proj_pt = cands[min_k]

        best_proj_pt = self.projector.project_single(best_proj_pt)
        return best_edge, best_seg, best_dist, best_proj_pt

    def _add_corner_point(self, snapped_pt: np.ndarray, snap_type: str):
        snapped_pt = self.projector.project_single(snapped_pt)
        idx = len(self.corner_points)
        self.corner_points.append(snapped_pt)
        self.corner_widgets.append(None)
        self._invalidate_boundary_cache()

        color_map = {"VERTEX": "red", "EDGE": "orange", "SURFACE": "dodgerblue"}

        def on_drag(new_center, point_idx=idx):
            if point_idx >= len(self.corner_points):
                return
            pt, s_type = self.snap_point(np.array(new_center))
            self.corner_points[point_idx] = pt
            self._invalidate_boundary_cache()
            w = self.corner_widgets[point_idx]
            if w is not None:
                w.SetCenter(float(pt[0]), float(pt[1]), float(pt[2]))
                rgb = pv.Color(color_map[s_type]).float_rgb
                if hasattr(w, "GetSphereProperty"):
                    w.GetSphereProperty().SetColor(rgb)
                elif hasattr(w, "GetProperty"):
                    w.GetProperty().SetColor(rgb)
            self.update_projected_face(fast_preview=True)

        def on_drag_end(obj, event):
            self.update_projected_face(fast_preview=False)
            if self.generated_block is not None:
                self.build_sweep_block()

        sphere = self.plotter.add_sphere_widget(
            callback=on_drag,
            center=snapped_pt,
            radius=self.snap_tol * 0.65,
            color=color_map[snap_type],
            interaction_event="always",
        )
        sphere.SetCenter(float(snapped_pt[0]), float(snapped_pt[1]), float(snapped_pt[2]))
        sphere.AddObserver("EndInteractionEvent", on_drag_end)
        self.corner_widgets[idx] = sphere
        self.update_projected_face(fast_preview=False)
        self._update_hud()

    def _insert_intermediate_point(self, edge_idx: int, seg_idx: int, surf_pt: np.ndarray):
        surf_pt = self.projector.project_single(surf_pt)

        old_count = self.seg_counts[edge_idx][seg_idx]
        left_count = max(3, old_count // 2 + 1)
        right_count = max(3, old_count - left_count + 1)

        self.mid_points[edge_idx].insert(seg_idx, surf_pt)
        self.mid_widgets[edge_idx].insert(seg_idx, None)
        self.seg_counts[edge_idx][seg_idx] = left_count
        self.seg_counts[edge_idx].insert(seg_idx + 1, right_count)

        self.active_internal_idx = None
        self.active_edge_idx = edge_idx
        self.active_seg_idx = seg_idx
        self._invalidate_boundary_cache()

        self._rebuild_edge_mid_widgets(edge_idx)
        self._sync_segment_slider()
        self.update_projected_face(fast_preview=False)
        if self.generated_block is not None:
            self.build_sweep_block()
        self._update_hud()

    def _rebuild_edge_mid_widgets(self, edge_idx: int):
        for w in self.mid_widgets[edge_idx]:
            self._remove_sphere_widget(w)
        self.mid_widgets[edge_idx] = [None] * len(self.mid_points[edge_idx])

        for m_idx, pt in enumerate(self.mid_points[edge_idx]):
            pt_surf = self.projector.project_single(pt)
            self.mid_points[edge_idx][m_idx] = pt_surf

            def on_mid_drag(new_center, e_i=edge_idx, m_i=m_idx):
                if m_i >= len(self.mid_points[e_i]):
                    return
                proj_pt = self.projector.project_single(np.array(new_center))
                self.mid_points[e_i][m_i] = proj_pt
                self._invalidate_boundary_cache()
                w = self.mid_widgets[e_i][m_i]
                if w is not None:
                    w.SetCenter(float(proj_pt[0]), float(proj_pt[1]), float(proj_pt[2]))
                self.update_projected_face(fast_preview=True)

            def on_mid_drag_end(obj, event):
                self.update_projected_face(fast_preview=False)
                if self.generated_block is not None:
                    self.build_sweep_block()

            sphere = self.plotter.add_sphere_widget(
                callback=on_mid_drag,
                center=pt_surf,
                radius=self.snap_tol * 0.45,
                color="gold",
                interaction_event="always",
            )
            sphere.SetCenter(float(pt_surf[0]), float(pt_surf[1]), float(pt_surf[2]))
            sphere.AddObserver("EndInteractionEvent", on_mid_drag_end)
            self.mid_widgets[edge_idx][m_idx] = sphere

    def _compute_graded_layer_fractions(self, n_layers: int, bias: float) -> np.ndarray:
        if n_layers <= 1 or abs(bias - 1.0) < 1e-4:
            return np.linspace(0.0, 1.0, n_layers + 1)
        weights = bias ** np.arange(n_layers, dtype=float)
        cum = np.hstack(([0.0], np.cumsum(weights)))
        return cum / cum[-1]

    def set_block_depth(self, depth_mm: float):
        self.block_height = float(np.clip(depth_mm, 0.3, 15.0))
        if hasattr(self, "depth_slider") and self.depth_slider is not None:
            self.depth_slider.GetRepresentation().SetValue(self.block_height)
        if self.generated_block is not None:
            self.build_sweep_block()
        else:
            self._update_hud()

    def set_depth_layers(self, n_layers: int):
        self.n_h = int(np.clip(round(n_layers), 1, 20))
        if hasattr(self, "nh_slider") and self.nh_slider is not None:
            self.nh_slider.GetRepresentation().SetValue(self.n_h)
        if self.generated_block is not None:
            self.build_sweep_block()
        else:
            self._update_hud()

    def toggle_depth_bias(self):
        if abs(self.depth_bias - 1.0) < 0.05:
            self.depth_bias = 1.25
        elif abs(self.depth_bias - 1.25) < 0.05:
            self.depth_bias = 1.50
        else:
            self.depth_bias = 1.0
        if self.generated_block is not None:
            self.build_sweep_block()
        else:
            self._update_hud()

    def export_block(self, filename: str = "sweep_block.vtu"):
        if self.generated_block is None:
            print("[Warning] Build the block first (press B).")
            return
        self.generated_block.save(filename)
        print(f"[OK] Block mesh saved to: {filename}")

    def toggle_snap_mode(self):
        self.snap_mode = (
            "SURFACE_ONLY" if self.snap_mode == "FULL_TOPOLOGY" else "FULL_TOPOLOGY"
        )
        self._update_hud()

    def clear(self):
        for w in self.corner_widgets:
            self._remove_sphere_widget(w)
        self.corner_widgets.clear()
        self.corner_points.clear()

        for e_idx in range(4):
            for w in self.mid_widgets[e_idx]:
                self._remove_sphere_widget(w)
            self.mid_widgets[e_idx].clear()
            self.mid_points[e_idx].clear()

        for sp in self.internal_splines:
            for w in sp.endpoint_widgets + sp.mid_widgets:
                self._remove_sphere_widget(w)
        self.internal_splines.clear()
        self.active_internal_idx = None
        self.pending_internal_anchor = None
        self.internal_create_mode = False
        self._invalidate_boundary_cache()
        self.seg_counts = [[14], [10], [14], [10]]
        self.active_edge_idx = 0
        self.active_seg_idx = 0
        self.generated_block = None
        self._patch_cache_key = None
        self._patch_cache_val = None
        self._hover_key = None
        self._seg_actor_map = {}
        self._hover_A = None
        self._clear_corner_labels()
        self._last_ang_dev = None

        for act in self.edge_actors:
            self.plotter.remove_actor(act)
        self.edge_actors.clear()

        if self.patch_mesh_actor is not None:
            self.plotter.remove_actor(self.patch_mesh_actor)
            self.patch_mesh_actor = None
            self.patch_grid_cache = None
        if self.block_actor is not None:
            self.plotter.remove_actor(self.block_actor)
            self.block_actor = None

        self._sync_segment_slider()
        self._update_hud()

    def _on_vtk_right_click(self, obj, event):
        click_pos = self.plotter.iren.get_event_position()
        self._cell_picker.Pick(click_pos[0], click_pos[1], 0, self.plotter.renderer)
        if self._cell_picker.GetCellId() >= 0:
            picked_pt = self._cell_picker.GetPickPosition()
            self.on_right_click_surface(picked_pt)

    def _setup_ui(self):
        self._update_hud()
        self.plotter.iren.add_observer("RightButtonPressEvent", self._on_vtk_right_click)

        self.plotter.add_key_event("m", self.toggle_snap_mode)
        self.plotter.add_key_event("b", self.build_sweep_block)
        self.plotter.add_key_event("s", lambda: self.export_block("sweep_block.vtu"))
        self.plotter.add_key_event("c", self.clear)
        self.plotter.add_key_event("g", self.toggle_depth_bias)
        self.plotter.add_key_event("i", self.toggle_internal_mode)
        self.plotter.add_key_event("f", self.cycle_active_internal)
        self.plotter.add_key_event("p", self.toggle_plane_snap)
        self.plotter.add_key_event("o", self.toggle_ortho)
        self.plotter.add_key_event("k", self.cycle_spline_bias)
        self.plotter.add_key_event("l", self.cycle_ortho_quality)
        self.plotter.add_key_event("j", self.cycle_ortho_maxweight)
        self.plotter.add_key_event("h", self.cycle_fair_weight)
        self.plotter.add_key_event("e", self.cycle_equipart)
        self.plotter.iren.add_observer("MouseMoveEvent", self._on_mouse_move)
        self.plotter.iren.add_observer("LeftButtonPressEvent", self._on_left_down)
        self.plotter.iren.add_observer("LeftButtonReleaseEvent", self._on_left_up)
        self.plotter.add_key_event("Delete", self.remove_active_internal_spline)
        self.plotter.add_key_event("Escape", self.cancel_pending)

        self.plotter.add_key_event("1", lambda: self.select_edge(0))
        self.plotter.add_key_event("2", lambda: self.select_edge(1))
        self.plotter.add_key_event("3", lambda: self.select_edge(2))
        self.plotter.add_key_event("4", lambda: self.select_edge(3))
        self.plotter.add_key_event("Tab", self.next_segment_on_edge)
        self.plotter.add_key_event("BackSpace", self.remove_last_mid_point_on_active_edge)

        self.plotter.add_key_event("plus", lambda: self.change_active_segment_points(1))
        self.plotter.add_key_event("equal", lambda: self.change_active_segment_points(1))
        self.plotter.add_key_event("minus", lambda: self.change_active_segment_points(-1))

        self.plotter.add_key_event("bracketleft", lambda: self.set_block_depth(self.block_height - 0.5))
        self.plotter.add_key_event("bracketright", lambda: self.set_block_depth(self.block_height + 0.5))
        self.plotter.add_key_event("comma", lambda: self.set_depth_layers(self.n_h - 1))
        self.plotter.add_key_event("period", lambda: self.set_depth_layers(self.n_h + 1))

        self.seg_slider = self.plotter.add_slider_widget(
            callback=lambda val: self.set_active_segment_points(int(round(val))),
            rng=[2, 50],
            value=self.seg_counts[0][0],
            title="Spline Points (Active Seg)",
            pointa=(0.02, 0.12),
            pointb=(0.28, 0.12),
            style="modern",
        )
        self.nh_slider = self.plotter.add_slider_widget(
            callback=lambda val: self.set_depth_layers(int(round(val))),
            rng=[1, 20],
            value=self.n_h,
            title="Depth Layers (N_h)",
            pointa=(0.02, 0.25),
            pointb=(0.28, 0.25),
            style="modern",
        )
        self.depth_slider = self.plotter.add_slider_widget(
            callback=lambda val: self.set_block_depth(float(val)),
            rng=[0.3, 15.0],
            value=self.block_height,
            title="Block Depth (mm)",
            pointa=(0.02, 0.38),
            pointb=(0.28, 0.38),
            style="modern",
        )

    def _invalidate_boundary_cache(self):
        self._boundary_cache = None

    def _detect_limit_planes(self):
        tm = self.projector.tri_mesh
        if tm.n_cells == 0:
            return []
        cn = np.asarray(tm.cell_normals, dtype=np.float64)
        centers = tm.cell_centers().points
        areas = np.asarray(tm.compute_cell_sizes(length=False, area=True, volume=False).cell_data["Area"])
        verts = self.projector.verts
        norm_tree = cKDTree(cn)
        visited = np.zeros(tm.n_cells, dtype=bool)
        planes = []
        for seed in np.argsort(-areas):
            if visited[seed]:
                continue
            cand = np.asarray(norm_tree.query_ball_point(cn[seed], r=0.035), dtype=int)
            cand = cand[~visited[cand]]
            if cand.size < 16:
                visited[seed] = True
                continue
            offs = centers[cand] @ cn[seed]
            srt = np.argsort(offs)
            breaks = np.where(np.diff(offs[srt]) > 0.2)[0] + 1
            for g in np.split(cand[srt], breaks):
                visited[g] = True
                if g.size < 16:
                    continue
                area = float(areas[g].sum())
                if area < 40.0:
                    continue
                n = np.sum(cn[g] * areas[g, None], axis=0)
                nn = np.linalg.norm(n)
                if nn < 1e-12:
                    continue
                n = n / nn
                d = float(np.mean(centers[g] @ n))
                dev = verts @ n - d
                if float(np.mean(dev)) > 0.0:
                    n, d, dev = -n, -d, -dev
                if float(np.max(dev)) > 0.35:
                    continue
                if float(np.max(np.abs(centers[g] @ n - d))) > 0.2:
                    continue
                planes.append(LimitPlane(n, d, centers[g], area))
            visited[cand] = True
        return planes

    @staticmethod
    def _arc_fractions(pts):
        d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.hstack(([0.0], np.cumsum(d)))
        return cum / cum[-1] if cum[-1] > 1e-12 else np.linspace(0.0, 1.0, len(pts))

    @staticmethod
    def _closest_on_polyline(pts, pt):
        a, b = pts[:-1], pts[1:]
        ab = b - a
        l2 = np.sum(ab * ab, axis=1)
        t = np.clip(np.sum((pt[None, :] - a) * ab, axis=1) / np.maximum(l2, 1e-12), 0.0, 1.0)
        cands = a + t[:, None] * ab
        dists = np.linalg.norm(cands - pt[None, :], axis=1)
        k = int(np.argmin(dists))
        fr = FacePatchSweepWidget._arc_fractions(pts)
        return float(dists[k]), float(fr[k] + t[k] * (fr[k + 1] - fr[k])), cands[k]

    def _point_at_fraction(self, pts, t):
        f = self._arc_fractions(pts)
        p = np.array([np.interp(t, f, pts[:, k]) for k in range(3)])
        return self.projector.project_single(p)

    def _resample_at_fractions(self, pts, fracs):
        f = self._arc_fractions(pts)
        out = np.column_stack([np.interp(fracs, f, pts[:, k]) for k in range(3)])
        out = self.projector.project_array(out, k_neighbors=12)
        if fracs[0] <= 1e-12:
            out[0] = pts[0]
        if fracs[-1] >= 1.0 - 1e-12:
            out[-1] = pts[-1]
        return out

    def _build_piecewise_chain_spline(self, chain, counts):
        n_segs = len(chain) - 1
        counts = list(counts)
        if len(counts) != n_segs:
            counts = [10] * n_segs
        segs, full = [], []
        for si in range(n_segs):
            p_a, p_b = chain[si], chain[si + 1]
            n_pts = max(2, int(counts[si]))
            t_g = np.linspace(0.0, 1.0, max(5, min(12, n_pts)))[:, None]
            g = self.projector.project_array(p_a * (1 - t_g) + p_b * t_g, k_neighbors=12)
            g[0], g[-1] = p_a, p_b
            diffs = np.linalg.norm(np.diff(g, axis=0), axis=1)
            g = g[np.hstack(([True], diffs > 1e-6))]
            if len(g) < 2:
                seg = np.repeat(p_a[None, :], n_pts, axis=0)
            else:
                tck, _ = splprep(g.T, s=0, k=min(3, len(g) - 1))
                ev = np.array(splev(np.linspace(0.0, 1.0, n_pts), tck)).T
                seg = self.projector.project_array(ev, k_neighbors=12)
                seg[0], seg[-1] = p_a, p_b
            segs.append(seg)
            full.append(seg if si == 0 else seg[1:])
        return np.vstack(full), segs

    def _build_piecewise_edge_spline(self, edge_idx):
        return self._build_piecewise_chain_spline(self._get_edge_control_chain(edge_idx), self.seg_counts[edge_idx])

    def _get_oriented_boundary_curves(self):
        if self._boundary_cache is not None:
            return self._boundary_cache
        c0, s0 = self._build_piecewise_edge_spline(0)
        c1, s1 = self._build_piecewise_edge_spline(1)
        c2, s2 = self._build_piecewise_edge_spline(2)
        c3, s3 = self._build_piecewise_edge_spline(3)
        curves = {"bottom": c0, "right": c1, "top": c2[::-1].copy(), "left": c3[::-1].copy()}
        self._boundary_cache = (curves, [s0, s1, s2, s3])
        return self._boundary_cache

    def _internal_chain_and_curve(self, sp, curves):
        ps = self._point_at_fraction(curves[sp.start_curve_name], sp.t_start)
        pe = self._point_at_fraction(curves[sp.end_curve_name], sp.t_end)
        full, segs = self._build_piecewise_chain_spline([ps] + sp.mid_points + [pe], sp.seg_counts)
        return full, segs, ps, pe

    @staticmethod
    def _cross_params(a_left, b_right, c_bottom, d_top):
        # v(u)=a+u(b-a), u(v)=c+v(d-c) -> линейная 2x2 система
        denom = 1.0 - (d_top - c_bottom) * (b_right - a_left)
        u = (c_bottom + (d_top - c_bottom) * a_left) / denom
        return float(u), float(a_left + u * (b_right - a_left))

    @staticmethod
    def _monotone_knots(ks):
        arr = np.asarray(ks, dtype=np.float64)
        for k in range(1, len(arr)):
            if arr[k] <= arr[k - 1] + 1e-4:
                arr[k] = arr[k - 1] + 1e-4
        arr = np.clip(arr, 0.0, 1.0)
        arr[0], arr[-1] = 0.0, 1.0
        return arr.tolist()

    def _snap_patch_boundary_to_limit_planes(self, grid):
        n_u, n_v, _ = grid.shape
        cons = np.full((n_u, n_v), -1, dtype=np.int32)
        if not self.plane_snap_enabled or not self.limit_planes:
            return cons
        for idx in [(slice(None), 0), (slice(None), n_v - 1), (0, slice(None)), (n_u - 1, slice(None))]:
            pts = grid[idx].copy()
            best, best_frac = -1, 0.0
            for pi, pl in enumerate(self.limit_planes):
                dc, _ = pl.center_tree.query(pts)
                ok = (np.abs(pts @ pl.normal - pl.d) < self.plane_snap_tol) & (dc < 3.0)
                frac = float(ok.mean())
                if ok[0] and ok[-1] and frac > 0.55 and frac > best_frac:
                    best, best_frac = pi, frac
            if best >= 0:
                pl = self.limit_planes[best]
                p = pts
                for _ in range(3):
                    p = p - (p @ pl.normal - pl.d)[:, None] * pl.normal
                    p = self.projector.project_array(p, k_neighbors=12)
                grid[idx] = p - (p @ pl.normal - pl.d)[:, None] * pl.normal
                cons[idx] = best
        return cons

    def on_right_click_surface(self, picked_pt):
        raw = np.asarray(picked_pt, dtype=np.float64)
        if self.pending_internal_anchor is not None:
            self._finish_internal_spline(raw)
            return
        if self.internal_create_mode:
            self._begin_internal_spline(raw)
            return
        snapped_pt, snap_type = self.snap_point(raw)
        if len(self.corner_points) < 4:
            self._add_corner_point(snapped_pt, snap_type)
            return
        e_idx, s_idx, dist_e, _ = self._find_closest_edge_and_segment(snapped_pt)
        hit = self._find_closest_internal_segment(snapped_pt)
        dist_i = hit[0] if hit is not None else np.inf
        if min(dist_e, dist_i) > self.snap_tol * 5.0:
            print(f"[Hint] RMB closer to a patch edge or internal spline (dist={min(dist_e, dist_i):.2f} mm).")
            return
        if dist_i < dist_e:
            _, k, s_i, proj = hit
            self._insert_internal_mid(k, s_i, proj)
        else:
            self._insert_intermediate_point(e_idx, s_idx, self.projector.project_single(snapped_pt))

    def toggle_internal_mode(self):
        if len(self.corner_points) < 4:
            print("[Hint] Place 4 corner points first, then press I.")
            return
        self.internal_create_mode = not self.internal_create_mode
        self.pending_internal_anchor = None
        print("[Internal] RMB near a boundary edge to start." if self.internal_create_mode else "[Internal] Cancelled.")
        self.update_projected_face(fast_preview=False)
        self._update_hud()

    def cancel_pending(self):
        self.pending_internal_anchor = None
        self.internal_create_mode = False
        self.update_projected_face(fast_preview=False)
        self._update_hud()

    def _begin_internal_spline(self, raw_pt):
        curves, _ = self._get_oriented_boundary_curves()
        best = None
        for name in ("bottom", "top", "left", "right"):
            d, fr, pr = self._closest_on_polyline(curves[name], raw_pt)
            if best is None or d < best[0]:
                best = (d, name, fr, pr)
        dist, name, frac, proj = best
        if dist > self.snap_tol * 5.0:
            print(f"[Internal] Click closer to a boundary edge (dist={dist:.2f} mm). Esc cancels.")
            return
        direction = "V" if name in ("bottom", "top") else "U"
        self.pending_internal_anchor = (direction, name, float(np.clip(frac, 0.02, 0.98)), proj)
        print(f"[Internal] Start on '{name}' t={frac:.2f}. Now RMB near the OPPOSITE edge.")
        self.update_projected_face(fast_preview=False)
        self._update_hud()

    def _finish_internal_spline(self, raw_pt):
        direction, name0, t0, _ = self.pending_internal_anchor
        opp = {"bottom": "top", "top": "bottom", "left": "right", "right": "left"}[name0]
        curves, _ = self._get_oriented_boundary_curves()
        dist, frac, _ = self._closest_on_polyline(curves[opp], raw_pt)
        if dist > self.snap_tol * 6.0:
            print(f"[Internal] Finish near '{opp}' edge (dist={dist:.2f} mm). Esc cancels.")
            return
        t1 = float(np.clip(frac, 0.02, 0.98))
        canon = "bottom" if direction == "V" else "left"
        t_start, t_end = (t0, t1) if name0 == canon else (t1, t0)
        for sp in self.internal_splines:
            if sp.direction == direction and abs(0.5 * (sp.t_start + sp.t_end) - 0.5 * (t_start + t_end)) < 0.02:
                print("[Warning] Very close same-family splines may produce sliver cells.")
        self.internal_splines.append(InternalSpline(direction, t_start, t_end, 12))
        idx = len(self.internal_splines) - 1
        self.pending_internal_anchor = None
        self.internal_create_mode = False
        self.active_internal_idx = idx
        self.active_seg_idx = 0
        self._rebuild_internal_widgets(idx)
        self._sync_segment_slider()
        self.update_projected_face(fast_preview=False)
        if self.generated_block is not None:
            self.build_sweep_block()
        self._update_hud()
        print(f"[OK] Internal spline IS{idx + 1} ({direction}) created.")

    def _rebuild_internal_widgets(self, idx):
        sp = self.internal_splines[idx]
        for w in sp.endpoint_widgets + sp.mid_widgets:
            self._remove_sphere_widget(w)
        sp.endpoint_widgets = [None, None]
        sp.mid_widgets = [None] * len(sp.mid_points)
        curves, _ = self._get_oriented_boundary_curves()
        _, _, p_start, p_end = self._internal_chain_and_curve(sp, curves)
        for which, pt in ((0, p_start), (1, p_end)):
            def on_ep_drag(new_center, s_idx=idx, wch=which):
                if s_idx >= len(self.internal_splines):
                    return
                spx = self.internal_splines[s_idx]
                cvs, _ = self._get_oriented_boundary_curves()
                cname = spx.start_curve_name if wch == 0 else spx.end_curve_name
                _, frac, proj = self._closest_on_polyline(cvs[cname], np.asarray(new_center))
                t = float(np.clip(frac, 0.02, 0.98))
                if wch == 0:
                    spx.t_start = t
                else:
                    spx.t_end = t
                w = spx.endpoint_widgets[wch]
                if w is not None:
                    w.SetCenter(float(proj[0]), float(proj[1]), float(proj[2]))
                self.update_projected_face(fast_preview=True)
            def on_ep_end(obj, event):
                self.update_projected_face(fast_preview=False)
                if self.generated_block is not None:
                    self.build_sweep_block()
            w = self.plotter.add_sphere_widget(callback=on_ep_drag, center=pt, radius=self.snap_tol * 0.5,
                                              color="springgreen", interaction_event="always")
            w.SetCenter(float(pt[0]), float(pt[1]), float(pt[2]))
            w.AddObserver("EndInteractionEvent", on_ep_end)
            sp.endpoint_widgets[which] = w
        for m_idx, pt in enumerate(sp.mid_points):
            p0 = self.projector.project_single(pt)
            sp.mid_points[m_idx] = p0
            def on_mid_drag(new_center, s_idx=idx, m_i=m_idx):
                if s_idx >= len(self.internal_splines):
                    return
                spx = self.internal_splines[s_idx]
                if m_i >= len(spx.mid_points):
                    return
                p = self.projector.project_single(np.asarray(new_center))
                spx.mid_points[m_i] = p
                w = spx.mid_widgets[m_i]
                if w is not None:
                    w.SetCenter(float(p[0]), float(p[1]), float(p[2]))
                self.update_projected_face(fast_preview=True)
            def on_mid_end(obj, event):
                self.update_projected_face(fast_preview=False)
                if self.generated_block is not None:
                    self.build_sweep_block()
            w = self.plotter.add_sphere_widget(callback=on_mid_drag, center=p0, radius=self.snap_tol * 0.45,
                                              color="violet", interaction_event="always")
            w.SetCenter(float(p0[0]), float(p0[1]), float(p0[2]))
            w.AddObserver("EndInteractionEvent", on_mid_end)
            sp.mid_widgets[m_idx] = w

    def _find_closest_internal_segment(self, pt):
        if not self.internal_splines:
            return None
        curves, _ = self._get_oriented_boundary_curves()
        best = None
        for k, sp in enumerate(self.internal_splines):
            _, segs, _, _ = self._internal_chain_and_curve(sp, curves)
            for s_idx, seg_pts in enumerate(segs):
                d, _, pr = self._closest_on_polyline(seg_pts, pt)
                if best is None or d < best[0]:
                    best = (d, k, s_idx, pr)
        return best

    def _insert_internal_mid(self, k, s_idx, pt):
        sp = self.internal_splines[k]
        old = sp.seg_counts[s_idx]
        left = max(3, old // 2 + 1)
        sp.mid_points.insert(s_idx, self.projector.project_single(pt))
        sp.seg_counts[s_idx] = left
        sp.seg_counts.insert(s_idx + 1, max(3, old - left + 1))
        self.active_internal_idx = k
        self.active_seg_idx = s_idx
        self._rebuild_internal_widgets(k)
        self._sync_segment_slider()
        self.update_projected_face(fast_preview=False)
        if self.generated_block is not None:
            self.build_sweep_block()
        self._update_hud()

    def cycle_active_internal(self):
        if not self.internal_splines:
            print("[Hint] No internal splines yet. Press I to create one.")
            return
        k = self.active_internal_idx
        self.active_internal_idx = 0 if k is None else (k + 1 if k + 1 < len(self.internal_splines) else None)
        self.active_seg_idx = 0
        self._sync_segment_slider()
        self.update_projected_face(fast_preview=False)
        self._update_hud()

    def remove_active_internal_spline(self):
        k = self.active_internal_idx
        if k is None or k >= len(self.internal_splines):
            print("[Hint] Select an internal spline with F first, then Delete.")
            return
        sp = self.internal_splines[k]
        for w in sp.endpoint_widgets + sp.mid_widgets:
            self._remove_sphere_widget(w)
        del self.internal_splines[k]
        self.active_internal_idx = None
        self.active_seg_idx = 0
        self._sync_segment_slider()
        self.update_projected_face(fast_preview=False)
        if self.generated_block is not None:
            self.build_sweep_block()
        self._update_hud()

    def toggle_plane_snap(self):
        self.plane_snap_enabled = not self.plane_snap_enabled
        print(f"[PlaneSnap] {'ON' if self.plane_snap_enabled else 'OFF'} (planes: {len(self.limit_planes)})")
        self.update_projected_face(fast_preview=False)
        if self.generated_block is not None:
            self.build_sweep_block()
        self._update_hud()

    def _active_seg_counts(self):
        k = self.active_internal_idx
        if k is not None and k < len(self.internal_splines):
            return self.internal_splines[k].seg_counts
        return self.seg_counts[self.active_edge_idx]

    def select_edge(self, edge_idx):
        self.active_internal_idx = None
        self.active_edge_idx = edge_idx % 4
        self.active_seg_idx = 0
        self._sync_segment_slider()
        self.update_projected_face(fast_preview=False)
        self._update_hud()

    def next_segment_on_edge(self):
        self.active_seg_idx = (self.active_seg_idx + 1) % len(self._active_seg_counts())
        self._sync_segment_slider()
        self.update_projected_face(fast_preview=False)
        self._update_hud()

    def set_active_segment_points(self, n_points):
        counts = self._active_seg_counts()
        counts[min(self.active_seg_idx, len(counts) - 1)] = max(2, int(n_points))
        if self.active_internal_idx is None:
            self._invalidate_boundary_cache()
        self.update_projected_face(fast_preview=False)
        if self.generated_block is not None:
            self.build_sweep_block()
        self._update_hud()

    def change_active_segment_points(self, delta):
        counts = self._active_seg_counts()
        self.set_active_segment_points(max(2, counts[min(self.active_seg_idx, len(counts) - 1)] + delta))
        self._sync_segment_slider()

    def _sync_segment_slider(self):
        if getattr(self, "seg_slider", None) is not None:
            counts = self._active_seg_counts()
            self.seg_slider.GetRepresentation().SetValue(counts[min(self.active_seg_idx, len(counts) - 1)])

    def remove_last_mid_point_on_active_edge(self):
        k = self.active_internal_idx
        if k is not None and k < len(self.internal_splines):
            sp = self.internal_splines[k]
            if not sp.mid_points:
                return
            sp.mid_points.pop()
            c_last = sp.seg_counts.pop()
            sp.seg_counts[-1] += c_last - 1
            self.active_seg_idx = max(0, len(sp.seg_counts) - 1)
            self._rebuild_internal_widgets(k)
        else:
            e = self.active_edge_idx
            if not self.mid_points[e]:
                return
            self.mid_points[e].pop()
            c_last = self.seg_counts[e].pop()
            self.seg_counts[e][-1] += c_last - 1
            self.active_seg_idx = max(0, len(self.seg_counts[e]) - 1)
            self._invalidate_boundary_cache()
            self._rebuild_edge_mid_widgets(e)
        self._sync_segment_slider()
        self.update_projected_face(fast_preview=False)
        if self.generated_block is not None:
            self.build_sweep_block()
        self._update_hud()

    def _patch_key(self):
        parts = [self.spline_bias, self.ortho_enabled, self.ortho_iters,
            self.ortho_step, self.ortho_smooth, self.ortho_max_move,
                self.ortho_max_w, self.ortho_guard, self.ortho_score_w,
                    self.ortho_jit_w, self.ortho_jit_guard, self.equipart,
            self.plane_snap_enabled, self.plane_snap_tol]
        parts.append(np.asarray(self.corner_points, dtype=np.float64).tobytes())
        for e in range(4):
            parts.append(tuple(self.seg_counts[e]))
            parts.append(np.asarray(self.mid_points[e], dtype=np.float64).tobytes())
        for sp in self.internal_splines:
            parts.append((sp.direction, sp.t_start, sp.t_end, tuple(sp.seg_counts)))
            parts.append(np.asarray(sp.mid_points, dtype=np.float64).tobytes())
        return tuple(parts)

    def _build_axis_fractions(self, natives, knots_list):
        n_bands = len(knots_list[0]) - 1
        frac_sets = [self._arc_fractions(c) for c in natives]
        cells = [1] * n_bands
        for f, knots in zip(frac_sets, knots_list):
            for j in range(n_bands):
                cnt = int(np.count_nonzero((f > knots[j] + 1e-9) & (f < knots[j + 1] - 1e-9))) + 1
                cells[j] = max(cells[j], cnt)
        bias = self.spline_bias
        fracs_list = []
        for knots in knots_list:
            fr = [0.0]
            for j in range(n_bands):
                n = cells[j]
                done = False
                if bias > 1.001 and n > 2:
                    i = np.arange(n, dtype=float)
                    di = np.full(n, np.inf)
                    if j > 0:
                        di = np.minimum(di, i)
                    if j < n_bands - 1:
                        di = np.minimum(di, n - 1 - i)
                    if np.isfinite(di).any():
                        w = bias ** np.where(np.isfinite(di), di, 0.0)
                        cum = np.hstack(([0.0], np.cumsum(w)))
                        cum /= cum[-1]
                        fr.extend((knots[j] + (knots[j + 1] - knots[j]) * cum[1:]).tolist())
                        done = True
                if not done:
                    fr.extend(np.linspace(knots[j], knots[j + 1], n + 1)[1:].tolist())
            fracs_list.append(np.asarray(fr))
        return fracs_list, [0] + np.cumsum(cells).tolist(), cells

    @staticmethod
    def _corner_cos_grad(p, a, b):
        u = a - p
        v = b - p
        lu2 = np.maximum(np.sum(u * u, axis=-1), 1e-12)
        lv2 = np.maximum(np.sum(v * v, axis=-1), 1e-12)
        lu = np.sqrt(lu2)
        lv = np.sqrt(lv2)
        c = np.clip(np.sum(u * v, axis=-1) / (lu * lv), -0.999, 0.999)
        return -2.0 * c[..., None] * (
            (u + v) / (lu * lv)[..., None]
            - c[..., None] * (u / lu2[..., None] + v / lv2[..., None])
        )

    @staticmethod
    def _corner_angle_stats(grid):
        P = grid
        def ang(p, a, b):
            u, v = a - p, b - p
            lu = np.linalg.norm(u, axis=-1)
            lv = np.linalg.norm(v, axis=-1)
            c = np.sum(u * v, axis=-1) / np.maximum(lu * lv, 1e-12)
            return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
        a1 = ang(P[:-1, :-1], P[1:, :-1], P[:-1, 1:])
        a2 = ang(P[1:, :-1], P[:-1, :-1], P[1:, 1:])
        a3 = ang(P[1:, 1:], P[:-1, 1:], P[1:, :-1])
        a4 = ang(P[:-1, 1:], P[:-1, :-1], P[1:, 1:])
        dev = np.abs(np.concatenate([a1.ravel(), a2.ravel(), a3.ravel(), a4.ravel()]) - 90.0)
        return float(dev.mean()), float(dev.max())

    def _compute_coons_surface_patch(self, k_neighbors=16, optimize=False):
        if len(self.corner_points) < 4:
            return None
        use_cache = optimize and k_neighbors >= 16
        key = self._patch_key() if use_cache else None
        if use_cache and key == self._patch_cache_key and self._patch_cache_val is not None:
            g, es, dr, cn = self._patch_cache_val
            return g.copy(), es, dr, cn.copy()
        curves, edge_segs = self._get_oriented_boundary_curves()
        keyf = lambda i: 0.5 * (self.internal_splines[i].t_start + self.internal_splines[i].t_end)
        us = sorted([i for i, s in enumerate(self.internal_splines) if s.direction == "U"], key=keyf)
        vs = sorted([i for i, s in enumerate(self.internal_splines) if s.direction == "V"], key=keyf)
        draw = [None] * len(self.internal_splines)
        u_native, u_anch = [curves["bottom"]], []
        for i in us:
            sp = self.internal_splines[i]
            full, segs, _, _ = self._internal_chain_and_curve(sp, curves)
            u_native.append(full)
            u_anch.append((sp.t_start, sp.t_end))
            draw[i] = {"idx": i, "segs": segs, "direction": "U"}
        u_native.append(curves["top"])
        v_native, v_anch = [curves["left"]], []
        for i in vs:
            sp = self.internal_splines[i]
            full, segs, _, _ = self._internal_chain_and_curve(sp, curves)
            v_native.append(full)
            v_anch.append((sp.t_start, sp.t_end))
            draw[i] = {"idx": i, "segs": segs, "direction": "V"}
        v_native.append(curves["right"])
        u_knots = []
        for a in range(len(u_native)):
            al, br = (0.0, 0.0) if a == 0 else ((1.0, 1.0) if a == len(u_native) - 1 else u_anch[a - 1])
            ks = [0.0] + [self._cross_params(al, br, c, d)[0] for c, d in v_anch] + [1.0]
            u_knots.append(self._monotone_knots(ks))
        v_knots = []
        for b in range(len(v_native)):
            c, d = (0.0, 0.0) if b == 0 else ((1.0, 1.0) if b == len(v_native) - 1 else v_anch[b - 1])
            ks = [0.0] + [self._cross_params(al, br, c, d)[1] for al, br in u_anch] + [1.0]
            v_knots.append(self._monotone_knots(ks))
        u_fr, u_ki, _ = self._build_axis_fractions(u_native, u_knots)
        v_fr, v_ki, _ = self._build_axis_fractions(v_native, v_knots)
        n_u, n_v = len(u_fr[0]), len(v_fr[0])
        U = [self._resample_at_fractions(c, f) for c, f in zip(u_native, u_fr)]
        V = [self._resample_at_fractions(c, f) for c, f in zip(v_native, v_fr)]
        for a in range(1, len(U) - 1):
            j = v_ki[a]
            U[a][0], U[a][-1] = V[0][j], V[-1][j]
        for b in range(1, len(V) - 1):
            i = u_ki[b]
            V[b][0], V[b][-1] = U[0][i], U[-1][i]
        for a in range(1, len(U) - 1):
            for b in range(1, len(V) - 1):
                i, j = u_ki[b], v_ki[a]
                p = self.projector.project_single(0.5 * (U[a][i] + V[b][j]))
                U[a][i], V[b][j] = p, p
        grid = np.zeros((n_u, n_v, 3), dtype=np.float64)
        for a, row in enumerate(U):
            grid[:, v_ki[a], :] = row
        for b, col in enumerate(V):
            grid[u_ki[b], :, :] = col
        for bi in range(len(v_ki) - 1):
            j0, j1 = v_ki[bi], v_ki[bi + 1]
            for bj in range(len(u_ki) - 1):
                i0, i1 = u_ki[bj], u_ki[bj + 1]
                if i1 - i0 < 2 or j1 - j0 < 2:
                    continue
                bottom, top = grid[i0:i1 + 1, j0], grid[i0:i1 + 1, j1]
                left, right = grid[i0, j0:j1 + 1], grid[i1, j0:j1 + 1]
                s = np.linspace(0.0, 1.0, i1 - i0 + 1)[:, None, None]
                t = np.linspace(0.0, 1.0, j1 - j0 + 1)[None, :, None]
                bil = ((1 - s) * (1 - t) * grid[i0, j0] + s * (1 - t) * grid[i1, j0]
                       + s * t * grid[i1, j1] + (1 - s) * t * grid[i0, j1])
                raw = ((1 - t) * bottom[:, None, :] + t * top[:, None, :]
                       + (1 - s) * left[None, :, :] + s * right[None, :, :] - bil)
                inner = raw[1:-1, 1:-1].reshape(-1, 3)
                if len(inner):
                    grid[i0 + 1:i1, j0 + 1:j1, :] = self.projector.project_array(
                        inner, k_neighbors=k_neighbors).reshape(i1 - i0 - 1, j1 - j0 - 1, 3)
        if optimize and self.ortho_enabled:
            grid = self._optimize_patch_orthogonality(
                grid, u_ki, v_ki, u_native, v_native, iters=self.ortho_iters)
            
        cons = self._snap_patch_boundary_to_limit_planes(grid)
        if optimize and self.ortho_enabled and np.any(cons >= 0):
            grid = self._optimize_patch_orthogonality(
                grid, u_ki, v_ki, u_native, v_native, iters=2, interior_only=True)
        if optimize and self.equipart > 1e-3:
            try:
                h0 = self._grid_health(grid)
                s0 = self._ortho_score(grid)[0]
                eq = self._equipartition_isolines(grid, u_ki, v_ki)
                h1 = self._grid_health(eq)
                s1 = self._ortho_score(eq)[0]
                gain = (h1[0] - h0[0]) / max(h0[0], 1e-9) + (h0[1] - h1[1]) / max(h0[1], 1e-9)
                if gain > 0.02 and s1 <= s0 + 1.0:
                    print(f"[Equi] min edge {h0[0]:.2f}->{h1[0]:.2f} mm | "
                          f"aspect {h0[1]:.1f}->{h1[1]:.1f} | score {s0:.1f}->{s1:.1f}", flush=True)
                    grid = eq
                else:
                    print(f"[Equi] kept original: gain={gain:.2f}, score {s0:.1f}->{s1:.1f} "
                          f"(need gain>0.02, score<={s0 + 1.0:.1f})", flush=True)
            except Exception:
                print("[Equi] FAILED, skipped:\n" + traceback.format_exc(), flush=True)
        if use_cache:
            self._patch_cache_key = key
            self._patch_cache_val = (grid.copy(), edge_segs, draw, cons.copy())
        return grid, edge_segs, draw, cons

    def update_projected_face(self, fast_preview=False):
        n_pts = len(self.corner_points)
        if n_pts < 4:
            for act in self.edge_actors:
                self.plotter.remove_actor(act)
            self.edge_actors.clear()
            if self.patch_mesh_actor is not None:
                self.plotter.remove_actor(self.patch_mesh_actor)
                self.patch_mesh_actor = None
                self.patch_grid_cache = None
                self._patch_dims = None
            self._hover_A = None
            self._clear_corner_labels()
            self._seg_actor_map = {}
            self._hover_key = None
            if n_pts >= 2:
                seg_palette = [["lime", "springgreen"], ["yellow", "orange"],
                               ["magenta", "hotpink"], ["cyan", "deepskyblue"]]
                for i in range(n_pts - 1):
                    p_a, p_b = self.corner_points[i], self.corner_points[i + 1]
                    n_s = max(2, int(self.seg_counts[i][0]))
                    t = np.linspace(0, 1, n_s)[:, None]
                    curve = self.projector.project_array(p_a * (1 - t) + p_b * t, k_neighbors=10)
                    curve[0], curve[-1] = p_a, p_b
                    self.edge_actors.append(self.plotter.add_mesh(
                        pv.lines_from_points(curve), color=seg_palette[i][0],
                        line_width=4, pickable=False))
            return
        result = self._compute_coons_surface_patch(
            k_neighbors=8 if fast_preview else 16, optimize=not fast_preview)
        if result is None:
            return
        patch_grid, all_edge_segments, internal_draw, _ = result
        if not fast_preview:
            self._update_corner_labels(patch_grid)
        n_u, n_v, _ = patch_grid.shape
        if (self.patch_mesh_actor is not None and self.patch_grid_cache is not None
                and self._patch_dims == (n_u, n_v)):
            self.patch_grid_cache.points = patch_grid.reshape(-1, 3, order="F")
            self.patch_grid_cache.Modified()
        else:
            if self.patch_mesh_actor is not None:
                self.plotter.remove_actor(self.patch_mesh_actor)
            surf_struct = pv.StructuredGrid()
            surf_struct.dimensions = (n_u, n_v, 1)
            surf_struct.points = patch_grid.reshape(-1, 3, order="F")
            self.patch_grid_cache = surf_struct
            self._patch_dims = (n_u, n_v)
            self.patch_mesh_actor = self.plotter.add_mesh(
                surf_struct, color="deepskyblue", show_edges=True,
                edge_color="navy", opacity=0.62, pickable=False)
        for act in self.edge_actors:
            self.plotter.remove_actor(act)
        self.edge_actors.clear()
        self._seg_actor_map = {}
        self._hover_key = None
        seg_palette = [["lime", "springgreen"], ["yellow", "orange"],
                       ["magenta", "hotpink"], ["cyan", "deepskyblue"]]
        hover_keys, A_list, B_list, own_list = [], [], [], []
        def add_hover(pts, key):
            if len(pts) < 2:
                return
            ki = len(hover_keys)
            hover_keys.append(key)
            A_list.append(pts[:-1])
            B_list.append(pts[1:])
            own_list.append(np.full(len(pts) - 1, ki, dtype=np.int32))
        for e_idx, seg_list in enumerate(all_edge_segments):
            for s_idx, seg_pts in enumerate(seg_list):
                is_act = (self.active_internal_idx is None
                          and e_idx == self.active_edge_idx and s_idx == self.active_seg_idx)
                color = "red" if is_act else seg_palette[e_idx][s_idx % 2]
                lw = 6 if is_act else 3
                act = self.plotter.add_mesh(pv.lines_from_points(seg_pts), color=color,
                                            line_width=lw, pickable=False)
                self.edge_actors.append(act)
                key = ("E", e_idx, s_idx)
                self._seg_actor_map[key] = (act, pv.Color(color).float_rgb, lw)
                add_hover(seg_pts, key)
                if not fast_preview:
                    self.edge_actors.append(self.plotter.add_mesh(
                        pv.PolyData(seg_pts), color="yellow" if is_act else "white",
                        point_size=8 if is_act else 6,
                        render_points_as_spheres=True, pickable=False))
        for item in internal_draw:
            if item is None:
                continue
            k = item["idx"]
            pal = ("violet", "orchid") if item["direction"] == "U" else ("white", "silver")
            act_sp = self.active_internal_idx == k
            for s_idx, seg_pts in enumerate(item["segs"]):
                is_act = act_sp and s_idx == self.active_seg_idx
                color = "red" if is_act else pal[s_idx % 2]
                lw = 6 if is_act else 3
                act = self.plotter.add_mesh(pv.lines_from_points(seg_pts), color=color,
                                            line_width=lw, pickable=False)
                self.edge_actors.append(act)
                key = ("I", k, s_idx)
                self._seg_actor_map[key] = (act, pv.Color(color).float_rgb, lw)
                add_hover(seg_pts, key)
                if not fast_preview:
                    self.edge_actors.append(self.plotter.add_mesh(
                        pv.PolyData(seg_pts), color="yellow" if is_act else "violet",
                        point_size=8 if is_act else 5,
                        render_points_as_spheres=True, pickable=False))
        self._hover_keys = hover_keys
        self._hover_A = np.vstack(A_list) if A_list else None
        self._hover_B = np.vstack(B_list) if B_list else None
        self._hover_own = np.concatenate(own_list) if own_list else None
        if self.pending_internal_anchor is not None:
            self.edge_actors.append(self.plotter.add_mesh(
                pv.PolyData(self.pending_internal_anchor[3][None, :]), color="red",
                point_size=14, render_points_as_spheres=True, pickable=False))
        if not fast_preview and self.internal_splines:
            cvs, _ = self._get_oriented_boundary_curves()
            for sp in self.internal_splines:
                _, _, ps, pe = self._internal_chain_and_curve(sp, cvs)
                for w, p in zip(sp.endpoint_widgets, (ps, pe)):
                    if w is not None:
                        w.SetCenter(float(p[0]), float(p[1]), float(p[2]))

    def _points_to_screen(self, pts):
        ren = self.plotter.renderer
        w, h = ren.GetSize()
        if w <= 0 or h <= 0:
            return None
        m = ren.GetActiveCamera().GetCompositeProjectionTransformMatrix(w / float(h), -1, 1)
        M = np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])
        ph = np.hstack([pts, np.ones((len(pts), 1))]) @ M.T
        ok = ph[:, 3] > 1e-9
        ndc = ph[:, :2] / np.where(ok, ph[:, 3], 1.0)[:, None]
        xy = (ndc * 0.5 + 0.5) * np.array([w, h], dtype=float)
        xy[~ok] = -1e6
        return xy

    def _on_left_down(self, obj, event):
        self._mouse_down = True

    def _on_left_up(self, obj, event):
        self._mouse_down = False

    def _on_mouse_move(self, obj, event):
        now = time.perf_counter()
        if now - self._last_hover_t < 0.033:
            return
        self._last_hover_t = now
        if self._mouse_down or len(self.corner_points) < 4 or self._hover_A is None:
            return
        try:
            ex, ey = self.plotter.iren.get_event_position()
            ab = self._points_to_screen(np.vstack([self._hover_A, self._hover_B]))
            if ab is None:
                return
            n = len(self._hover_A)
            A2, B2 = ab[:n], ab[n:]
            e = B2 - A2
            l2 = np.maximum(np.sum(e * e, axis=1), 1e-12)
            p = np.array([ex, ey], dtype=float)
            t = np.clip(np.sum((p - A2) * e, axis=1) / l2, 0.0, 1.0)
            d2 = np.sum((A2 + t[:, None] * e - p) ** 2, axis=1)
            k = int(np.argmin(d2))
            key = self._hover_keys[self._hover_own[k]] if d2[k] < 64.0 else None
            if key != self._hover_key:
                self._set_hover(key)
        except Exception:
            pass

    def _set_hover(self, key):
        old = self._hover_key
        if old is not None and old in self._seg_actor_map:
            act, rgb, lw = self._seg_actor_map[old]
            act.GetProperty().SetColor(*rgb)
            act.GetProperty().SetLineWidth(lw)
        self._hover_key = key
        if key is None:
            self.plotter.render()
            return
        kind, idx, s_idx = key
        if kind == "E":
            self.active_internal_idx = None
            self.active_edge_idx = idx
        else:
            self.active_internal_idx = idx
        self.active_seg_idx = s_idx
        if key in self._seg_actor_map:
            act, rgb, lw = self._seg_actor_map[key]
            self._seg_actor_map[key] = (act, rgb, lw)
            act.GetProperty().SetColor(1.0, 0.0, 0.0)
            act.GetProperty().SetLineWidth(6)
        self._sync_segment_slider()
        self._update_hud()
        self.plotter.render()

    def toggle_ortho(self):
        self.ortho_enabled = not self.ortho_enabled
        print(f"[Ortho] {'ON' if self.ortho_enabled else 'OFF'} (iters={self.ortho_iters})")
        self.update_projected_face(fast_preview=False)
        if self.generated_block is not None:
            self.build_sweep_block()
        self._update_hud()

    def cycle_spline_bias(self):
        if self.spline_bias < 1.05:
            self.spline_bias = 1.3
        elif self.spline_bias < 1.45:
            self.spline_bias = 1.6
        else:
            self.spline_bias = 1.0
        print(f"[SplineBias] {self.spline_bias:.2f} (grading toward internal splines)")
        self.update_projected_face(fast_preview=False)
        if self.generated_block is not None:
            self.build_sweep_block()
        self._update_hud()

    def _limit_layer_turning(self, G, constraints):
        if self.n_h < 2:
            return
        for m in range(1, self.n_h):
            v1 = G[:, :, m, :] - G[:, :, m - 1, :]
            v2 = G[:, :, m + 1, :] - G[:, :, m, :]
            l1 = np.linalg.norm(v1, axis=-1)
            l2 = np.linalg.norm(v2, axis=-1)
            c = np.sum(v1 * v2, axis=-1) / np.maximum(l1 * l2, 1e-12)
            ang = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
            w = np.clip((ang - self.max_layer_turn) / max(self.max_layer_turn, 1e-6), 0.0, 1.0) * 0.6
            sel = w > 1e-3
            if sel.any():
                tgt = 0.5 * (G[:, :, m - 1, :] + G[:, :, m + 1, :])
                layer = G[:, :, m, :]
                layer[sel] = (1.0 - w[sel, None]) * layer[sel] + w[sel, None] * tgt[sel]
        for pi in np.unique(constraints[constraints >= 0]):
            sel = constraints == pi
            pl = self.limit_planes[int(pi)]
            for m in range(1, self.n_h + 1):
                pts = G[sel, m, :]
                G[sel, m, :] = pts - (pts @ pl.normal - pl.d)[:, None] * pl.normal

    def build_sweep_block(self):
        result = self._compute_coons_surface_patch(k_neighbors=16, optimize=True)
        if result is None:
            print("[Warning] Place 4 corner points on the surface first (Right Click).")
            return None
        patch_grid, _, _, constraints = result
        n_u, n_v, _ = patch_grid.shape
        flat_surf = patch_grid.reshape(-1, 3)
        in_dirs_flat, r_curvs_flat = self.projector.get_smooth_inward_normals_and_curvatures_batch(flat_surf)
        inward_dirs = in_dirs_flat.reshape(n_u, n_v, 3)
        for pi in np.unique(constraints[constraints >= 0]):
            sel = constraints == pi
            n = self.limit_planes[int(pi)].normal
            d = inward_dirs[sel]
            d = d - (d @ n)[:, None] * n
            nrm = np.linalg.norm(d, axis=1)
            good = nrm > 0.35
            d[good] /= nrm[good, None]
            d[~good] = inward_dirs[sel][~good]
            inward_dirs[sel] = d
            idx_flat = np.flatnonzero(sel.ravel())
            constraints.ravel()[idx_flat[~good]] = -1
        used_planes = np.unique(constraints[constraints >= 0])
        for _ in range(2):
            d = inward_dirs
            avg = d.copy()
            avg[1:-1, 1:-1] = 0.4 * d[1:-1, 1:-1] + 0.15 * (
                d[:-2, 1:-1] + d[2:, 1:-1] + d[1:-1, :-2] + d[1:-1, 2:])
            avg[1:-1, 0] = 0.5 * d[1:-1, 0] + 0.25 * (d[:-2, 0] + d[2:, 0])
            avg[1:-1, -1] = 0.5 * d[1:-1, -1] + 0.25 * (d[:-2, -1] + d[2:, -1])
            avg[0, 1:-1] = 0.5 * d[0, 1:-1] + 0.25 * (d[0, :-2] + d[0, 2:])
            avg[-1, 1:-1] = 0.5 * d[-1, 1:-1] + 0.25 * (d[-1, :-2] + d[-1, 2:])
            nrm = np.linalg.norm(avg, axis=-1, keepdims=True)
            inward_dirs = avg / np.maximum(nrm, 1e-9)
            for pi in used_planes:
                sel = constraints == pi
                n = self.limit_planes[int(pi)].normal
                dd = inward_dirs[sel]
                dd = dd - (dd @ n)[:, None] * n
                nn = np.linalg.norm(dd, axis=1, keepdims=True)
                inward_dirs[sel] = dd / np.maximum(nn, 1e-9)
        safe_depths_flat = self.projector.compute_safe_extrusion_depths_batch(
            flat_surf, inward_dirs.reshape(-1, 3), self.block_height, r_curvs_flat)
        safe_depths = safe_depths_flat.reshape(n_u, n_v)
        bottom_offsets = inward_dirs * safe_depths[..., None]
        for _ in range(4):
            smoothed_off = bottom_offsets.copy()
            smoothed_off[1:-1, 1:-1] = 0.25 * (
                bottom_offsets[:-2, 1:-1] + bottom_offsets[2:, 1:-1]
                + bottom_offsets[1:-1, :-2] + bottom_offsets[1:-1, 2:])
            smoothed_off[1:-1, 0] = 0.5 * (bottom_offsets[:-2, 0] + bottom_offsets[2:, 0])
            smoothed_off[1:-1, -1] = 0.5 * (bottom_offsets[:-2, -1] + bottom_offsets[2:, -1])
            smoothed_off[0, 1:-1] = 0.5 * (bottom_offsets[0, :-2] + bottom_offsets[0, 2:])
            smoothed_off[-1, 1:-1] = 0.5 * (bottom_offsets[-1, :-2] + bottom_offsets[-1, 2:])
            bottom_offsets = smoothed_off
            for pi in used_planes:
                sel = constraints == pi
                n = self.limit_planes[int(pi)].normal
                off = bottom_offsets[sel]
                bottom_offsets[sel] = off - (off @ n)[:, None] * n
        layer_fracs = self._compute_graded_layer_fractions(self.n_h, self.depth_bias)
        grid_nodes = np.zeros((n_u, n_v, self.n_h + 1, 3))
        for m, frac in enumerate(layer_fracs):
            grid_nodes[:, :, m, :] = patch_grid + bottom_offsets * frac
        for m in range(1, self.n_h + 1):
            alpha = 0.35 * (m / self.n_h)
            for _ in range(3):
                layer = grid_nodes[:, :, m, :].copy()
                lap = 0.25 * (layer[:-2, 1:-1] + layer[2:, 1:-1]
                              + layer[1:-1, :-2] + layer[1:-1, 2:])
                grid_nodes[1:-1, 1:-1, m, :] = (1.0 - alpha) * layer[1:-1, 1:-1] + alpha * lap
            for pi in used_planes:
                sel = constraints == pi
                pl = self.limit_planes[int(pi)]
                pts = grid_nodes[sel, m, :]
                grid_nodes[sel, m, :] = pts - (pts @ pl.normal - pl.d)[:, None] * pl.normal
        self._limit_layer_turning(grid_nodes, constraints)
        def _make_hex(G):
            sg = pv.StructuredGrid()
            sg.dimensions = (n_u, n_v, self.n_h + 1)
            sg.points = G.reshape(-1, 3, order="F")
            hm = sg.cast_to_unstructured_grid()
            hm.cell_data["RegionID"] = np.ones(hm.n_cells, dtype=np.int32)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                q = hm.compute_cell_quality(quality_measure="scaled_jacobian")
            return hm, np.asarray(q["CellQuality"])
        hex_mesh, jq = _make_hex(grid_nodes)
        if float(np.mean(jq)) < 0.0:
            grid_nodes = np.ascontiguousarray(grid_nodes[::-1, :, :, :])
            hex_mesh, jq = _make_hex(grid_nodes)
            print("[Orient] i-axis flipped: corner winding was left-handed vs extrusion direction")
        min_jac = float(np.min(jq))
        mean_jac = float(np.mean(jq))
        dev_mean, dev_max = self._corner_angle_stats(patch_grid)
        self.generated_block = hex_mesh
        if self.block_actor is not None:
            self.plotter.remove_actor(self.block_actor)
        self.block_actor = self.plotter.add_mesh(
            hex_mesh, color="cyan", show_edges=True, opacity=0.62,
            edge_color="darkblue", pickable=False)
        print(f"[OK] Sweep-block: {hex_mesh.n_cells} hexes, surf ({n_u - 1}x{n_v - 1}), "
              f"layers {self.n_h}, depth {self.block_height:.2f} mm | "
              f"internal {len(self.internal_splines)}, biasK {self.spline_bias:.2f} | "
              f"angle dev mean={dev_mean:.1f} max={dev_max:.1f} deg | "
              f"ScaledJ min={min_jac:.3f} mean={mean_jac:.3f}")
        self._update_hud(min_jac=min_jac)
        return hex_mesh

    def _update_hud(self, min_jac=None):
        counts = self._active_seg_counts()
        s = min(self.active_seg_idx, len(counts) - 1)
        k = self.active_internal_idx
        if k is not None and k < len(self.internal_splines):
            act = f"IS{k + 1}({self.internal_splines[k].direction})/S{s + 1} ({counts[s]} pts)"
        else:
            act = f"E{self.active_edge_idx + 1}/S{s + 1} ({counts[s]} pts)"
        segs = " | ".join(f"E{i + 1}:{self.seg_counts[i]}" for i in range(4))
        nu = sum(1 for sp in self.internal_splines if sp.direction == "U")
        jac = f" | MinJac: {min_jac:.3f}" if min_jac is not None else ""
        if self._last_ang_dev is not None:
            jac += f" | AngDev: {self._last_ang_dev[0]:.1f}/{self._last_ang_dev[1]:.1f} deg"
        mode = ""
        if self.pending_internal_anchor is not None:
            mode = " | INTERNAL: RMB on OPPOSITE edge (Esc)"
        elif self.internal_create_mode:
            mode = " | INTERNAL: RMB near a boundary edge (Esc)"
        lines = [
            f"Snap [M]: {self.snap_mode} | PlaneSnap [P]: {'ON' if self.plane_snap_enabled else 'OFF'} "
            f"| Ortho [O]: {'ON' if self.ortho_enabled else 'OFF'} | BiasK [K]: {self.spline_bias:.2f} | OrthoIt[L]: {self.ortho_iters} Wmax[J]: {self.ortho_max_w:.0f} Fair[H]: {self.ortho_smooth:.2f} Eq[E]: {self.equipart:.2f}{jac}",
            "RMB: 4 corners -> near edge: mid-point | [I] internal spline | Hover: auto-activate | [L] ortho iters [J] max-angle weight",
            f"Active: {act} | [1-4] edge | [F] cycle internal | [Tab] seg | [+/-] or slider{mode}",
            f"Segments: {segs} | Internal: {len(self.internal_splines)} (U:{nu} V:{len(self.internal_splines) - nu})",
            f"Depth: {self.block_height:.2f} mm ([ ]) | Layers: {self.n_h} (, .) | Bias [G]: {self.depth_bias:.2f}",
            "[B] Build | [S] Save .vtu | [C] Clear | [Backspace] del mid | [Delete] del internal",
        ]
        self.plotter.add_text("\n".join(lines), position="upper_left", font_size=9, name="hud")

    @staticmethod
    def _local_scale(P):
        d1 = np.linalg.norm(np.diff(P, axis=0), axis=-1)
        d2 = np.linalg.norm(np.diff(P, axis=1), axis=-1)
        h = np.full(P.shape[:2], np.inf)
        h[:-1, :] = np.minimum(h[:-1, :], d1)
        h[1:, :] = np.minimum(h[1:, :], d1)
        h[:, :-1] = np.minimum(h[:, :-1], d2)
        h[:, 1:] = np.minimum(h[:, 1:], d2)
        return np.maximum(np.where(np.isfinite(h), h, 1.0), 1e-6)

    @staticmethod
    def _neighbor_average(P):
        s = np.zeros_like(P)
        c = np.zeros(P.shape[:2], dtype=np.float64)
        s[1:, :] += P[:-1, :]
        c[1:, :] += 1.0
        s[:-1, :] += P[1:, :]
        c[:-1, :] += 1.0
        s[:, 1:] += P[:, :-1]
        c[:, 1:] += 1.0
        s[:, :-1] += P[:, 1:]
        c[:, :-1] += 1.0
        return s / np.maximum(c, 1.0)[..., None], c

    def _densify_curve(self, pts, min_pts=200):
        n = max(min_pts, 4 * len(pts))
        f = self._arc_fractions(pts)
        t = np.linspace(0.0, 1.0, n)
        out = np.column_stack([np.interp(t, f, pts[:, k]) for k in range(3)])
        out = self.projector.project_array(out, k_neighbors=10)
        out[0], out[-1] = pts[0], pts[-1]
        return out

    @staticmethod
    def _closest_on_polyline_batch(curve, pts):
        a, b = curve[:-1], curve[1:]
        ab = b - a
        l2 = np.maximum(np.sum(ab * ab, axis=1), 1e-12)
        d = pts[:, None, :] - a[None, :, :]
        t = np.clip(np.sum(d * ab[None, :, :], axis=-1) / l2[None, :], 0.0, 1.0)
        cand = a[None, :, :] + t[..., None] * ab[None, :, :]
        dist2 = np.sum((cand - pts[:, None, :]) ** 2, axis=-1)
        k = np.argmin(dist2, axis=1)
        return cand[np.arange(len(pts)), k]

    def cycle_ortho_quality(self):
        seq = [6, 14, 30]
        i = seq.index(self.ortho_iters) if self.ortho_iters in seq else 0
        self.ortho_iters = seq[(i + 1) % len(seq)]
        self._patch_cache_key = None
        print(f"[Ortho] quality: iters={self.ortho_iters}")
        self.update_projected_face(fast_preview=False)
        if self.generated_block is not None:
            self.build_sweep_block()
        self._update_hud()

    @staticmethod
    def _corner_grad_weighted(p, a, b, lam):
        # E_corner = q + lam*q^3, q = cos^2(angle) -> вес (1+3*lam*q^2) штрафует худшие углы
        u = a - p
        v = b - p
        lu2 = np.maximum(np.sum(u * u, axis=-1), 1e-12)
        lv2 = np.maximum(np.sum(v * v, axis=-1), 1e-12)
        lu = np.sqrt(lu2)
        lv = np.sqrt(lv2)
        c = np.clip(np.sum(u * v, axis=-1) / (lu * lv), -0.999, 0.999)
        q = c * c
        w = 1.0 + 3.0 * lam * q * q
        base = -2.0 * c[..., None] * (
            (u + v) / (lu * lv)[..., None]
            - c[..., None] * (u / lu2[..., None] + v / lv2[..., None])
        )
        return w[..., None] * base

    def _ortho_energy(self, P, h):
        lam = self.ortho_max_w
        def qf(p, a, b):
            u = a - p
            v = b - p
            lu2 = np.maximum(np.sum(u * u, axis=-1), 1e-12)
            lv2 = np.maximum(np.sum(v * v, axis=-1), 1e-12)
            s = np.sum(u * v, axis=-1)
            return np.clip(s * s / (lu2 * lv2), 0.0, 1.0)
        tot = 0.0
        for q in (qf(P[:-1, :-1], P[1:, :-1], P[:-1, 1:]),
                  qf(P[1:, :-1], P[:-1, :-1], P[1:, 1:]),
                  qf(P[1:, 1:], P[:-1, 1:], P[1:, :-1]),
                  qf(P[:-1, 1:], P[:-1, :-1], P[1:, 1:])):
            tot += float(np.sum(q + lam * q * q * q))
        avg, _ = self._neighbor_average(P)
        lap = np.sum((P - avg) ** 2, axis=-1) / np.maximum(h * h, 1e-12)
        return tot + self.ortho_smooth * float(np.sum(lap))

    @staticmethod
    def _worst_angle_info(grid):
        P = grid
        def ang(p, a, b):
            u, v = a - p, b - p
            lu = np.linalg.norm(u, axis=-1)
            lv = np.linalg.norm(v, axis=-1)
            c = np.sum(u * v, axis=-1) / np.maximum(lu * lv, 1e-12)
            return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
        maps = [ang(P[:-1, :-1], P[1:, :-1], P[:-1, 1:]),
                ang(P[1:, :-1], P[:-1, :-1], P[1:, 1:]),
                ang(P[1:, 1:], P[:-1, 1:], P[1:, :-1]),
                ang(P[:-1, 1:], P[:-1, :-1], P[1:, 1:])]
        offs = [(0, 0), (1, 0), (1, 1), (0, 1)]
        best = (0.0, 0, 0, 0, 90.0)
        for k, mp in enumerate(maps):
            dev = np.abs(mp - 90.0)
            f = int(np.argmax(dev))
            i, j = np.unravel_index(f, dev.shape)
            if float(dev[i, j]) > best[0]:
                best = (float(dev[i, j]), int(i) + offs[k][0], int(j) + offs[k][1],
                        k, float(mp[i, j]))
        return best

    @staticmethod
    def _grid_health(P):
        d1 = np.linalg.norm(P[1:, :-1] - P[:-1, :-1], axis=-1)
        d2 = np.linalg.norm(P[:-1, 1:] - P[:-1, :-1], axis=-1)
        lo = np.maximum(np.minimum(d1, d2), 1e-9)
        hi = np.maximum(d1, d2)
        asp = hi / lo
        k = int(np.argmax(asp))
        i, j = np.unravel_index(k, asp.shape)
        return float(lo.min()), float(asp.max()), int(i), int(j)

    def cycle_ortho_maxweight(self):
        seq = [0.0, 4.0, 12.0, 30.0]
        i = seq.index(self.ortho_max_w) if self.ortho_max_w in seq else 1
        self.ortho_max_w = seq[(i + 1) % len(seq)]
        self._patch_cache_key = None
        print(f"[Ortho] Wmax={self.ortho_max_w:.0f} (0=mean priority, 30=max-angle priority)")
        self.update_projected_face(fast_preview=False)
        if self.generated_block is not None:
            self.build_sweep_block()
        self._update_hud()

    @staticmethod
    def _isolines_jitter(P):
        def turn(Q):
            d1 = Q[1:-1] - Q[:-2]
            d2 = Q[2:] - Q[1:-1]
            l1 = np.linalg.norm(d1, axis=-1)
            l2 = np.linalg.norm(d2, axis=-1)
            c = np.sum(d1 * d2, axis=-1) / np.maximum(l1 * l2, 1e-12)
            return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
        a = np.concatenate([turn(P).ravel(), turn(np.swapaxes(P, 0, 1)).ravel()])
        return float(a.mean()), float(a.max())

    def cycle_fair_weight(self):
        seq = [0.12, 0.6, 1.5, 4.0]
        i = seq.index(self.ortho_smooth) if self.ortho_smooth in seq else 0
        self.ortho_smooth = seq[(i + 1) % len(seq)]
        self._patch_cache_key = None
        print(f"[Fair] weight={self.ortho_smooth:.2f} (higher = straighter isolines, angles may relax)")
        self.update_projected_face(fast_preview=False)
        if self.generated_block is not None:
            self.build_sweep_block()
        self._update_hud()

    def _ortho_score(self, P):
        m, x = self._corner_angle_stats(P)
        jm, _jx = self._isolines_jitter(P)
        return m + self.ortho_score_w * x + self.ortho_jit_w * jm, m, x

    @staticmethod
    def _equi_segment(seg, s):
        if len(seg) < 3:
            return seg
        d = np.linalg.norm(np.diff(seg, axis=0), axis=1)
        cum = np.hstack(([0.0], np.cumsum(d)))
        if cum[-1] < 1e-12:
            return seg
        f = np.maximum.accumulate(cum / cum[-1] + np.arange(len(cum)) * 1e-12)
        tgt = np.linspace(0.0, 1.0, len(seg))
        new = np.column_stack([np.interp(tgt, f, seg[:, k]) for k in range(3)])
        new[0], new[-1] = seg[0], seg[-1]
        return (1.0 - s) * seg + s * new

    def _equipartition_isolines(self, grid, u_ki, v_ki, strength=None):
        # Равномерный шаг по дуге ТОЛЬКО на свободных изолиниях.
        # Граничные кривые и сплайны (knot-линии) не трогаются: seg_counts и K-bias сохраняются.
        s = self.equipart if strength is None else float(strength)
        if s <= 1e-3:
            return grid
        P = grid.copy()
        n_u, n_v, _ = P.shape
        ku, kv = set(u_ki), set(v_ki)
        rows = [j for j in range(n_v) if j not in kv]
        cols = [i for i in range(n_u) if i not in ku]
        for _ in range(2):
            for j in rows:
                row = P[:, j, :].copy()
                for a in range(len(u_ki) - 1):
                    i0, i1 = u_ki[a], u_ki[a + 1]
                    if i1 - i0 >= 2:
                        row[i0:i1 + 1] = self._equi_segment(row[i0:i1 + 1], s)
                P[:, j, :] = row
            for i in cols:
                col = P[i, :, :].copy()
                for b in range(len(v_ki) - 1):
                    j0, j1 = v_ki[b], v_ki[b + 1]
                    if j1 - j0 >= 2:
                        col[j0:j1 + 1] = self._equi_segment(col[j0:j1 + 1], s)
                P[i, :, :] = col
        mask = np.ones((n_u, n_v), dtype=bool)
        mask[u_ki, :] = False
        mask[:, v_ki] = False
        if mask.any():
            cand = P[mask]
            if not np.isfinite(cand).all():
                print("[Equi] non-finite points, equipartition skipped", flush=True)
                return grid.copy()
            P[mask] = self.projector.project_array(cand, k_neighbors=10)
        if not np.isfinite(P).all():
            print("[Equi] non-finite result, equipartition skipped", flush=True)
            return grid.copy()
        return P

    @staticmethod
    def _patch_corner_angles(P):
        nu, nv, _ = P.shape
        spec = [(0, 0, 1, 0, 0, 1),
                (nu - 1, 0, nu - 2, 0, nu - 1, 1),
                (nu - 1, nv - 1, nu - 2, nv - 1, nu - 1, nv - 2),
                (0, nv - 1, 1, nv - 1, 0, nv - 2)]
        out = []
        for i, j, ia, ja, ib, jb in spec:
            u = P[ia, ja] - P[i, j]
            v = P[ib, jb] - P[i, j]
            c = float(np.dot(u, v)) / max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-12)
            out.append(float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))))
        return out

    def cycle_equipart(self):
        seq = [0.0, 0.4, 0.7, 1.0]
        i = seq.index(self.equipart) if self.equipart in seq else 2
        self.equipart = seq[(i + 1) % len(seq)]
        self._patch_cache_key = None
        print(f"[Equi] strength={self.equipart:.2f} (uniform arc step on free isolines)", flush=True)
        if len(self.corner_points) < 4:
            print("[Equi] place 4 corners first", flush=True)
        try:
            self.update_projected_face(fast_preview=False)
            if self.generated_block is not None:
                self.build_sweep_block()
        except Exception:
            print("[Equi] update FAILED:\n" + traceback.format_exc(), flush=True)
        self._update_hud()

    def _optimize_patch_orthogonality(self, grid, u_ki, v_ki, u_native, v_native,
                                      iters=14, interior_only=False):
        n_u, n_v, _ = grid.shape
        if n_u < 3 or n_v < 3:
            return grid
        on_u = np.zeros((n_u, n_v), dtype=bool)
        on_v = np.zeros((n_u, n_v), dtype=bool)
        on_u[:, v_ki] = True
        on_v[u_ki, :] = True
        both = on_u & on_v
        free = ~(on_u | on_v)
        if not free.any():
            return grid
        P0 = grid.copy()
        S0, m0, x0 = self._ortho_score(P0)
        j0m, j0x = self._isolines_jitter(P0)
        if not interior_only and x0 > 55.0:
            print(f"[MeshWarn] base grid degenerate: max dev {x0:.1f} deg - check anchors / sliver band")
        u_nodes, v_nodes, u_dense, v_dense = [], [], None, None
        if not interior_only:
            u_dense = [self._densify_curve(c) for c in u_native]
            v_dense = [self._densify_curve(c) for c in v_native]
            for a in range(len(u_native)):
                j = v_ki[a]
                ii = np.arange(1, n_u - 1)
                u_nodes.append((j, ii[~both[ii, j]]))
            for b in range(len(v_native)):
                i = u_ki[b]
                jj = np.arange(1, n_v - 1)
                v_nodes.append((i, jj[~both[i, jj]]))
        P = P0
        best_P, best_S = P0, S0
        lam = self.ortho_max_w
        for _ in range(int(iters)):
            h = self._local_scale(P)
            E = self._ortho_energy(P, h)
            g = np.zeros_like(P)
            g[:-1, :-1] += self._corner_grad_weighted(P[:-1, :-1], P[1:, :-1], P[:-1, 1:], lam)
            g[1:, :-1] += self._corner_grad_weighted(P[1:, :-1], P[:-1, :-1], P[1:, 1:], lam)
            g[1:, 1:] += self._corner_grad_weighted(P[1:, 1:], P[:-1, 1:], P[1:, :-1], lam)
            g[:-1, 1:] += self._corner_grad_weighted(P[:-1, 1:], P[:-1, :-1], P[1:, 1:], lam)
            avg, _c = self._neighbor_average(P)
            step = -self.ortho_step * (h * h)[..., None] * g + self.ortho_smooth * (avg - P)
            lim = (self.ortho_max_move * h)[..., None]
            nrm = np.linalg.norm(step, axis=-1, keepdims=True)
            step = step * np.minimum(1.0, lim / np.maximum(nrm, 1e-12))
            accepted = False
            for _ls in range(6):
                Q = P.copy()
                Q[free] = self.projector.project_array(P[free] + step[free], k_neighbors=10)
                if not interior_only:
                    for a, (j, ii) in enumerate(u_nodes):
                        if len(ii):
                            Q[ii, j, :] = self._closest_on_polyline_batch(
                                u_dense[a], P[ii, j, :] + step[ii, j, :])
                    for b, (i, jj) in enumerate(v_nodes):
                        if len(jj):
                            Q[i, jj, :] = self._closest_on_polyline_batch(
                                v_dense[b], P[i, jj, :] + step[i, jj, :])
                EQ = self._ortho_energy(Q, self._local_scale(Q))
                if EQ < E - 1e-9:
                    accepted = True
                    break
                step = step * 0.5
            if not accepted:
                break
            gain = (E - EQ) / max(E, 1e-12)
            P = Q
            S, _m, _x = self._ortho_score(P)
            if S < best_S:
                best_S, best_P = S, P.copy()
            if gain < 1e-6:
                break
        if interior_only:
            return best_P
        S1, m1, x1 = self._ortho_score(best_P)
        j1m, j1x = self._isolines_jitter(best_P)
        if (x1 > x0 + self.ortho_guard or j1m > j0m + self.ortho_jit_guard
                or S1 >= S0 - 1e-6):
            print(f"[Ortho] rollback: mean {m0:.1f}->{m1:.1f}, max {x0:.1f}->{x1:.1f}, "
                  f"jit {j0m:.1f}->{j1m:.1f}; kept original")
            best_P, m1, x1, j1m, j1x = P0, m0, x0, j0m, j0x
        self._last_ang_dev = (m1, x1)
        msg = (f"[Ortho] mean {m0:.1f}->{m1:.1f} | max {x0:.1f}->{x1:.1f} | "
               f"jit {j0m:.1f}/{j0x:.1f}->{j1m:.1f}/{j1x:.1f} deg (Wmax={lam:.0f})")
        ca = self._patch_corner_angles(best_P)
        msg += f"\n[Corners] {ca[0]:.0f} {ca[1]:.0f} {ca[2]:.0f} {ca[3]:.0f} deg"
        if min(ca) < 40.0:
            msg += " <- acute patch corner: square cells impossible there, move that corner"
        if x1 > 15.0:
            _dv, wi, wj, _wk, wa = self._worst_angle_info(best_P)
            mn, asp, ai, aj = self._grid_health(best_P)
            msg += (f"\n[Diag] worst angle {wa:.1f} deg at node ({wi},{wj}); "
                    f"min edge {mn:.2f} mm; aspect {asp:.1f} at cell ({ai},{aj})")
        print(msg)
        return best_P

    def _clear_corner_labels(self):
        for a in getattr(self, "_corner_label_actors", []):
            try:
                self.plotter.remove_actor(a)
            except Exception:
                pass
        self._corner_label_actors = []

    def _update_corner_labels(self, P):
        self._clear_corner_labels()
        ca = self._patch_corner_angles(P)
        nu, nv, _ = P.shape
        pos = [(0, 0), (nu - 1, 0), (nu - 1, nv - 1), (0, nv - 1)]
        for (i, j), a in zip(pos, ca):
            col = "lime" if 60.0 <= a <= 120.0 else ("orange" if 45.0 <= a <= 135.0 else "red")
            act = self.plotter.add_point_labels(
                [P[i, j] + np.array([0.0, 0.0, 1.5])], [f"{a:.0f}"],
                font_size=16, text_color=col, shape=None,
                always_visible=True, pickable=False, point_size=1)
            self._corner_label_actors.append(act)

    def show(self):
        self.plotter.show()


if __name__ == "__main__":
    part_mesh = create_half_cylinders_fillet_part(
        radius=20.0,
        fillet_radius=5.0,
        angle_deg=45.0,
        length=65.0,
    )

    widget = FacePatchSweepWidget(part_mesh, snap_tolerance=1.2)
    widget.show()
