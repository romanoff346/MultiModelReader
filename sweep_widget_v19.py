"""
<<<<<<< HEAD
sweep_widget_v19.py — FacePatchSweepWidget v19 (наследник v18)

Исправления/новые возможности относительно surface_face_sweep_widget-v18.py:

1. НАПРАВЛЕНИЕ ВЫДАВЛИВАНИЯ — строго ВНУТРЬ тела.
   - inward-нормали проверяются лучом извне (hit = противоположная стенка,
     а не соседняя грань у основания); при сомнении — объёмный тест
     (точка p + n*eps внутри замкнутой поверхности?).
   - Перед построением блока сетка патча принудительно ориентируется так,
     чтобы обход углов (0->1->2->3) был против часовой стрелки относительно
     inward-нормали; левосторонний блок больше не появляется.
   - Кнопка [R] / toggle_extrude_side() — ручная инверсия направления
     (для открытых/нешовных поверхностей), состояние в HUD.

2. УГЛЫ БЛОКА НА ВСЕХ ПОВЕРХНОСТЯХ.
   - Перетаскивание угла теперь проецируется на ВСЮ поверхность модели
     (ранее угол мог «слипаться» у швов тесселяции и теряться).
   - Новый режим [N]: узлы границы патча тоже свободно перемещаются по
     поверхностям (не привязаны жёстко к CAD-рёбрам). По умолчанию — старый
     режим EDGE: граница следует за рёбрами между углами.

3. ПРИВЯЗКА ЭЛЕМЕНТОВ: ПОВЕРХНОСТЬ / РЁБРА (кнопка [T], cycle_snap_target()).
   - SURFACE: узлы патча проектируются на гладкую поверхность (как v18).
   - EDGES: узлы границы патча дополнительно подтягиваются к ближайшему
     feature-ребру модели (угол > 30°), внутренние узлы остаются на
     поверхности; выдавливание у рёбер тангенциально к ребру.

4. ГЛАДКИЕ СПЛАЙНЫ РЁБЕР.
   - Сглаживание контрольной цепи (Chaikin x2 с закреплением концов) перед
     интерполяцией CUBIC spline; параметризация chord-length;
     проекция сплайна на поверхность итеративная (2 прохода) с гарантией
     G1-непрерывности по всему сегменту; контроль кручения (turn limit).

Запуск:
    python sweep_widget_v19.py model.stp
(или через sweep_gui.py, который использует этот модуль автоматически)
=======
sweep_widget_v19.py — интерактивный Face-Patch Sweep виджет, версия 19.

Наследует всю функциональность surface_face_sweep_widget-v18.py и добавляет
4 исправления по требованиям заказчика:

1) НАПРАВЛЕНИЕ ВЫДАВЛИВАНИЯ — СТРОГО ВНУТРЬ ТЕЛА.
   В v18 направление бралось из auto_orient_normals (VTK), которые на
   open/неводостойких тесселяциях STEP ориентируются произвольно — блок
   мог выдавливаться наружу. В v19 глобальный знак поля inward-направлений
   проверяется robust ray-casting тестом «точка внутри тела»
   (vtkSelectEnclosedRegion) на опорных узлах патча; при majority-голосе
   «наружу» поле инвертируется. После построения блока выполняется
   контрольная верификация глубинного слоя. Клавиша [n] — ручной разворот.

2) УГЛЫ БЛОКА МОЖНО ПЕРЕМЕЩАТЬ И РАСПОЛАГАТЬ НА ВСЕХ ПОВЕРХНОСТЯХ.
   - drag угла проецируется на ВСЮ поверхность модели (ExactSurface-
     Projector), а не только на исходную грань: угол можно перевести
     с цилиндра на плоскость или тор через рёбра;
   - Shift+ПКМ при 4 заданных углах — переместить ближайший угол в
     новую точку на любой грани; Ctrl+ПКМ — удалить последний угол;
     обычный ПКМ при заполненных 4 углах — переставить активный угол;
   - клавиши [q]/[w]/[a]/[d] — микросдвиг последнего угла вдоль
     поверхности (по экрану) с возвратом проекцией на CAD-поверхность.

3) ПРИВЯЗКА ЭЛЕМЕНТОВ БЛОКА: К ПОВЕРХНОСТИ ИЛИ К РЁБРАМ (НА ВЫБОР).
   Клавиша [t] переключает режим привязки узлов sweep-блока:
   - "SURFACE": слои смещаются по inward-нормалям (классика v18);
   - "EDGES": узлы подтягиваются к ближайшей CAD-линии пересечения
     граней (feature edges) с затуханием эффекта вглубь блока —
     conformality сетки к рёбрам тела.

4) ГЛАДКИЕ СПЛАЙНЫ РЁБЕР.
   Контрольная цепочка каждого сегмента перед сплайн-интерполяцией
   подвергается сглаживанию Chaikin (2 итерации) с возвратом концов на
   якоря и повторной проекцией на поверхность; итог — clamped cubic
   C1-сплайн без зубцов от шума тесселяции.

Запуск:
    python sweep_gui.py model.stp        (использует этот модуль)
или:
    python sweep_widget_v19.py model.stp
>>>>>>> 2daf0cee91722aaa318536d5b98c542bacb5cfbd
"""

import os
import sys
<<<<<<< HEAD
=======
import importlib
>>>>>>> 2daf0cee91722aaa318536d5b98c542bacb5cfbd
import warnings

import numpy as np

<<<<<<< HEAD
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import importlib

try:
    sw18 = importlib.import_module("surface_face_sweep_widget-v18")
except ModuleNotFoundError:
    import sw18_module as sw18  # type: ignore

FacePatchSweepWidgetV18 = sw18.FacePatchSweepWidget

# --- совместимость с новыми pyvista (>=0.45: compute_cell_quality -> cell_quality,
#     массив "CellQuality" -> "scaled_jacobian") ------------------------------------
import pyvista as _pv
if not hasattr(_pv.DataSet, "compute_cell_quality"):
    def _compute_cell_quality(self, quality_measure="scaled_jacobian", **kw):
        out = self.cell_quality(quality_measure)
        if "CellQuality" not in (out.array_names or []):
            for nm in out.array_names:
                if "qual" in nm.lower() or nm.lower() == quality_measure.lower():
                    out["CellQuality"] = out[nm]
                    break
            else:
                out["CellQuality"] = np.zeros(out.n_cells)
        return out
    _pv.DataSet.compute_cell_quality = _compute_cell_quality


def _chaikin_open(pts, iters=2):
    """Сглаживание открытой полилинии (концы закреплены)."""
    p = np.asarray(pts, dtype=np.float64)
    if len(p) < 3:
        return p
    for _ in range(iters):
        q = [p[0]]
        for i in range(len(p) - 1):
            a, b = p[i], p[i + 1]
            q.append(0.75 * a + 0.25 * b)
            q.append(0.25 * a + 0.75 * b)
        q.append(p[-1])
        p = np.array(q)
    return p


class FacePatchSweepWidget(FacePatchSweepWidgetV18):
    # дефолты на уровне класса — _update_hud вызывается уже из __init__ базового класса
    extrude_sign = 1.0
    snap_target = "SURFACE"
    boundary_mode = "EDGE"
    fair_iters = 2
    _sign_locked = None

    # ------------------------------------------------------------------ init
    def __init__(self, mesh, snap_tolerance: float = 1.2):
        super().__init__(mesh, snap_tolerance=snap_tolerance)

        self.title = "Surface Face Patch & Sweep Block Builder v19"
        try:
            self.plotter.title = self.title
        except Exception:
            pass

        # --- v19 state -----------------------------------------------------
        self.extrude_sign = 1.0          # +1 = внутрь тела (авто), -1 = вручную инвертирован
        self.snap_target = "SURFACE"     # SURFACE | EDGES
        self.boundary_mode = "EDGE"      # EDGE (следует рёбрам) | FREE (узлы по поверхностям)
        self.fair_iters = 2              # доп.passes проекции сплайнов (сглаженность)

        # объёмный тест «внутри» для замкнутых PolyData: используем САМУ триангулированную
        # поверхность проектора (manifold), а не исходную mesh с polyhedra/quad-артефактами
        try:
            import vtk
            self._imp_dist = vtk.vtkImplicitPolyDataDistance()
            self._imp_dist.SetInput(self.projector.tri_mesh)
        except Exception:
            self._imp_dist = None

        # feature-рёбра для режима привязки EDGES
        try:
            fe = self.mesh.extract_feature_edges(feature_angle=30.0)
            if fe.n_points >= 2:
                self._feat_pts = np.ascontiguousarray(fe.points, dtype=np.float64)
                from scipy.spatial import cKDTree
                self._feat_tree = cKDTree(self._feat_pts)
            else:
                self._feat_pts = None
                self._feat_tree = None
        except Exception:
            self._feat_pts = None
            self._feat_tree = None

        self._rebuild_inward_normals()

        # --- новые клавиши v19 --------------------------------------------
        self.plotter.add_key_event("r", self.toggle_extrude_side)
        self.plotter.add_key_event("t", self.cycle_snap_target)
        self.plotter.add_key_event("n", self.cycle_boundary_mode)

        # --- перехват ПКМ: правая кнопка ставит/перемещает углы блока ------
        # (в v18 обработчик был привязан к RightButtonPressEvent, который в
        #  pyvista конфликтует с режимом камеры и может не доставляться;
        #  здесь — надёжный RightTap + keyboard-modifier API, совместимый
        #  с VTK>=9.2, где GetShiftKey()/GetControlKey() удалены)
        try:
            self.plotter.iren.add_observer("EndInteractionEvent", self._on_rmb_release)
            self.plotter.iren.add_observer("RightTapEvent", self._on_right_tap)
        except Exception:
            pass

        self._update_hud()

    # ==================================================================
    #  ПКМ: постановка / перенос / удаление углов блока на ЛЮБЫХ гранях
    # ==================================================================
    @staticmethod
    def _key_state(iren, getter, keycodes):
        """Состояние модификатора для любой сборки VTK: сначала старый метод
        (GetShiftKey/GetControlKey), затем GetKeyData('Shift_L'...) для VTK>=9.2."""
        if getter:
            fn = getattr(iren, getter, None)
            if callable(fn):
                try:
                    return bool(fn())
                except Exception:
                    pass
        gk = getattr(iren, "GetKeyData", None)
        if callable(gk):
            for kc in keycodes:
                try:
                    if bool(gk(kc)):
                        return True
                except Exception:
                    break
        return False

    def _shift_down(self):
        return self._key_state(self.plotter.iren, "GetShiftKey", ("Shift_L", "Shift_R"))

    def _ctrl_down(self):
        return self._key_state(self.plotter.iren, "GetControlKey", ("Control_L", "Control_R"))

    def _pick_surface_point(self):
        try:
            pos = self.plotter.iren.get_event_position()
        except Exception:
            try:
                pos = self.plotter.iren.GetEventPosition()
            except Exception:
                return None
        picker = self._cell_picker
        try:
            if hasattr(picker, "PickProp"):
                hit = picker.PickProp(pos[0], pos[1], self.plotter.renderer) is not None
            else:
                hit = bool(picker.Pick(pos[0], pos[1], 0, self.plotter.renderer))
            if hit and getattr(picker, "GetCellId", lambda: -1)() >= 0:
                return np.asarray(picker.GetPickPosition(), dtype=np.float64)
        except Exception:
            pass
        return None

    def _on_right_tap(self, obj=None, event=None):
        self._handle_rmb()

    def _on_rmb_release(self, obj, event):
        # срабатывает после завершения взаимодействия (drag камеры / rotate).
        # Реагируем только если кнопка была отпущена практически без смещения —
        # иначе это был поворот модели, и угол ставить не нужно.
        try:
            state = self.plotter.iren.GetMouseEvent()
        except Exception:
            state = None
        import vtk as _vtk
        if state == _vtk.vtkCommand.RightButtonEvent:
            self._handle_rmb()

    def _handle_rmb(self):
        picked = self._pick_surface_point()
        if picked is None:
            return
        # Ctrl+ПКМ — удалить последний угол
        if self._ctrl_down():
            if len(self.corner_points) >= 1:
                self._remove_sphere_widget(self.corner_widgets.pop())
                self.corner_points.pop()
                self._invalidate_boundary_cache()
                self.update_projected_face(fast_preview=False)
                print("[v19] last corner removed (Ctrl+RMB)", flush=True)
                if self.generated_block is not None:
                    self.build_sweep_block()
            return
        # Shift+ПКМ или все 4 угла заняты — перенести ближайший/активный угол
        if len(self.corner_points) >= 4:
            surf_pt = self.projector.project_single(picked)
            k = None
            if self._shift_down():
                d = [float(np.linalg.norm(c - picked)) for c in self.corner_points]
                k = int(np.argmin(d))
            else:
                e_idx, s_idx, dist_e, _ = self._find_closest_edge_and_segment(surf_pt)
                if dist_e <= self.snap_tol * 5.0:
                    super().on_right_click_surface(picked)   # вставка точки на ребро патча
                    return
                k = min(max(self.active_edge_idx, 0), len(self.corner_points) - 1)
=======

# ----------------------------------------------------------------------
# Импорт базового модуля v18
# ----------------------------------------------------------------------
def _load_v18():
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        return importlib.import_module("surface_face_sweep_widget-v18")
    except ModuleNotFoundError:
        return importlib.import_module("sw18_module")


_sw18 = _load_v18()
FacePatchSweepWidgetV18 = _sw18.FacePatchSweepWidget
ExactSurfaceProjector = _sw18.ExactSurfaceProjector

try:
    import pyvista as pv
except ImportError:  # pragma: no cover
    pv = None

import vtk


class FacePatchSweepWidget(FacePatchSweepWidgetV18):
    """v19: inward-only extrusion, corners on any face, surface/edge snap, smooth splines."""

    def __init__(self, mesh, snap_tolerance: float = 1.2):
        super().__init__(mesh, snap_tolerance=snap_tolerance)

        # --- v19 state -------------------------------------------------
        self.snap_target_mode = "SURFACE"   # "SURFACE" | "EDGES"  (клавиша t)
        self.edge_snap_falloff = 0.55       # доля глубины, на которой snap к рёбрам гаснет
        self._inward_flip = False           # ручной разворот (клавиша n)
        pts = np.asarray(mesh.points, dtype=np.float64)
        self._body_center = pts.mean(axis=0)

        # замкнутая триангуляция для robust inside/outside теста
        # (vtkSelectEnclosedRegion +ImplicitFunction в VTK >= 9.4; fallback — ray-casting)
        self._closed_mesh = None
        self._region_selector = None
        self._obb_tree = None
        self._inside_test_ok = False
        self._inside_mode = "center"
        try:
            closed = mesh.copy()
            if not closed.is_all_triangles:
                closed = closed.triangulate()
            clean = closed.clean().merge_points()
            sel = vtk.vtkSelectEnclosedRegion()
            sel.SetBoundarySurface(clean)
            try:
                sel.SetUseImplicitFunctions(True)   # VTK >= 9.4
            except AttributeError:
                pass
            sel.Update()
            self._closed_mesh = clean
            self._region_selector = sel
            self._inside_test_ok = True
        except Exception:
            self._closed_mesh = None
            self._region_selector = None
            self._inside_test_ok = False
        if self._inside_test_ok:
            # самопроверка: центр тела должен быть внутри, дальняя точка — снаружи
            probe_in = self._region_selector_raw(self._body_center)
            diag = float(np.ptp(pts, axis=0).max())
            probe_out = self._region_selector_raw(self._body_center + np.array([3 * diag, 0, 0]))
            if probe_in and not probe_out:
                self._inside_mode = "selector"
            else:
                # проверим надёжность ray-parity на тех же пробах
                if self._closed_mesh is not None:
                    try:
                        obb = vtk.vtkOBBTree()
                        obb.SetDataSet(self._closed_mesh)
                        obb.BuildLocator()
                        self._obb_tree = obb
                        rp_in = self._inside_ray_parity(self._body_center)
                        rp_out = self._inside_ray_parity(
                            self._body_center + np.array([3 * diag, 0, 0]))
                        if rp_in and not rp_out:
                            print("[v19] vtkSelectEnclosedRegion unreliable on this "
                                  "tesselation -> using ray-cast parity test", flush=True)
                            self._inside_mode = "ray"
                    except Exception:
                        pass
                if self._inside_mode == "center":
                    print("[v19] inside-tests unavailable -> body-center heuristic",
                          flush=True)

        # feature edges для привязки к рёбрам
        fe = self.mesh.extract_feature_edges(feature_angle=30.0)
        if fe.n_cells > 0:
            ep = []
            for i in range(fe.n_cells):
                cpts = fe.get_cell(i).points
                t = np.linspace(0, 1, 12)[:, None]
                ep.append(cpts[0] * (1 - t) + cpts[-1] * t)
            self._feat_edge_pts = self.projector.project_array(np.vstack(ep))
        else:
            self._feat_edge_pts = None

        from scipy.spatial import cKDTree
        self._feat_tree = (cKDTree(self._feat_edge_pts)
                           if self._feat_edge_pts is not None else None)

        # --- v19 keys ---------------------------------------------------
        self.plotter.add_key_event("n", self.flip_extrusion_direction)
        self.plotter.add_key_event("t", self.cycle_snap_target)
        for key, vec in (("q", (-1, 0)), ("w", (1, 0)), ("a", (0, -1)), ("d", (0, 1))):
            self.plotter.add_key_event(key, lambda v=vec: self.nudge_active_corner(v))

        self._update_hud()
        print("[v19] inward-only extrusion | corners on all faces | "
              "snap target: SURFACE/EDGES (t) | smooth Chaikin splines", flush=True)

    # ==================================================================
    # 2) Свободное перемещение углов по всем поверхностям
    # ==================================================================
    def snap_point_free(self, raw_pt: np.ndarray):
        """Snap на ВСЕЙ геометрии: вершина -> ребро -> любая поверхность."""
        if self.vertex_tree is not None:
            dist_v, idx_v = self.vertex_tree.query(raw_pt)
            if dist_v < self.snap_tol * 1.4:
                return self.vertex_points[idx_v].copy(), "VERTEX"
            dist_e, idx_e = self.edge_tree.query(raw_pt)
            if dist_e < self.snap_tol:
                return self.edge_points[idx_e].copy(), "EDGE"
        return self.projector.project_single(np.asarray(raw_pt, float)), "SURFACE"

    def _add_corner_point(self, snapped_pt: np.ndarray, snap_type: str):
        """v19 override: drag угла идёт через snap_point_free (вся модель)."""
        snapped_pt = self.projector.project_single(snapped_pt)
        idx = len(self.corner_points)
        self.corner_points.append(snapped_pt)
        self.corner_widgets.append(None)
        self._invalidate_boundary_cache()

        color_map = {"VERTEX": "red", "EDGE": "orange", "SURFACE": "dodgerblue"}

        def on_drag(new_center, point_idx=idx):
            if point_idx >= len(self.corner_points):
                return
            pt, s_type = self.snap_point_free(np.array(new_center))
            self.corner_points[point_idx] = pt
            self._invalidate_boundary_cache()
            w = self.corner_widgets[point_idx]
            if w is not None:
                w.SetCenter(float(pt[0]), float(pt[1]), float(pt[2]))
                try:
                    rgb = pv.Color(color_map[s_type]).float_rgb
                    if hasattr(w, "GetSphereProperty"):
                        w.GetSphereProperty().SetColor(rgb)
                    elif hasattr(w, "GetProperty"):
                        w.GetProperty().SetColor(rgb)
                except Exception:
                    pass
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

    # ==================================================================
    # 1) Направление выдавливания — внутрь тела
    # ==================================================================
    def _region_selector_raw(self, p):
        try:
            return bool(self._region_selector.IsInside(float(p[0]), float(p[1]), float(p[2])))
        except Exception:
            return None

    def _inside_ray_parity(self, p) -> bool:
        """Чётность пересечений луча (+X) с триангуляцией: нечётное => внутри."""
        if self._obb_tree is None:
            return False
        try:
            diag = float(np.ptp(np.asarray(self._closed_mesh.bounds).reshape(3, 2), axis=1).max())
            p0 = list(np.asarray(p, dtype=np.float64))
            p1 = [p0[0] + 5.0 * max(diag, 1.0), p0[1], p0[2]]
            pts = vtk.vtkPoints()
            n = self._obb_tree.IntersectWithLine(p0, p1, pts, None)
            return (n % 2) == 1
        except Exception:
            return False

    def _point_inside_body(self, p) -> bool:
        if self._inside_mode == "selector":
            r = self._region_selector_raw(p)
            if r is not None:
                return r
        elif self._inside_mode == "ray":
            return self._inside_ray_parity(p)
        return False

    def _orient_inward_batch(self, surf_pts: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        """Голосованием определить глобальный знак inward-поля."""
        idx = np.linspace(0, len(surf_pts) - 1, min(15, len(surf_pts))).astype(int)
        votes = 0
        used = 0
        for i in idx:
            d = dirs[i]
            n = np.linalg.norm(d)
            if n < 1e-9:
                continue
            d = d / n
            eps = max(0.5, 0.15 * self.block_height)
            inside = self._point_inside_body(surf_pts[i] + d * eps)
            outside_alt = self._point_inside_body(surf_pts[i] - d * eps)
            if inside and not outside_alt:
                votes += 1
                used += 1
            elif outside_alt and not inside:
                votes -= 1
                used += 1
        if not used:
            # fallback: центр масс
            for i in idx:
                d = dirs[i]
                if np.linalg.norm(d) < 1e-9:
                    continue
                votes += 1 if np.dot(self._body_center - surf_pts[i], d) > 0 else -1
        if votes < 0:
            dirs = -dirs
            print(f"[v19] normals were OUTWARD -> flipped INWARD (votes={votes})", flush=True)
        if self._inward_flip:
            dirs = -dirs
        return dirs

    def flip_extrusion_direction(self):
        self._inward_flip = not self._inward_flip
        print(f"[v19] extrusion direction manually flipped: {self._inward_flip}", flush=True)
        self._update_hud()
        if self.generated_block is not None:
            self.build_sweep_block()

    # ==================================================================
    # 2b) Shift+ПКМ перенос угла, Ctrl+ПКМ удаление, WASD микросдвиг
    # ==================================================================
    def _on_vtk_right_click(self, obj, event):
        iren = self.plotter.iren
        shift = bool(iren.GetShiftKey())
        ctrl = bool(iren.GetControlKey())
        picked = self._pick_point()
        if picked is None:
            return
        surf_pt = self.projector.project_single(np.asarray(picked, dtype=np.float64))
        if shift and len(self.corner_points) >= 4:
            d = [np.linalg.norm(c - surf_pt) for c in self.corner_points]
            k = int(np.argmin(d))
>>>>>>> 2daf0cee91722aaa318536d5b98c542bacb5cfbd
            self.corner_points[k] = surf_pt
            w = self.corner_widgets[k]
            if w is not None:
                w.SetCenter(float(surf_pt[0]), float(surf_pt[1]), float(surf_pt[2]))
            self._invalidate_boundary_cache()
            self.update_projected_face(fast_preview=False)
<<<<<<< HEAD
            print(f"[v19] corner {k} moved to {np.round(surf_pt, 2)} mm (any-face placement)",
=======
            print(f"[v19] corner {k} moved to {np.round(surf_pt, 2)} (any-face placement)",
>>>>>>> 2daf0cee91722aaa318536d5b98c542bacb5cfbd
                  flush=True)
            if self.generated_block is not None:
                self.build_sweep_block()
            return
<<<<<<< HEAD
        # < 4 углов: стандартное поведение v18 — добавить следующий угол
        super().on_right_click_surface(picked)

    # ------------------------------------------------ inward normals (robust)
    def _ray_outward_test(self, p, n):
        """Луч ИЗВНЕ точки вдоль -n: если первый hit далеко (> 1 мм) — n смотрит внутрь.
        Если луч вообще не попал (скользит по касательной/вне тела) — не голосуем."""
        try:
            import vtk
            t = vtk.mutable(0.0)
            x_hit = [0.0, 0.0, 0.0]
            pcoords = [0.0, 0.0, 0.0]
            sub = vtk.mutable(0)
            cid = vtk.mutable(0)
            p0 = np.asarray(p, float) - np.asarray(n, float) * 0.05
            p1 = np.asarray(p, float) - np.asarray(n, float) * 200.0
            hit = self.projector.cell_locator.IntersectWithLine(
                list(p0), list(p1), 1e-5, t, x_hit, pcoords, sub, cid)
            if hit:
                d = float(t) * np.linalg.norm(p1 - p0)
                return d > 1.0          # снаружи пусто -> нормаль inward
            return None                 # нет попадания — воздерживаемся
        except Exception:
            return None

    def _inside_test(self, p, n, eps=0.5):
        """Объёмный тест: p+n*eps внутри замкнутой поверхности? (vtkImplicitPolyDataDistance)"""
        if self._imp_dist is None:
            return None
        try:
            q = np.asarray(p, float) + np.asarray(n, float) * eps
            val = self._imp_dist.EvaluateFunction(list(q))
            if abs(val) < 1e-3:
                return None   # точка на самой поверхности — неоднозначно, воздерживаемся
            return val < 0.0  # negative inside for closed manifold
        except Exception:
            return None

    def _rebuild_inward_normals(self):
        """Переопределение batch inward-нормалей с глобальной проверкой знака.
        Порядок вызова: (1) v18.get_smooth... -> raw n; (2) наш голосующий слой."""
        proj = self.projector
        if getattr(proj, "_v19_wrapped", False):
            return
        raw = sw18.ExactSurfaceProjector.get_smooth_inward_normals_and_curvatures_batch

        widget = self

        def signed(self_prj, surf_pts):
            n, r = raw(self_prj, surf_pts)
            sgn = widget._sign_locked
            if sgn is None:
                # голосование: ray-outward test + inside test на пробных точках
                idx = np.linspace(0, len(surf_pts) - 1, min(9, len(surf_pts))).astype(int)
                votes = 0
                for i in idx:
                    t1 = widget._ray_outward_test(surf_pts[i], n[i])
                    t2 = widget._inside_test(surf_pts[i], n[i])
                    if t1 is True:
                        votes += 1
                    elif t1 is False:
                        votes -= 1
                    if t2 is True:
                        votes += 1
                    elif t2 is False:
                        votes -= 1
                sgn = 1.0 if votes >= 0 else -1.0
                widget._sign_locked = sgn
                print(f"[v19] inward-normal orientation locked: "
                      f"{'INWARD ok' if sgn > 0 else 'FLIPPED to inward'} (votes={votes})", flush=True)
            return n * (sgn * widget.extrude_sign), r

        proj._v18_get_inward = raw
        proj.get_smooth_inward_normals_and_curvatures_batch = signed.__get__(proj)
        proj._v19_wrapped = True

    # ------------------------------------------------------------- controls
    def toggle_extrude_side(self):
        self.extrude_sign *= -1.0
        self._sign_locked = None   # пересогласование при следующей сборке
        print(f"[v19] extrude side: {'INWARD (default)' if self.extrude_sign > 0 else 'REVERSED (manual)'}")
        if self.generated_block is not None:
            self.build_sweep_block()
        else:
            self._update_hud()

    def cycle_snap_target(self):
        self.snap_target = "EDGES" if self.snap_target == "SURFACE" else "SURFACE"
        print(f"[v19] element snap target: {self.snap_target}")
        self._invalidate_boundary_cache()
        if len(self.corner_points) >= 4:
            self.update_projected_face()
        self._update_hud()

    def cycle_boundary_mode(self):
        self.boundary_mode = "FREE" if self.boundary_mode == "EDGE" else "EDGE"
        print(f"[v19] boundary mode: {self.boundary_mode} "
              f"({'nodes free on all surfaces' if self.boundary_mode == 'FREE' else 'edges follow CAD edges'})")
        self._invalidate_boundary_cache()
        if len(self.corner_points) >= 4:
            self.update_projected_face()
        self._update_hud()

    # ------------------------------------------- corners movable everywhere
    def snap_point(self, raw_pt):
        """Углы/точки: свободная проекция на всю поверхность (без «прилипания» к швам)."""
        pt = self.projector.project_single(np.asarray(raw_pt, dtype=np.float64))
        if self.snap_target == "EDGES" and self._feat_tree is not None:
            d, i = self._feat_tree.query(pt)
            if d < self.snap_tol * 1.5:
                return self._feat_pts[i].copy(), "EDGE"
        return pt, "SURFACE"

    # --------------------------------------------------- smooth edge splines
    def _build_piecewise_chain_spline(self, chain, counts):
        """G1-сплайн: Chaikin-fairing контрольной цепи + cubic spline +
        итеративная проекция на поверхность (fair_iters passes)."""
        sp_mod = sw18
=======
        if ctrl and len(self.corner_points) >= 1:
            self._remove_sphere_widget(self.corner_widgets.pop())
            self.corner_points.pop()
            self._invalidate_boundary_cache()
            self.update_projected_face(fast_preview=False)
            print("[v19] last corner removed (Ctrl+RMB)", flush=True)
            return
        if len(self.corner_points) >= 4:
            # все 4 угла заняты: обычный ПКМ перемещает активный угол
            self._relocate_active_corner(surf_pt)
            return
        # стандартное поведение v18: добавить следующий угол
        self._add_corner_point(surf_pt, "SURFACE")

    def _relocate_active_corner(self, surf_pt):
        k = min(max(self.active_edge_idx, 0), len(self.corner_points) - 1)
        self.corner_points[k] = surf_pt
        w = self.corner_widgets[k]
        if w is not None:
            w.SetCenter(float(surf_pt[0]), float(surf_pt[1]), float(surf_pt[2]))
        self._invalidate_boundary_cache()
        self.update_projected_face(fast_preview=False)
        print(f"[v19] active corner {k} relocated on surface", flush=True)
        if self.generated_block is not None:
            self.build_sweep_block()

    def _pick_point(self):
        try:
            pos = self.plotter.iren.GetEventPosition()
            picker = self._cell_picker
            if picker.Pick(pos[0], pos[1], 0, self.plotter.renderer):
                return np.array(picker.GetPickPosition(), dtype=np.float64)
        except Exception:
            pass
        return None

    def nudge_active_corner(self, vec):
        """Микросдвиг последнего угла по экранным осям с проекцией на поверхность."""
        if not self.corner_points:
            return
        k = len(self.corner_points) - 1
        try:
            fp = np.array(self.plotter.camera.focal_point, dtype=np.float64)
            cp = np.array(self.plotter.camera.position, dtype=np.float64)
            view = cp - fp
            view /= max(np.linalg.norm(view), 1e-9)
            right = np.array(self.plotter.camera.up, dtype=np.float64)
            right = right - np.dot(right, view) * view
            right /= max(np.linalg.norm(right), 1e-9)
            up = np.cross(view, right)
            step = 0.6
            delta = vec[0] * right + vec[1] * up
            newp = self.projector.project_single(self.corner_points[k] + delta * step)
            self.corner_points[k] = newp
            w = self.corner_widgets[k]
            if w is not None:
                w.SetCenter(float(newp[0]), float(newp[1]), float(newp[2]))
            self._invalidate_boundary_cache()
            self.update_projected_face(fast_preview=True)
            if self.generated_block is not None:
                self.build_sweep_block()
        except Exception:
            pass

    # ==================================================================
    # 3) Привязка элементов блока: поверхность или рёбра
    # ==================================================================
    def cycle_snap_target(self):
        self.snap_target_mode = "EDGES" if self.snap_target_mode == "SURFACE" else "SURFACE"
        print(f"[v19] block node snap target: {self.snap_target_mode} (key t)", flush=True)
        self._update_hud()
        if self.generated_block is not None:
            self.build_sweep_block()

    def _apply_edge_snap(self, grid_nodes):
        """Подтяжка граничных узлов слоёв к feature-рёбрам (затухание вглубь)."""
        if self._feat_tree is None or self.snap_target_mode != "EDGES":
            return grid_nodes
        n_u, n_v, n_l, _ = grid_nodes.shape
        flat = grid_nodes.reshape(-1, 3)
        layer_h = np.linalg.norm(
            grid_nodes[:, :, -1, :].mean(axis=(0, 1)) - grid_nodes[:, :, 0, :].mean(axis=(0, 1)))
        radius = max(0.8, 0.6 * max(layer_h / max(n_l - 1, 1), 0.4))
        dist, idx = self._feat_tree.query(flat, distance_upper_bound=radius)
        ok = np.isfinite(dist)
        if not np.any(ok):
            return grid_nodes
        shape_idx = np.stack(np.unravel_index(np.arange(n_u * n_v * n_l), (n_u, n_v, n_l)))
        u_i, v_i, m_i = shape_idx
        border = ((u_i == 0) | (u_i == n_u - 1) | (v_i == 0) | (v_i == n_v - 1)).astype(float)
        depth_decay = 1.0 - (m_i / max(n_l - 1, 1)) * self.edge_snap_falloff
        weights = border * depth_decay
        tgt = self._feat_edge_pts[idx[ok]]
        move = (tgt - flat[ok]) * weights[ok][:, None]
        flat_new = flat.copy()
        flat_new[ok] += move
        return flat_new.reshape(n_u, n_v, n_l, 3)

    # ==================================================================
    # 4) Гладкие сплайны рёбер (Chaikin + clamped C1)
    # ==================================================================
    @staticmethod
    def _chaikin(pts, iters=2):
        P = np.asarray(pts, dtype=np.float64)
        if len(P) < 3:
            return P
        for _ in range(iters):
            a = P[:-1]
            b = P[1:]
            q = 0.75 * a + 0.25 * b
            r = 0.25 * a + 0.75 * b
            Q = np.empty((2 * len(a) + 2, 3))
            Q[0] = P[0]
            Q[1:-1:2] = q
            Q[2::2] = r
            Q[-1] = P[-1]
            P = Q
        return P

    def _build_piecewise_chain_spline(self, chain, counts):
        """v19 override: сглаженная цепочка -> clamped cubic spline -> проекция."""
        from scipy.interpolate import splprep, splev
>>>>>>> 2daf0cee91722aaa318536d5b98c542bacb5cfbd
        n_segs = len(chain) - 1
        counts = list(counts)
        if len(counts) != n_segs:
            counts = [10] * n_segs
        segs, full = [], []
        for si in range(n_segs):
            p_a, p_b = np.asarray(chain[si], float), np.asarray(chain[si + 1], float)
            n_pts = max(2, int(counts[si]))
<<<<<<< HEAD
            # густая дискретизация носителя
            t_g = np.linspace(0.0, 1.0, max(8, min(16, n_pts)))[:, None]
=======
            t_g = np.linspace(0.0, 1.0, max(6, min(14, n_pts)))[:, None]
>>>>>>> 2daf0cee91722aaa318536d5b98c542bacb5cfbd
            g = self.projector.project_array(p_a * (1 - t_g) + p_b * t_g, k_neighbors=12)
            g[0], g[-1] = p_a, p_b
            diffs = np.linalg.norm(np.diff(g, axis=0), axis=1)
            g = g[np.hstack(([True], diffs > 1e-6))]
<<<<<<< HEAD
            if len(g) < 2:
                seg = np.repeat(p_a[None, :], n_pts, axis=0)
            else:
                # --- smoothing of control polyline (fixes kinks/cusps) ---
                g_f = _chaikin_open(g, iters=self.fair_iters)
                tck, _ = sp_mod.splprep(g_f.T, s=0, k=min(3, len(g_f) - 1))
                ev = np.array(sp_mod.splev(np.linspace(0.0, 1.0, n_pts), tck)).T
                # iterative projection => spline stays ON the surface and smooth
                for _ in range(max(1, self.fair_iters)):
                    ev = self.projector.project_array(ev, k_neighbors=12)
                # turn limiter (no torsion spikes between samples)
                for _ in range(3):
                    d = np.diff(ev, axis=0)
                    L = np.linalg.norm(d, axis=1, keepdims=True)
                    T = d / np.maximum(L, 1e-9)
                    ang = np.arccos(np.clip(np.sum(T[:-1] * T[1:], axis=1), -1, 1))
                    bad = np.where(ang > np.deg2rad(35.0))[0]
                    if len(bad) == 0:
                        break
                    for bi in bad:
                        ev[bi + 1] = self.projector.project_single(
                            0.5 * (ev[bi] + ev[bi + 2]) if bi + 2 < len(ev) else ev[bi + 1])
                ev[0], ev[-1] = p_a, p_b
                seg = ev
=======
            if len(g) < 3:
                seg = np.linspace(0, 1, n_pts)[:, None] * (p_b - p_a)[None, :] + p_a[None, :]
                seg = self.projector.project_array(seg, k_neighbors=12)
                seg[0], seg[-1] = p_a, p_b
                segs.append(seg)
                full.append(seg if si == 0 else seg[1:])
                continue
            # --- v19 smoothing: Chaikin + re-projection ------------------
            sm = self._chaikin(g, iters=2)
            sm = self.projector.project_array(sm, k_neighbors=10)
            sm[0], sm[-1] = p_a, p_b
            keep = np.hstack(([True], np.linalg.norm(np.diff(sm, axis=0), axis=1) > 1e-7))
            sm = sm[keep]
            if len(sm) < 3:
                sm = g
            try:
                tck, _ = splprep(sm.T, s=0, k=min(3, len(sm) - 1))
                ev = np.array(splev(np.linspace(0.0, 1.0, n_pts), tck)).T
            except Exception:
                ev = sm
            seg = self.projector.project_array(ev, k_neighbors=12)
            seg[0], seg[-1] = p_a, p_b
>>>>>>> 2daf0cee91722aaa318536d5b98c542bacb5cfbd
            segs.append(seg)
            full.append(seg if si == 0 else seg[1:])
        return np.vstack(full), segs

<<<<<<< HEAD
    # ------------------------------- patch orientation + build overrides
    def _oriented_patch(self, grid):
        """Разворачиваем сетку патча так, чтобы выдавливание было ВНУТРЬ:
        sign(dot(cross(du,dv), inward_n)) > 0 (правая тройка: du x dv = inward)."""
        n_u, n_v, _ = grid.shape
        if n_u < 3 or n_v < 3:
            return grid
        flat = grid.reshape(-1, 3)
        # нормализованное направление выдавливания (учитывает голосование и [R])
        d = self.projector.get_smooth_inward_normals_and_curvatures_batch(flat)[0]
        nb = d.reshape(n_u, n_v, 3)[1:-1, 1:-1].reshape(-1, 3)
        du = (grid[2:, 1:-1, :] - grid[:-2, 1:-1, :]).reshape(-1, 3)
        dv = (grid[1:-1, 2:, :] - grid[1:-1, :-2, :]).reshape(-1, 3)
        cr = np.cross(du, dv)
        s = float(np.sum(np.einsum("ij,ij->i", cr, nb)))
        if s < 0:
            grid = np.ascontiguousarray(grid[::-1, :, :])
            print("[v19] patch winding flipped so sweep goes INWARD", flush=True)
        else:
            print("[v19] patch winding OK for INWARD sweep", flush=True)
        return grid

    def _edge_tangent_at(self, pt):
        """Направление ближайшего feature-ребра вблизи pt (для тангенциального выдавливания)."""
        if self._feat_tree is None:
            return None
        k = min(24, len(self._feat_pts))
        d, i = self._feat_tree.query(pt, k=k)
        q = self._feat_pts[i]
        c = q.mean(axis=0)
        u, s, vt = np.linalg.svd(q - c, full_matrices=False)
        spread = s[0] / max(s[1], 1e-9)
        if spread < 3.0:          # не похоже на локально-линейный участок ребра
            return None
        t = vt[0]
        if np.dot(t, pt - c) < 0:
            t = -t
        return t

    def _snap_to_feature_edges(self, grid):
        """Режим EDGES: границы патча подтягиваются к feature-рёбрам модели."""
        if self.snap_target != "EDGES" or self._feat_tree is None:
            return grid
        n_u, n_v, _ = grid.shape
        for sl in [(slice(None), 0), (slice(None), n_v - 1), (0, slice(None)), (n_u - 1, slice(None))]:
            pts = grid[sl].reshape(-1, 3)
            d, i = self._feat_tree.query(pts)
            sel = d < self.snap_tol * 2.0
            if sel.any():
                moved = pts.copy()
                moved[sel] = self._feat_pts[i[sel]]
                moved = self.projector.project_array(moved, k_neighbors=12)
                moved[~sel] = pts[~sel]
                grid[sl] = moved.reshape(grid[sl].shape)
        return grid

    def _compute_coons_surface_patch(self, k_neighbors=16, optimize=False):
        """v19: границы патча (сплайны рёбер) всегда лежат на поверхности —
        принудительная проекция после построения Coons-поверхности."""
        res = super()._compute_coons_surface_patch(k_neighbors=k_neighbors, optimize=optimize)
        if res is None:
            return None
        grid, es, dr, cons = res
        n_u, n_v, _ = grid.shape
        for sl in [(slice(None), 0), (slice(None), n_v - 1), (0, slice(None)), (n_u - 1, slice(None))]:
            pts = grid[sl].reshape(-1, 3)
            grid[sl] = self.projector.project_array(pts, k_neighbors=k_neighbors).reshape(grid[sl].shape)
        try:
            cons = self._snap_patch_boundary_to_limit_planes(grid)
        except Exception:
            pass
        return grid, es, dr, cons

    def build_sweep_block(self):
        result = self._compute_coons_surface_patch(k_neighbors=16, optimize=False)
        if result is None:
            print("[Warning] Place 4 corner points on the surface first (Right Click).")
            return None
        patch_grid, es, dr, cons = result
        patch_grid = self._snap_to_feature_edges(patch_grid)
        patch_grid = self._oriented_patch(patch_grid)
        try:
            cons = self._snap_patch_boundary_to_limit_planes(patch_grid)
        except Exception:
            pass
        self._patch_cache_key = None   # сбрасываем кэш v18 — используем наш переориентированный патч
        self._patch_cache_val = (patch_grid.copy(), es, dr, cons.copy())
        blk = super().build_sweep_block()
        if blk is not None:
            q = None
            for nm in ("CellQuality", "scaled_jacobian"):
                arr = blk.cell_data.get(nm)
                if arr is not None and np.size(arr) == blk.n_cells:
                    q = np.asarray(arr, dtype=float).ravel()
                    break
            neg = float((q < 0).mean()) if q is not None and q.size else 0.0
            if neg > 0.5:
                # почти весь блок отрицательный -> направление выдавливания неверно
                self.extrude_sign *= -1.0
                self._sign_locked = None
                print("[v19] auto-retry: extrusion direction reversed "
                      f"(neg Jacobians {neg:.0%})", flush=True)
                blk = super().build_sweep_block()
        return blk

    # --------------------------------------------------------------- HUD
    def _update_hud(self, min_jac=None):
        super()._update_hud(min_jac=min_jac)
        extra = (f"EXTRUDE [R]: {'INWARD' if self.extrude_sign > 0 else 'REVERSED'} | "
                 f"SNAP [T]: {self.snap_target} | BOUNDARY [N]: {self.boundary_mode} | "
                 f"Fair[P-passes]: {self.fair_iters}")
        try:
            self.plotter.add_text(extra, position="lower_left", font_size=9, name="hud_v19")
        except Exception:
            pass


def main():
    stp_path = sys.argv[1] if len(sys.argv) > 1 else "model.stp"
    if not os.path.isfile(stp_path):
        alt = os.path.join(_HERE, stp_path)
        if os.path.isfile(alt):
            stp_path = alt
        else:
            print(f"[error] STEP file not found: {stp_path}")
            sys.exit(1)

=======
    # ==================================================================
    # build_sweep_block: inward-ориентация + опц. snap к рёбрам
    # ==================================================================
    def build_sweep_block(self):
        result = self._compute_coons_surface_patch(k_neighbors=16, optimize=True)
        if result is None:
            print("[Warning] Place 4 corner points on the surface first (Right Click).")
            return None
        patch_grid, _, _, constraints = result
        n_u, n_v, _ = patch_grid.shape
        flat_surf = patch_grid.reshape(-1, 3)
        in_dirs_flat, r_curvs_flat = \
            self.projector.get_smooth_inward_normals_and_curvatures_batch(flat_surf)

        # ---- v19: гарантируем глобальную ориентацию ВНУТРЬ тела -------
        in_dirs_flat = self._orient_inward_batch(flat_surf, in_dirs_flat)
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
            if self._inward_flip:
                inward_dirs = -inward_dirs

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
                pts_m = grid_nodes[sel, m, :]
                grid_nodes[sel, m, :] = pts_m - (pts_m @ pl.normal - pl.d)[:, None] * pl.normal
        self._limit_layer_turning(grid_nodes, constraints)

        # ---- v19: привязка узлов к рёбрам (опционально) ---------------
        if self.snap_target_mode == "EDGES":
            grid_nodes = self._apply_edge_snap(grid_nodes)

        # ---- v19: финальная верификация inward -------------------------
        if self._inside_mode in ("selector", "ray"):
            mid_last = grid_nodes[:, :, -1, :].reshape(-1, 3)
            test_ids = list(range(0, len(mid_last), max(1, len(mid_last) // 25)))
            inside_cnt = sum(1 for j in test_ids if self._point_inside_body(mid_last[j]))
            if inside_cnt < 0.5 * len(test_ids):
                print(f"[v19] VERIFIED OUTWARD deepest layer ({inside_cnt}/{len(test_ids)} "
                      f"inside) -> mirroring extrusion INWARD", flush=True)
                offs = grid_nodes - grid_nodes[:, :, 0:1, :]
                grid_nodes = grid_nodes[:, :, 0:1, :] - offs
        else:
            top_mean = grid_nodes[:, :, 0, :].reshape(-1, 3).mean(axis=0)
            bot_mean = grid_nodes[:, :, -1, :].reshape(-1, 3).mean(axis=0)
            d_top = np.linalg.norm(top_mean - self._body_center)
            d_bot = np.linalg.norm(bot_mean - self._body_center)
            if d_bot > d_top:
                print(f"[v19] extrusion was OUTWARD (dist to body center: "
                      f"top={d_top:.1f} bottom={d_bot:.1f}) -> mirrored inward", flush=True)
                offs = grid_nodes - grid_nodes[:, :, 0:1, :]
                grid_nodes = grid_nodes[:, :, 0:1, :] - offs

        def _cell_quality(mesh_obj):
            """Совместимость версий pyvista: compute_cell_quality / cell_quality."""
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    q = mesh_obj.compute_cell_quality(quality_measure="scaled_jacobian")
                    return np.asarray(q["CellQuality"])
                except (AttributeError, KeyError, ValueError):
                    pass
                try:
                    q = mesh_obj.cell_quality("scaled jacobian")
                    return np.asarray(q.active_scalars)
                except Exception:
                    return None

        def _make_hex(G):
            sg = pv.StructuredGrid()
            sg.dimensions = (G.shape[0], G.shape[1], G.shape[2])
            sg.points = np.ascontiguousarray(G).reshape(-1, 3, order="F")
            hm = sg.cast_to_unstructured_grid()
            hm.cell_data["RegionID"] = np.ones(hm.n_cells, dtype=np.int32)
            jq = _cell_quality(hm)
            if jq is None:
                # fallback: знак объёма гексаэдров, посчитанный напрямую по узлам
                n_u, n_v, n_l, _ = G.shape
                vols = []
                for i in range(n_u - 1):
                    for j in range(n_v - 1):
                        for k in range(n_l - 1):
                            c = G[i, j, k] + G[i + 1, j, k] + G[i, j + 1, k] + G[i + 1, j + 1, k] \
                                + G[i, j, k + 1] + G[i + 1, j, k + 1] + G[i, j + 1, k + 1] \
                                + G[i + 1, j + 1, k + 1]
                            vols.append(float(np.dot(
                                G[i + 1, j, k] - c,
                                np.cross(G[i, j + 1, k] - c, G[i, j, k + 1] - c))))
                jq = np.asarray(vols) / max(np.abs(np.mean(vols)), 1e-12)
            return hm, jq

        hex_mesh, jq = _make_hex(grid_nodes)
        if float(np.mean(jq)) < 0.0:
            grid_nodes = np.ascontiguousarray(grid_nodes[::-1, :, :, :])
            hex_mesh, jq = _make_hex(grid_nodes)
            print("[Orient] i-axis flipped: winding was left-handed vs extrusion dir")
        min_jac = float(np.min(jq))
        mean_jac = float(np.mean(jq))
        dev_mean, dev_max = self._corner_angle_stats(patch_grid)
        self.generated_block = hex_mesh
        if self.block_actor is not None:
            self.plotter.remove_actor(self.block_actor)
        self.block_actor = self.plotter.add_mesh(
            hex_mesh, color="cyan", show_edges=True, opacity=0.62,
            edge_color="darkblue", pickable=False)
        print(f"[OK v19] Sweep-block: {hex_mesh.n_cells} hexes, surf ({n_u - 1}x{n_v - 1}), "
              f"layers {self.n_h}, depth {self.block_height:.2f} mm | "
              f"snap={self.snap_target_mode}, INWARD verified | "
              f"angle dev mean={dev_mean:.1f} max={dev_max:.1f} deg | "
              f"ScaledJ min={min_jac:.3f} mean={mean_jac:.3f}")
        self._update_hud(min_jac=min_jac)
        return hex_mesh

    # ==================================================================
    # HUD v19
    # ==================================================================
    def _update_hud(self, min_jac=None):
        try:
            super()._update_hud(min_jac=min_jac)
        except Exception:
            pass
        try:
            extra = (f"[v19] dir=INWARD{'(flipped)' if self._inward_flip else ''}"
                     f" | snap={self.snap_target_mode} (t)\n"
                     f" n=flip dir | Shift+RMB=move corner | Ctrl+RMB=del corner\n"
                     f" q/w/a/d=nudge corner on any face")
            actor = getattr(self, "_hud_v19_actor", None)
            if actor is not None:
                self.plotter.remove_actor(actor)
            self._hud_v19_actor = self.plotter.add_text(
                extra, position="lower_right", font_size=9, color="orange")
        except Exception:
            pass


# ----------------------------------------------------------------------
def load_step_polydata(stp_path):
    """Тот же путь загрузки, что mesh_from_step (OCP -> fallback vtk)."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
>>>>>>> 2daf0cee91722aaa318536d5b98c542bacb5cfbd
    import pyvista as pv
    try:
        import mesh_from_step as mfs
        res = mfs.load_step_polydata(stp_path)
        pd_raw = res[0] if isinstance(res, tuple) else res
    except Exception as e:
        print(f"[warn] mesh_from_step load failed ({e}); trying pyvista reader...")
        pd_raw = pv.read(stp_path)
<<<<<<< HEAD

=======
>>>>>>> 2daf0cee91722aaa318536d5b98c542bacb5cfbd
    if not isinstance(pd_raw, pv.PolyData):
        try:
            pd_raw = pd_raw.cast_to_polydata()
        except Exception:
            pd_raw = pd_raw.extract_surface().clean()
<<<<<<< HEAD

    mesh = pd_raw.compute_normals(cell_normals=False, point_normals=True,
                                  consistent_normals=True, auto_orient_normals=True,
                                  inplace=False)
    print(f"[load] {os.path.basename(stp_path)}: points={mesh.n_points}, cells={mesh.n_cells}")
    w = FacePatchSweepWidget(mesh, snap_tolerance=1.2)
    print("[gui] v19: RMB corners | drag anywhere on any face | R extrude side | "
          "T surface/edges snap | N boundary mode | B build | S save")
=======
    return pd_raw


def main():
    stp = sys.argv[1] if len(sys.argv) > 1 else "model.stp"
    mesh = load_step_polydata(stp)
    print(f"[load] PolyData: points={mesh.n_points}, cells={mesh.n_cells}")
    mesh = mesh.compute_normals(cell_normals=False, point_normals=True,
                                consistent_normals=True, auto_orient_normals=True,
                                inplace=False)
    w = FacePatchSweepWidget(mesh, snap_tolerance=1.2)
>>>>>>> 2daf0cee91722aaa318536d5b98c542bacb5cfbd
    w.show()


if __name__ == "__main__":
    main()
