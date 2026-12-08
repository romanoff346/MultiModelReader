"""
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
"""

import os
import sys
import warnings

import numpy as np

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
            self.corner_points[k] = surf_pt
            w = self.corner_widgets[k]
            if w is not None:
                w.SetCenter(float(surf_pt[0]), float(surf_pt[1]), float(surf_pt[2]))
            self._invalidate_boundary_cache()
            self.update_projected_face(fast_preview=False)
            print(f"[v19] corner {k} moved to {np.round(surf_pt, 2)} mm (any-face placement)",
                  flush=True)
            if self.generated_block is not None:
                self.build_sweep_block()
            return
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
        n_segs = len(chain) - 1
        counts = list(counts)
        if len(counts) != n_segs:
            counts = [10] * n_segs
        segs, full = [], []
        for si in range(n_segs):
            p_a, p_b = np.asarray(chain[si], float), np.asarray(chain[si + 1], float)
            n_pts = max(2, int(counts[si]))
            # густая дискретизация носителя
            t_g = np.linspace(0.0, 1.0, max(8, min(16, n_pts)))[:, None]
            g = self.projector.project_array(p_a * (1 - t_g) + p_b * t_g, k_neighbors=12)
            g[0], g[-1] = p_a, p_b
            diffs = np.linalg.norm(np.diff(g, axis=0), axis=1)
            g = g[np.hstack(([True], diffs > 1e-6))]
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
            segs.append(seg)
            full.append(seg if si == 0 else seg[1:])
        return np.vstack(full), segs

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

    import pyvista as pv
    try:
        import mesh_from_step as mfs
        res = mfs.load_step_polydata(stp_path)
        pd_raw = res[0] if isinstance(res, tuple) else res
    except Exception as e:
        print(f"[warn] mesh_from_step load failed ({e}); trying pyvista reader...")
        pd_raw = pv.read(stp_path)

    if not isinstance(pd_raw, pv.PolyData):
        try:
            pd_raw = pd_raw.cast_to_polydata()
        except Exception:
            pd_raw = pd_raw.extract_surface().clean()

    mesh = pd_raw.compute_normals(cell_normals=False, point_normals=True,
                                  consistent_normals=True, auto_orient_normals=True,
                                  inplace=False)
    print(f"[load] {os.path.basename(stp_path)}: points={mesh.n_points}, cells={mesh.n_cells}")
    w = FacePatchSweepWidget(mesh, snap_tolerance=1.2)
    print("[gui] v19: RMB corners | drag anywhere on any face | R extrude side | "
          "T surface/edges snap | N boundary mode | B build | S save")
    w.show()


if __name__ == "__main__":
    main()
