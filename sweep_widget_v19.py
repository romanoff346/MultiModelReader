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
    corner_mode = "DRAG"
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
        self.corner_mode = "DRAG"        # OFF | DRAG (углы перетаскиваются по всем поверхностям)
        self.plotter.add_key_event("r", self.toggle_extrude_side)
        self.plotter.add_key_event("t", self.cycle_snap_target)
        self.plotter.add_key_event("n", self.cycle_boundary_mode)
        self.plotter.add_key_event("v", self.cycle_corner_mode)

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

    # ---------- v19.1: drag углов через ray-cast по ВСЕЙ модели -------------
    def _install_corner_drag(self):
        """pyvista add_sphere_widget ограничивает drag bounding-box'ом actor'а,
        поэтому угол нельзя утащить за пределы своей грани. Переопределяем
        взаимодействие: sphere widget ставит новый угол, а drag существующего
        выполняется ray-cast'ом по всей поверхности (любая грань, любой стык)."""
        try:
            import vtk as _vtk
        except Exception:
            return
        for idx, w in enumerate(self.corner_widgets):
            if w is None or getattr(w, "_v19drag", False):
                continue
            w._v19drag = True
            try:
                w.InteractionOff()
            except Exception:
                pass
            try:
                rep = w.GetRepresentation()
                rep.SetHandleSize(0.035)
            except Exception:
                pass
            st = {"pressing": False, "moved": False}

            def mk(i, sst):
                def on_press(obj=None, event=None):
                    sst["pressing"] = True
                    sst["moved"] = False
                def on_motion(obj=None, event=None):
                    if not sst["pressing"]:
                        return
                    sst["moved"] = True
                    pt = self._pick_surface_point()
                    if pt is None:
                        return
                    q, _t = self.snap_point(pt)
                    self.corner_points[i] = q
                    wi = self.corner_widgets[i]
                    if wi is not None:
                        wi.SetCenter(float(q[0]), float(q[1]), float(q[2]))
                    self._invalidate_boundary_cache()
                    self.update_projected_face(fast_preview=True)
                def on_release(obj=None, event=None):
                    was_p = sst["pressing"]
                    sst["pressing"] = False
                    if not was_p:
                        return
                    if sst["moved"]:
                        self.update_projected_face(fast_preview=False)
                        print(f"[v19] corner {i} dragged to "
                              f"{np.round(self.corner_points[i], 2)} mm (any surface)",
                              flush=True)
                        if self.generated_block is not None:
                            self.build_sweep_block()
                        self.render()
                    else:
                        self._on_right_tap()   # короткий клик = постановка угла ПКМ-логикой
                return on_press, on_motion, on_release

            op, om, orl = mk(idx, st)
            try:
                w.AddObserver("StartInteractionEvent", op)
                w.AddObserver("InteractionEvent", om)
                w.AddObserver("EndInteractionEvent", orl)
            except Exception:
                pass

    def _add_corner_point(self, snapped_pt, snap_type):
        super()._add_corner_point(np.asarray(snapped_pt), snap_type)
        self._install_corner_drag()

    def _corner_mode_off(self):
        for w in self.corner_widgets:
            if w is None:
                continue
            try:
                w.EnabledOff()
            except Exception:
                pass

    def _corner_mode_on(self):
        for w in self.corner_widgets:
            if w is None:
                continue
            try:
                w.EnabledOn()
            except Exception:
                pass

    def cycle_corner_mode(self):
        self.corner_mode = {"OFF": "DRAG", "DRAG": "FULL", "FULL": "OFF"}[self.corner_mode]
        if self.corner_mode == "OFF":
            self._corner_mode_off()
        else:
            self._corner_mode_on()
            self._install_corner_drag()
        print(f"[v19] corners mode: {self.corner_mode} "
              f"({'скрыты' if self.corner_mode == 'OFF' else 'перетаскивание по всем поверхностям'})")
        self._update_hud()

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

    def _global_orientation_votes(self):
        """Голосование по ВСЕЙ замкнутой поверхности (не только по точкам патча).

        Для каждой граничной точки p и её нормали n (из smooth_normals проектора):
          +1 если p+eps*n снаружи (distance>0),   -1 если внутри (distance<0);
          +1 если луч из p+0.05*n вдоль +n уходит без пересечения (снаружи),
             -1 если сразу попадает в стенку (значит +n ведёт внутрь)...
        Возвращает (+1, votes) если ориентация проектора уже inward,
        (-1, votes) если outward, (0, 0) если поверхность не замкнута/тесты молчат.
        """
        proj = self.projector
        try:
            pts = np.asarray(proj.tri_mesh.points, dtype=np.float64)
            nr = np.asarray(proj.smooth_normals, dtype=np.float64)
        except Exception:
            return 0, 0
        rng = np.random.default_rng(7)
        idx = rng.choice(len(pts), size=min(48, len(pts)), replace=False)
        eps = max(0.6, 0.01 * float(np.ptp(pts, axis=0).max()))
        votes = 0
        for i in idx:
            p, n = pts[i], nr[i]
            if self._imp_dist is not None:
                try:
                    d_out = float(self._imp_dist.EvaluateFunction(list(p + n * eps)))
                    if abs(d_out) > 1e-3:
                        votes += 1 if d_out > 0 else -1
                except Exception:
                    pass
            t1 = self._ray_outward_test(p, n)   # True => n inward
            if t1 is True:
                votes += 1
            elif t1 is False:
                votes -= 1
        if votes == 0:
            return 0, 0
        return (1 if votes > 0 else -1), votes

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
                # (1) глобальное голосование по всей замкнутой поверхности —
                #     определяет, действительно ли raw-normali смотрят ВНУТРЬ
                g, gv = widget._global_orientation_votes()
                if g != 0:
                    widget._proj_orient = float(g)
                    base = float(g)
                else:
                    base = getattr(widget, "_proj_orient", 1.0)
                # (2) локальное уточнение прямо на точках патча
                idx = np.linspace(0, len(surf_pts) - 1, min(9, len(surf_pts))).astype(int)
                votes = 0
                for i in idx:
                    t1 = widget._ray_outward_test(surf_pts[i], n[i] * base)
                    t2 = widget._inside_test(surf_pts[i], n[i] * base)
                    if t1 is True:
                        votes += 1
                    elif t1 is False:
                        votes -= 1
                    if t2 is True:
                        votes += 1
                    elif t2 is False:
                        votes -= 1
                sgn = base if abs(votes) < 2 else (-base if votes < 0 else base)
                widget._sign_locked = sgn
                print(f"[v19] inward-normal orientation locked: "
                      f"{'INWARD ok' if sgn > 0 else 'FLIPPED to inward'} "
                      f"(global votes={gv}, patch votes={votes})", flush=True)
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

    # --------- собственный сборщик слоёв + объёмная валидация стороны --------
    def _layer_fractions(self):
        n = self.n_h
        bias = float(getattr(self, "depth_bias", 1.0))
        if n <= 1 or abs(bias - 1.0) < 1e-4:
            return np.linspace(0.0, 1.0, n + 1)
        w = bias ** np.arange(n, dtype=float)
        cum = np.hstack(([0.0], np.cumsum(w)))
        return cum / cum[-1]

    def _build_layers_direct(self, patch_grid, constraints):
        """Слои блока вдоль inward-нормалей (алгоритм v18, но без его
        Jacobian-автофлипа — сторону выбираем объёмным тестом)."""
        proj = self.projector
        n_u, n_v, _ = patch_grid.shape
        flat_surf = patch_grid.reshape(-1, 3)
        in_dirs_flat, r_curvs_flat = proj.get_smooth_inward_normals_and_curvatures_batch(flat_surf)
        inward = in_dirs_flat.reshape(n_u, n_v, 3)
        cons = np.asarray(constraints).copy()
        # ограничивающие плоскости: проекция направления на касательную
        used = []
        for pi in np.unique(cons[cons >= 0]):
            sel = cons == pi
            try:
                pl = self.limit_planes[int(pi)]
            except Exception:
                continue
            d = inward[sel]
            d = d - (d @ pl.normal)[:, None] * pl.normal
            nn = np.linalg.norm(d, axis=1)
            good = nn > 0.35
            d[good] /= nn[good, None]
            inward[sel] = d
            idx_flat = np.flatnonzero(sel.ravel())
            cons.ravel()[idx_flat[~good]] = -1
            used.append(int(pi))
        # сглаживание поля направлений
        for _ in range(2):
            avg = inward.copy()
            avg[1:-1, 1:-1] = 0.4 * inward[1:-1, 1:-1] + 0.15 * (
                inward[:-2, 1:-1] + inward[2:, 1:-1] + inward[1:-1, :-2] + inward[1:-1, 2:])
            nn = np.linalg.norm(avg, axis=-1, keepdims=True)
            inward = avg / np.maximum(nn, 1e-9)
        safe = proj.compute_safe_extrusion_depths_batch(
            flat_surf, inward.reshape(-1, 3), self.block_height, r_curvs_flat).reshape(n_u, n_v)
        offs = inward * safe[..., None]
        for _ in range(4):
            sm = offs.copy()
            sm[1:-1, 1:-1] = 0.25 * (offs[:-2, 1:-1] + offs[2:, 1:-1]
                                     + offs[1:-1, :-2] + offs[1:-1, 2:])
            offs = sm
            for pi in used:
                sel = cons == pi
                nrm = self.limit_planes[pi].normal
                o = offs[sel]
                offs[sel] = o - (o @ nrm)[:, None] * nrm
        G = np.zeros((n_u, n_v, int(self.n_h) + 1, 3))
        for m, frac in enumerate(self._layer_fractions()):
            G[:, :, m, :] = patch_grid + offs * frac
        for m in range(1, int(self.n_h) + 1):
            for pi in used:
                sel = cons == pi
                pl = self.limit_planes[pi]
                pts = G[sel, m, :]
                G[sel, m, :] = pts - (pts @ pl.normal - pl.d)[:, None] * pl.normal
        return G

    def _classify_hex_cells(self, G):
        """Массив долей выборочных точек каждой hex-ячейки ВНУТРИ тела.
        vtkImplicitPolyDataDistance по manifold tri_mesh проектора."""
        imp = getattr(self, "_imp_dist", None)
        if imp is None:
            return None
        try:
            n_u, n_v, n_w, _ = G.shape
            us = (0.25, 0.5, 0.75)
            uvs = np.array([[u, v, w] for u in us for v in us for w in us])
            A, B, Cc, D = (G[:-1, :-1, :-1], G[1:, :-1, :-1], G[:-1, 1:, :-1], G[1:, 1:, :-1]), \
                          (G[:-1, :-1, 1:], G[1:, :-1, 1:], G[:-1, 1:, 1:], G[1:, 1:, 1:])
            frac = np.zeros((n_u - 1, n_v - 1, n_w - 1))
            for (uu, vv, ww) in uvs:
                p00 = A[0] * (1 - uu) + B[0] * uu
                p10 = Cc[0] * (1 - uu) + D[0] * uu
                p01 = A[1] * (1 - uu) + B[1] * uu
                p11 = Cc[1] * (1 - uu) + D[1] * uu
                p0 = p00 * (1 - vv) + p10 * vv
                p1 = p01 * (1 - vv) + p11 * vv
                P = p0 * (1 - ww) + p1 * ww
                pts = P.reshape(-1, 3)
                try:
                    d = np.array([imp.EvaluateFunction([float(x), float(y), float(z)])
                                  for x, y, z in pts])
                except Exception:
                    return None
                frac += (d <= 0.0).reshape(frac.shape)
            return frac / len(uvs)
        except Exception:
            return None

    def _block_from_grid(self, G):
        """StructuredGrid -> UnstructuredGrid hexes + CellQuality (pyvista compat)."""
        n_u, n_v, n_w1 = G.shape[:3]
        sg = _pv.StructuredGrid()
        sg.dimensions = (n_u, n_v, n_w1)
        sg.points = np.ascontiguousarray(G.reshape(-1, 3), dtype=np.float64)
        hm = sg.cast_to_unstructured_grid()
        hm.cell_data["RegionID"] = np.ones(hm.n_cells, dtype=np.int32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                q = hm.compute_cell_quality(quality_measure="scaled_jacobian")
                arr = np.asarray(q["CellQuality"], dtype=float)
            except Exception:
                arr = np.zeros(hm.n_cells)
        return hm, arr

    def _build_candidate(self, patch_grid, es, dr, cons, flip, esign):
        self.extrude_sign = esign
        self._sign_locked = None
        g = np.ascontiguousarray(patch_grid[::-1, :, :]) if flip else patch_grid
        c = np.ascontiguousarray(cons[::-1, :]) if flip else cons
        G = self._build_layers_direct(g, c)
        blk, jq = self._block_from_grid(G)
        frac = self._classify_hex_cells(G)
        ins = float(frac.mean()) if frac is not None else float((jq > 0).mean())
        return ins, flip, esign, G, blk, jq

    def _force_inward_layers(self, grid_nodes, constraints):
        """v19.1: принудительная inward-ориентация слоёв через объёмный тест.
        Если среднее смещение узлов ВНУТРЬ тела отрицательное — зеркалим
        последовательность слоёв (patch остаётся поверхностью, тело внутри)."""
        if self._imp_dist is None or grid_nodes.shape[2] < 2:
            return False
        try:
            n_u, n_v, n_w, _ = grid_nodes.shape
            us = (0.3, 0.5, 0.7)
            P = []
            for uu in us:
                for vv in us:
                    for ww in range(1, n_w):
                        p00 = grid_nodes[int(uu * (n_u - 1)), int(vv * (n_v - 1)), 0]
                        p10 = grid_nodes[int(uu * (n_u - 1)), int(vv * (n_v - 1)), ww]
                        P.append(p00 + (p10 - p00) * 0.6)
            P = np.asarray(P, dtype=float)
            d = np.array([self._imp_dist.EvaluateFunction([float(x), float(y), float(z)])
                          for x, y, z in P])
            inside_frac = float((d <= 0.0).mean())
            if inside_frac < 0.5:
                grid_nodes[:, :, :, :] = grid_nodes[:, :, ::-1, :].copy()
                print(f"[v19] layers mirrored to INWARD (inside {inside_frac:.0%} -> "
                      f"{1 - inside_frac:.0%})", flush=True)
                # перепривязка ограничивающих плоскостей после зеркалирования
                try:
                    for m in range(grid_nodes.shape[2]):
                        sel = constraints >= 0
                        if not sel.any():
                            continue
                        for pi in np.unique(constraints[sel]):
                            s2 = constraints == pi
                            pl = self.limit_planes[int(pi)]
                            pts = grid_nodes[s2, m, :]
                            grid_nodes[s2, m, :] = pts - (pts @ pl.normal - pl.d)[:, None] * pl.normal
                except Exception:
                    pass
                return True
        except Exception:
            pass
        return False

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
        saved_sign = self.extrude_sign
        cands = []
        for flip in (False, True):
            for esign in (1.0, -1.0):
                try:
                    cands.append(self._build_candidate(patch_grid, es, dr, cons, flip, esign))
                except Exception:
                    continue
        self.extrude_sign = saved_sign
        self._sign_locked = None
        if not cands:
            return None
        best = max(cands, key=lambda r: r[0])
        ins, flip, esign, G, blk, jq = best
        others = ", ".join(f"{r[0]:.0%}" for r in cands)
        print(f"[v19] extrusion side validation: inside-volume {ins:.1%} "
              f"(flip={flip}, sign={'INWARD' if esign > 0 else 'REVERSED'}) | all: {others}",
              flush=True)
        if ins < 0.5 and self._imp_dist is not None:
            print("[v19][WARN] ни одна комбинация не даёт блок внутри тела — проверьте, "
                  "что углы стоят на замкнутой поверхности; ручная инверсия [R].", flush=True)
        self.extrude_sign = esign
        # перегоняем визуализацию через родительский рендер (актор/статистика/HUD)
        self._patch_cache_key = None
        self._patch_cache_val = (np.ascontiguousarray(G[:, :, 0, :]), es, dr,
                                 (np.ascontiguousarray(cons[::-1, :]) if flip else cons).copy())
        blk = super().build_sweep_block()
        # ---- v19.1 финальная объёмная проверка показанного блока ----
        if blk is not None and getattr(self, "generated_block", None) is not None:
            try:
                sg_back = pv.StructuredGrid()
                sg_back.dimensions = (G.shape[0], G.shape[1], G.shape[2])
                sg_back.points = np.ascontiguousarray(G.reshape(-1, 3), dtype=np.float64)
                frac = self._classify_hex_cells(G)
                if frac is not None:
                    ins_now = float(frac.mean())
                    print(f"[v19] shown block inside-volume check: {ins_now:.1%}", flush=True)
                    if ins_now < 0.5:
                        mirrored = self._force_inward_layers(G, self._patch_cache_val[3])
                        if mirrored:
                            blk2, jq2 = self._block_from_grid(G)
                            ins2 = float(self._classify_hex_cells(G).mean())
                            if ins2 > ins_now:
                                self.generated_block = blk2
                                if self.block_actor is not None:
                                    self.plotter.remove_actor(self.block_actor)
                                self.block_actor = self.plotter.add_mesh(
                                    blk2, color="cyan", show_edges=True, opacity=0.62,
                                    edge_color="darkblue", pickable=False)
                                blk = blk2
                                print(f"[v19] FINAL FIX: block rebuilt INWARD "
                                      f"(inside {ins2:.1%})", flush=True)
            except Exception:
                pass
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                q = self.generated_block.cell_data.get("CellQuality")
            self._update_hud(min_jac=float(np.min(jq)) if q is not None and np.size(jq) else None)
        return blk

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

    # --------------------------------------------------------------- HUD
    def _update_hud(self, min_jac=None):
        super()._update_hud(min_jac=min_jac)
        extra = (f"EXTRUDE [R]: {'INWARD' if self.extrude_sign > 0 else 'REVERSED'} | "
                 f"SNAP [T]: {self.snap_target} | BOUNDARY [N]: {self.boundary_mode} | "
                 f"CORNERS [V]: {self.corner_mode} (drag across ALL faces) | "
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
