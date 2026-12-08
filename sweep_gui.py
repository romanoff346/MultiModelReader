"""
sweep_gui.py — интерактивная визуализация и ручное управление построением
Sweep-сетки по методике surface_face_sweep_widget-v18 на базе STEP-модели.

Использует класс FacePatchSweepWidget из surface_face_sweep_widget-v18.py
(полный интерактив: правый клик = углы патча, drag виджетов = контрольные
точки, слайдеры = точки сплайна / слои по глубине / глубина блока).

Отличие от демо v18: вместо встроенной геометрии полуцилиндров загружается
ваша модель model.stp (или иной STP/STEP), тесселированная через
mesh_from_step.load_step_polydata (OCP/BRepMesh, fallback vtkSTEPReader).

Запуск (из папки проекта):
    python sweep_gui.py model.stp

Управление (клавиши, как в v18):
    ПКМ по грани      — задать 4 угла Face Patch (по одному за клик)
    ЛКМ drag шаров    — двигать углы / промежуточные точки рёбер
    1..4              — выбрать активное ребро патча
    Tab               — следующий сегмент активного ребра
    +/- , BackSpace   — добавить/убрать контрольную точку сегмента
    Слайдер "Spline Points" — число точек сплайна активного сегмента
    Слайдер "Depth Layers"  — число слоёв N_h по глубине
    Слайдер "Block Depth"   — глубина блока, мм
    [ / ]             — глубина -0.5 / +0.5 мм
    , / .             — слоёв -1 / +1
    b                 — построить Sweep-блок (пересчёт сетки)
    s                 — экспорт sweep_block.vtu
    g                 — градиентность слоёв по глубине (bias)
    i / f / Delete    — внутренние сплайны: режим / цикл / удалить
    p                 — привязка границы патча к опорным плоскостям
    o / k / l / j / h / e — ортогонализация, bias сплайнов, качество,
                           вес орто, fair-вес, equipartition
    m                 — режим snap
    c                 — очистить патч
    Escape            — отменить незавершённое действие
"""

import os
import sys

import numpy as np


def _load_module_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    return here


def main():
    here = _load_module_dir()
    stp_path = sys.argv[1] if len(sys.argv) > 1 else "model.stp"
    if not os.path.isfile(os.path.join(here, stp_path)) and os.path.isfile(stp_path):
        pass  # абсолютный/относительный путь уже в cwd
    elif os.path.isfile(os.path.join(here, stp_path)):
        stp_path = os.path.join(here, stp_path)
    if not os.path.isfile(stp_path):
        print(f"[error] STEP-файл не найден: {stp_path}")
        print("Использование: python sweep_gui.py <model.stp>")
        sys.exit(1)

    # Импорт модуля v18 (он же даёт FacePatchSweepWidget и ExactSurfaceProjector)
    try:
        import importlib
        sw18 = importlib.import_module("surface_face_sweep_widget-v18")
    except ModuleNotFoundError:
        # fallback: одноимённая копия sw18_module.py
        import sw18_module as sw18  # type: ignore

    # Загрузка STEP -> PolyData (тот же путь, что в mesh_from_step.py)
    # load_step_polydata возвращает (PolyData, faces|None)
    import pyvista as pv
    try:
        import mesh_from_step as mfs
        res = mfs.load_step_polydata(stp_path)
        pd_raw = res[0] if isinstance(res, tuple) else res
    except Exception as e:
        print(f"[warn] Загрузка через mesh_from_step не удалась ({e}), пробуем pyvista...")
        pd_raw = pv.read(stp_path)

    # Сводим любое представление к единому PolyData
    if not isinstance(pd_raw, pv.PolyData):
        try:
            pd_raw = pd_raw.cast_to_polydata()
        except Exception:
            pd_raw = pd_raw.extract_surface().clean()
    mesh = pd_raw

    n_pts = mesh.n_points
    n_cells = mesh.n_cells
    print(f"[load] {os.path.basename(stp_path)}: points={n_pts}, cells={n_cells}")
    if n_cells == 0:
        print("[error] Пустая тесселяция — проверьте установку cadquery-ocp (путь OCP)")
        sys.exit(2)

    # Нормали нужны для корректного ray-tracing/extrusion в виджете
    mesh = mesh.compute_normals(cell_normals=False, point_normals=True,
                                consistent_normals=True, auto_orient_normals=True,
                                inplace=False)

    # v19: наследник v18 — inward-выдавливание (объёмная валидация), углы на всех
    # поверхностях, привязка элементов SURFACE/EDGES [T], гладкие Chaikin-сплайны.
    try:
        from sweep_widget_v19 import FacePatchSweepWidget
        print("[gui] widget class: sweep_widget_v19.FacePatchSweepWidget (v19)")
    except Exception as e:
        print(f"[warn] v19 недоступен ({e}); fallback на v18")
        FacePatchSweepWidget = sw18.FacePatchSweepWidget

    widget = FacePatchSweepWidget(mesh, snap_tolerance=1.2)
    print("[gui] Окно запущено. ПКМ по поверхности — углы Face Patch; "
          "[R] сторона выдавливания | [T] snap SURFACE/EDGES | [N] boundary EDGE/FREE; "
          "клавиши/слайдеры — см. docstring sweep_gui.py или HUD в окне.")
    widget.show()


if __name__ == "__main__":
    main()
