# Контекст перезапуска проекта — v19 (сессия MAP_MESH_MAKER, 2026-12-08)

## 1. Что за проект
Построение гексаэдральной сетки на CAD-модели методом Face Patch + Sweep
(методика описана в `surface_face_sweep_widget-v18.py`, архитектура — в `project_restart_context_v18.md`).

## 2. Модель (этап завершён)
- Цилиндр ⌀40×60 мм: ось OY, торцы симметричны относительно XZ (y=±30... фактические торцы y=±60 по логам — см. примечание).
- Цилиндр ⌀20×50 мм: ось OX, торец в плоскости XY (x=0), другой конец x=50.
- Булево объединение (fuse), грань пересечения скруглена R=2 мм.
- Экспорт: **`model.stp`** (STEP AP214, ~111 КБ). Скрипт построения: `build_model.py`.
- Топология после tesselate (vtkSTEPReader): PolyData 3790 точек / 7576 треугольников;
  грани: 0 CYLINDER(C1 боковая ⌀40), 1 BSPLINE, 2/3/8 TORUS (скругления R2), 4 BSPLINE,
  5 CYLINDER(C2 боковая ⌀20), 6/7/9 PLANE (торцы).

## 3. Файлы репозитория (ветка MAP_MESH_MAKER на GitHub)
| Файл | Назначение |
|---|---|
| `model.stp` | CAD-модель (вход для сетки) |
| `build_model.py` | генерация модели (cadquery/OCP) |
| `mesh_from_step.py` | автосборка sweep-блока из STP (CLI: `python mesh_from_step.py model.stp`) |
| `sweep_gui.py` | **GUI-обёртка**: загружает STP и открывает интерактивный `FacePatchSweepWidget` из v18 (визуализация + ручное управление) |
| `surface_face_sweep_widget-v18.py` | оригинальный интерактивный виджет v18 (исправлен под VTK>=9.3) |
| `sw18_module.py` | модуль-хелпер для импорта v18 |
| `project_restart_context_v18.md` | исходный контекст архитектуры |
| `project_restart_context_v19.md` | этот файл |

## 4. Состояние кода (коммиты)
- `eee0573` … базовые этапы (модель, первичный mesh_from_step)
- `c05f0f8` — кроссплатформенный импорт OCP/ocp; извлечение facet-граней под VTK 9.4 (`GetOffsetsArray/GetConnectivityArray`); fallback опорных плоскостей y=±60; сохранение patch_surface.vtu через StructuredGrid→UnstructuredGrid.
- `e7533b3` — защита от «битого» wheel `ocp` (его `__init__.py` падает сам); fallback загрузки STEP через vtkSTEPReader с автопоиском модуля (`vtkmodules.vtkIOGeometry` / `vtkIOGeometry`); путь STP из argv.
- `22d0978` — **`sweep_gui.py`**: интерактив v18 поверх model.stp.
- HEAD = `22d0978`, синхронизирован с origin/MAP_MESH_MAKER (проверено git ls-remote).

## 5. Окружение пользователя (Windows) — ВАЖНО
- Правильный интерпретатор: `M:\Users\SASHA_PC\AppData\Local\Programs\Python\Python311\python.exe`
  (там cadquery + cadquery-ocp 7.9.3.1.1 → модуль `OCP`).
- IDE запускает «Remote Interpreter» из `C:\...\Python` без OCP → ModuleNotFoundError.
  Лечится: выбор Python311 из M:\ в настройках IDE или запуск полным путём из cmd.
- Если `import OCP` падает даже на M:\Python311:
  `pip uninstall ocp cadquery-ocp -y && pip install --force-reinstall cadquery-ocp==7.9.3.1.1`
- Рабочая копия пользователя: `M:\MESHER\MultiModelReader-MAP_MESH_MAKER\...`
  Обновление: `git pull https://github.com/romanoff346/MultiModelReader.git MAP_MESH_MAKER`

## 6. Последний прогон mesh_from_step.py (fallback vtkSTEPReader, без OCP)
Результат: блок 12×12×9 = 1296 hex, patch 19×19, max отклонение узлов патча от CAD 0.0000 мм.
**Проблемы качества:**
- `base grid degenerate: max dev 90.0 deg` — вырождение у стыка C2–C1 (глубокие пересечения кривых на границах патча);
- ScaledJ min = **-0.957**, aspect max ~1.7e10, худший угол 0° в узле (7,9), min edge 0.00 мм;
- ортогонализация и equiangular-skew не улучшают метрики (rollback).
Вывод: нужен ручной подбор Face Patch (углы/рёбра/внутренние сплайны) — для этого создан `sweep_gui.py`.

## 7. Как работать дальше (следующий шаг)
```bat
cd /d M:\MESHER\MultiModelReader-MAP_MESH_MAKER\MultiModelReader-MAP_MESH_MAKER
git pull https://github.com/romanoff346/MultiModelReader.git MAP_MESH_MAKER
M:\Users\SASHA_PC\AppData\Local\Programs\Python\Python311\python.exe sweep_gui.py model.stp
```
В GUI (управление как в v18):
- ПКМ по грани → задать 4 угла Face Patch; drag шаров — углы и контрольные точки рёбер;
- слайдеры: Spline Points, Depth Layers (N_h), Block Depth (мм);
- клавиши: 1–4 ребро, Tab сегмент, +/-/BackSpace точки, b построить блок, s экспорт .vtu,
  g bias слоёв, i/f/Delete внутр. сплайны, p привязка к плоскостям, o/k/l/j/h/e ортогонал./качество, c очистить.
Цель: убрать отрицательные Якобианы у стыка C2–C1 — границы патча вести вдоль линий пересечения/торов,
добавить внутренние сплайны или изменить число слоёв/bias.

## 8. Безопасность
Токен GitHub публиковался в чате — отозвать на https://github.com/settings/tokens после завершения работ.
Токен НЕ хранится в репозитории/конфиге git.
