"""
build_model.py — Этап 1: параметрическая CAD-модель (STEP) для проекта MAP_MESH_MAKER.

Геометрия (мм):
  C1: цилиндр D=40, L=60; ось вдоль OY; торцы симметричны относительно XZ (y in [-30,+30]).
  C2: цилиндр D=20, L=50; ось на OX; ближний торец в плоскости x=0 (перпендикулярна оси
      и содержит начало координат; буквально "торец в XY" при оси OX вырождено —
      плоскость XY параллельна OX, принята единственная непротиворечивая трактовка),
      тело x in [0,50]. Ось C2 проходит сквозь стенку C1 (x: 10..20 внутри тела C1).
  Fuse(C1,C2) + скругление рёбер пересечения R=2 мм. Экспорт: model.stp (STEP).
"""
import cadquery as cq
from cadquery import exporters

R1, L1 = 20.0, 60.0   # цилиндр 1: D=40, L=60, ось OY
R2, L2 = 10.0, 50.0   # цилиндр 2: D=20, L=50, ось OX
Fillet_R = 2.0

c1 = (cq.Workplane("XY").circle(R1).extrude(L1, both=True)
      .rotate((0, 0, 0), (1, 0, 0), 90))           # ось -> OY, торцы y=∓30 (симметрично)
# (после extrude(both=True) тело z in [-30,30]; поворот -90 вокруг X: z->y, торцы y=±30)
c2 = cq.Workplane("YZ").circle(R2).extrude(L2)     # торец x=0, тело x in [0,50]

solid = c1.union(c2)

def is_intersection_edge(cq_e) -> bool:
    """Рёбра пересечения боковых поверхностей: содержат BSpline-дугу
    (кривая пересечения двух цилиндров) и лежат при x > R2."""
    has_bspline = False
    for sub in cq_e.Edges():
        gt = sub.geomType()
        if gt == "BSPLINE":
            has_bspline = True
        elif gt != "CIRCLE":
            return False
    if not has_bspline:
        return False
    bb = cq_e.BoundingBox()
    return bb.xmin > R2 - 1e-6

edges = [e for e in solid.edges() if is_intersection_edge(e)]
print(f"Найдено рёбер пересечения для скругления: {len(edges)}")
if not edges:
    raise RuntimeError("Рёбра пересечения не найдены — проверьте геометрию.")

result = solid.add(edges).fillet(Fillet_R)

exporters.export(result, "model.stp", exportType="STEP")
print("Экспортировано: model.stp")

s = result.val()
bb = s.BoundingBox()
print(f"BB: x[{bb.xmin:.2f},{bb.xmax:.2f}] y[{bb.ymin:.2f},{bb.ymax:.2f}] z[{bb.zmin:.2f},{bb.zmax:.2f}]")
print(f"Объём: {s.Volume()/1000:.3f} см^3, граней: {len(s.Faces())}, рёбер: {len(s.Edges())}")
for i, f in enumerate(s.Faces()):
    print(f"  face {i}: {f.geomType()}, area={f.Area():.1f} mm^2")
