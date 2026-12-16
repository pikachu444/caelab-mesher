# hex-dominant 알려진 실패 사례 (2026-12-16)

`--strategy hex-dominant` 실행 결과입니다. 모두 z방향 돌출(2.5D) 형상이므로 원리상 전부 헥사 메시가 가능합니다. 함께 넣은 성공 사례(대조군)와 비교하면 어떤 조건에서 실패하는지 좁힐 수 있습니다.
시험 커밋은 `0954a92` (main, #23)입니다. 빌드에는 네이티브 커널이 없었고(`caelab-mesher --version`에 `native kernels: not built`), gmsh 4.15.2를 사용했습니다.
STEP 파일은 gmsh OCC로 만들었습니다. 생성 스크립트는 아래에 있습니다.

## 결과 요약

| 파일 | 형상 | 결과 |
|---|---|---|
| `box_stack_2x2x1.step` | 박스 2×2×1 적층 (10×10 평면, 4.5 지점에서 분할, 두께 0.4) | 성공: hex8 324 |
| `box_stack_2x2x2.step` | 박스 2×2×2 적층 (z = 0, 0.4, 0.7) | 성공: hex8 648 |
| `box_stack_1x1x3.step` | 박스 1×1×3 적층 (z = 0, 0.4, 0.7, 1.1) | 성공: hex8 972 |
| `box_stack_2x2x3.step` | 박스 2×2×3 적층 (z = 0, 0.4, 0.7, 1.1). 3층 칩 패키지(기판·다이·몰드)의 1/4 모델 | **실패**: `verification_failed`, `Invalid tet4 7331 on entity 4, SJ=0.020` |
| `ribbed_housing.step` | 모바일 하우징 단일 솔리드: 바닥 60×40×1, 둘레 벽 높이 6·두께 1.2, 리브 2개, 보스 4개(구멍 포함), 카메라 개구부 | **실패**: 기본 h에서 `Gmsh worker exceeded timeout`. 이전 커밋 `c801917`에서는 `hex_volume_fraction` 0.0(`Non-product shell or incompatible cap loops and linking paths`)으로 전부 tet10 235,699개로 대체됨 |
| `ribbed_housing_zslabs.step` | 위 하우징을 z = 1, 3.5 평면으로 나눈 11개 영역(각 영역은 z 돌출 프리즘) | **실패**: `Invalid tet4 71755 on entity 3, SJ=0.022`. `c801917`에서는 모든 영역이 `Sweep certification failed: Incompatible independent target cap charts`로 tet 대체 |

재현 명령:

```
caelab-mesher mesh box_stack_2x2x3.step -o out --strategy hex-dominant --order 1
```

`--order 2 --calculix` 옵션을 줘도 결과는 같습니다. `--h-max-rel 0.1`과 `0.03`에서도 실패합니다. `0.06`에서는 성공하지만 전부 tet4로 나옵니다(스윕 0%).

## 관찰과 추정 원인

1. **2×2×3 적층.** 2×2×2와 1×1×3은 성공하고 2×2×3만 실패합니다. 연결된 12개 영역 전체를 묶어 분할 수를 정하는 `occ_sweep.plan_sweeps` → `joint_assignment` 단계가 해를 찾지 못하는 것으로 보입니다. 이때 그룹 전체가 `tet_fallback`으로 넘어가고, 0.3~0.4 두께의 얇은 층에서 tet 검증(SJ)에 실패합니다. 분할 수 조합 탐색, 또는 층마다 다른 스윕 방향 후보가 충돌하는 문제를 먼저 의심합니다.
2. **리브·보스가 있는 단일 솔리드.** 형상은 높이가 서로 다른 프리즘(바닥, 벽, 리브, 보스)의 합집합입니다. 단일 셸로는 product 형상이 아니므로 스윕 후보가 없습니다. 자동으로 z 띠(band) 단위로 분해하는 기능이 필요합니다.
3. **z 띠로 미리 나눈 경우.** 위아래로 맞닿은 영역의 cap 면 차트가 서로 독립적으로 만들어집니다(`Incompatible independent target cap charts`). 그래서 여러 층에 걸친 스윕이 거부됩니다. 맞닿은 cap 면 메시를 공유하는 다층 스윕이 필요합니다.

참고로 hidenn-study 저장소에서는 이 부품들을 gmsh 전사각형 footprint(Blossom 재결합 + 1회 세분)를 띠 단위로 쌓아 전부 헥사 메시로 만들었습니다(`hidennbench/hexmesh.py`의 `layered_hex`). 다만 원 주변에 SJ가 0.06까지 떨어지는 요소가 생깁니다. 일반 메셔에서는 위 3번(cap 공유 다층 스윕)과 2번(자동 띠 분해)이 정식 해법입니다.

## STEP 생성 스크립트 (gmsh OCC)

```python
import gmsh
gmsh.initialize(); occ = gmsh.model.occ

def stack(name, xs, zs):
    gmsh.model.add(name); bs = []
    for k in range(len(zs) - 1):
        for i in range(len(xs) - 1):
            for j in range(len(xs) - 1):
                bs.append((3, occ.addBox(xs[i], xs[j], zs[k], xs[i+1]-xs[i], xs[j+1]-xs[j], zs[k+1]-zs[k])))
    occ.fragment(bs[:1], bs[1:]); occ.synchronize(); gmsh.write(name + ".step"); gmsh.model.remove()

stack("box_stack_2x2x1", [0, 4.5, 10], [0, 0.4])
stack("box_stack_2x2x2", [0, 4.5, 10], [0, 0.4, 0.7])
stack("box_stack_1x1x3", [0, 10], [0, 0.4, 0.7, 1.1])
stack("box_stack_2x2x3", [0, 4.5, 10], [0, 0.4, 0.7, 1.1])

# ribbed housing (mm)
W, H, t0, tw, hw, rib_t, hr, boss_r, hole_r, boss_h = 60, 40, 1, 1.2, 6, 0.8, 2.5, 2.5, 1, 5
gmsh.model.add("ribbed_housing")
floor = occ.addBox(0, 0, 0, W, H, t0)
wall, _ = occ.cut([(3, occ.addBox(0, 0, 0, W, H, hw))], [(3, occ.addBox(tw, tw, 0, W-2*tw, H-2*tw, hw))])
ribs = [(3, occ.addBox(x - rib_t/2, tw, t0, rib_t, H - 2*tw, hr)) for x in (20, 40)]
bosses = [(3, occ.addCylinder(x, y, t0, 0, 0, boss_h, boss_r)) for x, y in ((6, 6), (54, 6), (6, 34), (54, 34))]
body, _ = occ.fuse([(3, floor)], wall + ribs + bosses)
holes = [(3, occ.addCylinder(x, y, -1, 0, 0, boss_h + t0 + 2, hole_r)) for x, y in ((6, 6), (54, 6), (6, 34), (54, 34))]
cam = (3, occ.addBox(44, 22, -1, 8, 6, t0 + 2))
occ.cut(body, holes + [cam]); occ.synchronize(); gmsh.write("ribbed_housing.step")
# ribbed_housing_zslabs: intersect the body with the z bands [0,1], [1,3.5], [3.5,6] and fragment
gmsh.finalize()
```
