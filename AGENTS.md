# 개발·저장소 운영 규칙

## 저장소 역할과 소유 범위 (2026-12-14 통합 방향)

- **정식 소유 범위**: `caelab-mesher`는 CAELab 툴체인의 **독립 CAD 메셔 백엔드**다(`STEP`/`BREP`/`IGES` → `MSH 4.1` 또는 메타데이터를 동봉한 `MSH 2.2`, 품질·진단 보고서 JSON, CalculiX include 블록, C++20/OCCT 네이티브 커널).
- **의존 경계**: Qt(`PySide6`/`PyQt`), `vtk`, Radioss 덱 계층, 호스트 전처리 애플리케이션(`caelab_prep`/`cae_core`)을 절대 import하거나 `pyproject.toml` 필수 의존성에 넣지 않는다. `tests/test_dependency_boundaries.py`가 계층 순서를 강제한다.
- **4저장소 연결 구조**:
  - `caelab-mesher`: 독립 CAD 메셔 엔진 (`Stage 2` 추출 완료, `Apache-2.0`)
  - `caelab-prep`: 단일 정식 공용 CAE 코어·전처리기 UI·메시 채택/솔버 게이트/Undo 계층
  - `caelab-workbench`: 프로젝트·솔버 실행·결과 허브·전문가 자문·MDO·Windows 배포 묶음
  - 상류 동등성 비교 기준 저장소(`Stage 1` 출처 감사 완료): 원제품 비교·평가 자료 보관 (`RESTORED_DERIVED`·오라클은 이 저장소에 남기며 `caelab-mesher`로 이관하지 않음)

## 출처·누출 및 변경 규칙

- `CLEAN` 분류 모듈과 공개 문서(Gmsh/Netgen/OCCT/Verdict/CCX 매뉴얼)로 독자 작성한 코드만 포함한다. `tests/test_forbidden_markers.py`가 금지 표식·레거시 패키지명·전용 환경변수를 상시 차단한다.
- 실행 코드·네이티브 커널 변경 시 `README.md`, `docs/extraction-report.md`, `AGENTS.md` 및 관련 `tests/`를 함께 갱신한다.
- 토큰·세션 단절에 대비해 의미 있는 마일스톤마다 작업 현황 문서를 갱신하고 브랜치 커밋·푸시 및 연결 GitHub 이슈 코멘트로 인계 기록을 남긴다.
- `main` 병합, 저장소 공개 범위(`PRIVATE`/`PUBLIC`) 변경, 저장소 생성·삭제는 명시적 사용자 승인 없이 수행하지 않는다.

## 범용 메셔 아키텍처 및 지엽적 패치 금지 게이트 (Anti-Parochialism Gate)

- [범용 메셔 설계 원칙](docs/general-mesher-architecture.md)을 따른다. 부품명·시험 형상·파일명에 맞춘 모듈과 분기를 금지한다. 알고리즘 선택 근거는 형상·위상 제약과 검증 가능한 적용 조건으로 남긴다.
- 기하 판정과 공차는 국소 목표 크기 `h` 또는 모델 특성 길이 `L_char`로 무차원화한다. 고정된 mm 값이나 전역 좌표계의 길이·축·원점에 의존하지 않는다. 모든 벤치마크에서 강체 변환 SE(3) 불변성과 균일 배율(0.01, 1, 100)에 따른 공변성을 검증한다.
- 새 메시 개선 로직은 통합 위상·변분 최적화 커널의 연산자·제약·목적함수로 확장한다. 증상별 `*_repair.py` 신설은 금지한다. 예외는 기존 커널로 표현할 수 없는 근거, 일반화 시험과 통합 계획을 설계 문서에 기록하고 아키텍처 검토를 거쳐야 한다.
- 고난도 수학·수치해석·알고리즘 설계는 Codex(`gpt-6.3-astra`)가 직접 주도한다. 하위 에이전트는 범위가 명확한 감사·교차 조사에 활용한다. Antigravity 오케스트레이터는 아키텍처를 검토하고 가정과 설계상의 약점을 지적한다.

## Phase 1 공개 계약 (MESHER-GEN-02)

- 의존 순서는 `base → reconstruction → adapters → application → pipeline → cli`다. CAD 생성 SDK는 격리된 작업 프로세스에서만 불러온다.
- `mesh`의 현재 지원 범위와 미충족 출시 기준은 설계 문서 4절에 기록한다. 지원하지 않는 요청은 명시적으로 거부하고, `reopen --verify-assets`로 보고서와 산출물의 해시를 확인한 뒤 게시한다.
- 공개 계약 변경 시 `tests/test_general_pipeline.py`와 `tests/test_invariance_laws.py`에서 기존 메시 변환과 CAD 재생성 결과를 각각 검증한다.
- 곡선·곡면은 원본 CAD에서 투영과 방향을 확인한다. 표본 오차의 분모와 검증 범위를 보고서에 밝히며, CAD 각도에 따른 SJ 예외는 근거가 있는 개별 모서리점에만 적용한다.
- 매개변수 특이점의 크기장·연결을 변경할 때는 주기 경계 양쪽의 연결과 회전·배율 변경 후 재생성 결과를 검사한다. 중복 면을 삭제하거나 검증 한도를 완화해 통과시키지 않는다.

## MESHER-GEN-03 Track 1

- [제어·품질 기준 명세](docs/commercial-and-academic-meshing-reference.md)에 따라 정규화된 CAD 제어와 품질 프로필을 검증한다. 기존 고급 CAD 어댑터의 설정 형식은 별도로 유지한다.
- 지정한 분할 수는 저장한 MSH의 공유 모서리에서 확인한다. 품질 프로필의 경고 모드에서도 기존 기하·위상·부호 검증을 생략하지 않는다.
- 전역 곡률 제어는 SDK 곡률 크기장에도 반영한다. 와셔 자동 분할 수는 인접 면·영역의 크기 상한을 모서리에 반영한 뒤 회전각과 현 오차 한도로 정한다. 명시한 분할 수는 그대로 검증한다.
- `tests/test_mesh_controls.py`와 `tests/test_quality_criteria.py`에서 제어·품질 기준을 검사하고 공개 API와 좌표 변환 시험을 함께 실행한다.

## MESHER-GEN-04 Track 1 / PR-B1

- Tet4 위상 변경은 `reconstruction/mesh_complex.py`의 `TetComplex` 트랜잭션으로 적용한다. 영역별 방향 경계, 공유면, 보호 개체, 이동점의 전체 스타와 양의 행렬식을 검사한다. 취소하거나 거부하면 기존 리비전을 유지한다.
- `reconstruction/tet_optimizer.py`에서만 국소 개선 순서와 채택 기준을 관리한다. `fix_quality`와 `reconstruct_cavity`의 선택은 현재 배열의 0 기반 행 번호다. 품질 요약의 1 기반 ID와 구별한다.
- 3차원 CAD 작업에서는 원래 좌표로 복원하기 전에 정규화된 체적 내부만 개선한다. CAD 표면과 영역 간 공유면을 고정하고 보고서의 `certification.optimization.stage4`를 저장 메시와 대조한다.
- `tests/test_mesh_complex.py`, `tests/test_tet_optimizer.py`에서 연산자, 취소, 해석 미분, 좌표 변환과 기존 네 진입점을 검증한다. 공개 파이프라인과 재생성 시험의 허용 오차를 유지한다.

## MESHER-GEN-04 Track 1 / PR-B2 · Phase 2 완료

- 9개 기존 진입점의 통합 상태는 설계 문서 1절에 기록한다. 스타 순서와 충돌 색칠, 제약 최적화, 부호 품질, 트랜잭션은 `tet_optimizer`, `linear_quality`, `mesh_complex`에서 관리한다. 동점은 안정적인 ID로 판정하고 길이는 국소 모서리 길이 또는 곡선 호 길이로 정규화한다.
- 원본과 시험 좌표의 연결을 함께 검증하고, 허용 변위와 CAD 곡선·인접 면 거리 및 변경 경계의 교차 검사를 유지한다. 고정 면이 품질을 제한하면 Stage 1–2에 원본 모서리와 면 정보를 돌려준다.
- 공개 `mesh()`에서 호환 템플릿을 선택하지 않는다. 재현 작업에서만 `--allow-two-face-template`, `--ruled --allow-ruled-template`, 검증된 고급 설정 `structured_blocks=True, block_partition="revolved"`를 사용한다.
- `tests/test_phase2_consolidation.py`의 고정 입력 비교, 강체 변환·세 배율 시험, 거부·복구와 명시적 선택 시험을 기존 의존 경계·금지 표식·CAD 재생성 시험과 함께 유지한다.

## MESHER-GEN-05 Phase 3 / PR-C1

- PR-C1의 공개 생성 범위는 정합 Tri3·Tet4와 Tri6·Tet10이다. 혼합 요소의 품질 평가와 솔버 순열 지원을 생성 가능 여부와 구분한다. 차수를 자동으로 낮추지 않는다.
- `high_order_quality`는 저장된 이진 좌표로 Bernstein 계수의 부호를 정확히 판정한다. 가우스점 검사만으로 채택하지 않는다. 하한이 불확실하면 세분화하고 미결 상태에서는 게시하지 않는다.
- 모든 차원에서 같은 무방향 모서리에는 하나의 중점 ID만 부여한다. 원본 CAD 투영, 감쇠, `tet_optimizer`의 곡면 재배치 뒤에는 변경점의 전체 스타와 저장 좌표를 재검증한다. CAD 잔차와 투영 목표까지의 거리를 구분해 보고한다.
- MSH 2.2는 `mesh.msh22.meta.json`과 함께 `read_msh_package`로 다시 읽는다. 보고서에 두 파일의 해시를 포함한다. CalculiX는 명시한 Gmsh 형식으로 순열을 적용한 뒤 실제 include를 역변환해 ID와 연결, 부호를 다시 확인한다.
- `tests/test_high_order_quality.py`, `tests/test_msh22_and_order2_pipeline.py`, 공개 계약 및 좌표 변환 시험을 함께 유지한다. 고차 표면의 국소 방향 증명과 연속 CAD 법선·전역 교차 증명을 구분한다.

## MESHER-GEN-05 Phase 3 / PR-C2

- 2차원은 `tri`와 `quad-dominant`, 3차원은 `auto`·`tet`·`hex-dominant`를 받는다. 두 차수와 두 MSH 형식에서 같은 검증 기준을 적용한다. CalculiX include는 3차원만 지원한다.
- `quad_recombination`은 공유 곡선과 주기 경계를 고정하고 내부 삼각형만 짝짓는다. `sweep_topology`에서 캡·벽·연결 경로와 정수 분할을 정하고 `occ_sweep`에서 원본 CAD에 투영한다. 축, 부품명, 길이 단위로 경로를 고르지 않는다.
- 공유면은 양쪽의 전체 다각형 순환과 중점 ID가 일치해야 한다. 정합이나 인증에 실패하면 연결 영역의 스윕을 폐기하고 사면체로 재생성한다. 피라미드를 생성하지 않는다. `summary.hybrid`에 실제 면적·체적 비율, 영역별 방법과 대체 이유를 남긴다.
- 블록 키는 차원·개체 태그·Gmsh 형식이다. Stage 4 개수는 저장한 사면체에만 대조한다. CalculiX 형식별로 요소를 묶고 이어 쓰기 행을 합친 뒤 각 순열을 역변환한다. 반올림한 좌표로 다시 검증한다.
- `tests/test_hybrid_quad_and_sweep.py`의 재생성·분할·공유면·오류 시험을 고차, MSH, 의존성 및 금지 표식 시험과 함께 유지한다. 3절의 전체 출시 기준과 개별 회귀 시험 결과를 구분한다.

## MESHER-GEN-06 / Issue #16

- 논리 캡은 공유 모서리에서 접평면이 일치하는 연결 성분이다. 내부 트림은 벽 대응에서만 제외한다. 원래 면별 요소와 모서리 노드, 주기 이음선, 구멍과 공유면 검사를 유지한다.
- 면 연결 성분의 후보 순위와 분할 제약은 함께 푼다. 탐색 한도나 인증 실패 시 사면체 대체 사유를 기록한다. 형상 이름과 절대 좌표를 후보 선택에 쓰지 않는다.
- `tools/benchmark_matrix.py`의 원자료와 `docs/benchmark-matrix-report.md`를 구분한다. 시간 초과·대체·백분위수 미달을 생략하지 않는다. 단일 표본과 미측정 작업량을 3절 출시 통과로 보고하지 않는다.
- `tests/test_multipatch_and_benchmarks.py`와 기존 혼합 메시·의존 경계·금지 표식 시험을 함께 실행한다.

## MESHER-GEN-07 / Issue #18

- 곡면을 다시 분할할 때 생성 목표와 검증 분모를 구분한다. 원래 개체별 크기 상한과 지정한 분할 수, 회전각, CAD 오차 한도를 유지한다. 얇은 벽의 간격은 두 경계의 꼭짓점을 일대일로 연결하는 균일 분할 경로 전체에서 구한다.
- 사면체 제품 격자는 공유면 순환, 전체 모서리 스타와 저장한 분할 수를 검사하고 기존 Stage 4를 거친다. 원기둥의 주기 이음선과 여러 판이 만나는 공유 곡선은 중점까지 같은 노드 ID를 사용한다. 곡면 트림을 벗어난 중점은 같은 면 안에서만 다시 투영한다.
- `tests/test_adaptive_products.py`, `tests/test_product_tetrahedra.py`, `tests/test_sweep_divisions.py`, `tests/test_bernstein_extrema.py`, `tests/test_sheet_incidence.py`, `tests/test_nonbulk_benchmarks.py`와 기존 회귀 시험을 함께 실행한다. 9개 형상군의 내부 표본과 전체 출시 기준을 구분한다. 벽 단면 표본으로 전체 두께의 해상도를 단정하지 않는다.
- 독립 1차원 생성과 보·트러스 출력의 미구현 범위는 설계 문서 4절에 기록한다. 기존 경계선 요소와 `mesh_cad` 반환 형식을 유지한다.

## MESHER-GEN-08 / Issue #20

- `MeshRequest.allow_pyramids`의 기본값은 `False`다. 3차원 `hex-dominant`에서만 활성화하며 정합 스윕부터 시도한다. 기본 경로에서는 피라미드를 거부하고 스윕이 불가능한 영역은 기존 사면체 대체 경로를 유지한다.
- 활성화한 경우 스윕하지 못한 1차 영역마다 원래 CAD 삼각형과 공유 노드를 고정한다. Hex8·Pyramid5·Tet4가 모두 있어야 한다. 코어 인증 실패나 2차 피라미드 요청은 명시적으로 거부한다. Stage 4에서는 사면체만 변경한다.
- 저장한 MSH와 반올림한 INP에서 면 순환, 개체별 소유권, 부호, 체적과 인터페이스 개수를 검증한다. C3D5는 해당 형식을 읽을 수 있는 프로그램과의 교환용이다. 기본 CalculiX 2.24에서는 지원하지 않으므로 경고를 유지한다.
- `tests/test_unified_solid_hybrid.py`의 두 MSH 형식, 좌표 변환, 공유면과 거부 시험을 공개 계약·불변성·의존 경계·금지 표식 시험과 함께 실행한다. 벤치마크에서는 스윕과 내부 코어 실측치를 구분한다.

## Issue #21 / 평면 형상의 모서리 분할

- 개체별 크기 상한이나 크기장, 벽 두께 방향의 목표 간격이 없으면 지정한 모서리 분할 수만 적용하고 균일 크기 설정과 Gmsh 경계 크기 보간을 유지한다. `tests/test_mesh_controls.py`에서 저장한 분할 수와 `calculix_structural` 엄격 검증, 벽을 가로지르는 모든 모서리를 지정했을 때의 인접 모서리 세분화를 함께 확인한다.

## Issue #24 / 적층·다단 돌출 형상

- 공유면의 캡·벽 역할이 충돌하면 양쪽 후보를 함께 제한한다. 탐색 한도 안에서 분할 수 제약을 만족한 해를 유지한다.
- 원본 CAD의 평면 법선과 모선으로 높이 방향을 정한다. 투영한 트림을 함께 분할하고 각 높이에서 같은 평면 노드 ID를 공유한다. 내부 가상 절단면을 원본 CAD 면으로 내보내지 않는다.
- `tests/test_layered_sweep.py`에서 적층 공유면과 원본 모서리 분할 수, 단일·분할 돌출체 및 회전·배율 공변성을 확인한다. 기존 GEN-07·GEN-08과 #21의 검증 기준을 유지한다.
