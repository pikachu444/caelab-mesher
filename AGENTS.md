# 개발·저장소 운영 규칙

## 저장소 역할과 소유 범위 (2026-12-14 통합 방향)

- **정식 소유 범위**: `caelab-mesher`는 CAELab 툴체인의 **독립 CAD 메셔 백엔드**다(`STEP`/`BREP`/`IGES` → `MSH 4.1`, 품질·진단 보고서 JSON, CalculiX include 블록, C++20/OCCT 네이티브 커널).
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
