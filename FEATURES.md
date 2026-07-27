# IR-Viewer 기능 요약

PyQt6 기반 SEM(전자현미경) 16-bit grayscale TIF 이미지 비교·정합·복원·분석 뷰어. HQ(원본) / LQ(저품질) / SR·DN(결과) 3개 패널을 완벽히 동기화된 pan/zoom으로 나란히 보여주는 것이 핵심이며, 이 위에 Pair/IR/Measure(비교) · Matching(정합) · SR/DN Inference(추론) · Analysis(히스토그램/프로젝션/이진화) 6가지 모드가 얹혀 있다.

실행: `uv run python main.py`

## 1. 6-모드 구조

툴바 맨 앞의 세그먼트 버튼으로 전환한다. 모드와 무관하게 항상 보이는 공통 기능(폴더 열기, 분할/화면맞춤, 캡처/병합저장, 커튼뷰/DiffMap/LineProfile)이 있고, 모드별 전용 컨트롤만 툴바에서 교체된다. Pair/IR/Measure는 진입 시 각자에 맞는 분할 수(2 또는 3)를 자동 적용하지만, 이후 `1`/`2`/`3`으로 자유롭게 바꿀 수 있다. Matching/SR·DN Inference/Analysis는 분할을 강제하지 않고 마지막 상태를 유지한다.

툴바/메뉴에 노출되는 순서는 Pair → IR → Measure → Matching → SR/DN Inference → Analysis이며, 기본 선택 모드는 Matching이다.

| 모드 | 기본 분할 | 전용 컨트롤 | 용도 |
|---|---|---|---|
| **Pair** | 2 (HQ/LQ) | (없음 — 공통 기능만) | HQ/LQ 2-way 비교 |
| **IR** | 3 (HQ/LQ/SR·DN) | (없음 — 공통 기능만) | HQ/LQ/SR·DN 3-way 비교 (Image Restoration) |
| **Measure** | 3 | HQ Result 토글(`R`) · SR·DN Result 토글(`⇧R`) | HQ/SR·DN을 각각 `result/` 폴더 버전과 토글하며 계측 |
| **Matching** (기본값) | 유지 | 알고리즘 선택 콤보 · 정합 실행 · 수동 보정 모드 | HQ/LQ 정렬(registration) |
| **SR/DN Inference** | 유지 | 모델 열기(.pt/.onnx) · 전체 이미지 추론 · ROI 추론 | 학습된 모델로 LQ 복원 |
| **Analysis** | 유지 | X/Y Projection(전체·밴드) · Otsu 이진화 · 스무딩/블러 · 결과로 저장 | 클릭으로 선택("활성화")한 패널에 대한 히스토그램/프로젝션/이진화 분석 |

## 2. 뷰어 공통 기능

- **동기화 N분할 뷰어**: HQ/LQ/DN 최대 3패널, `1`/`2`/`3`으로 분할 수 전환(현재 분할이 툴바에 체크 표시됨). 한 패널에서 줌/팬 하면 나머지 패널도 scene 좌표 기준으로 정확히 같은 지점을 중심으로 동기화됨(패널 폭이 서로 달라도 어긋나지 않음).
- **화면 맞춤**(`F`): 현재 이미지를 패널 크기에 꽉 차게 재조정.
- **파일 목록 도킹**: 우측 도킹 패널. 좌우 화살표(`←`/`→`)로 다음/이전 파일 탐색. **현재 로드된 소스 전체에 공통으로 존재하는 파일만** 표시(HQ+LQ면 교집합, HQ+LQ+DN이면 셋 다 있는 파일만).
- **레이아웃 영속화**: 창 크기/위치/도킹 배치가 `QSettings`로 종료 시 저장, 재시작 시 복원.
- **상태바 커서 픽셀 리드아웃**: 패널 위에 마우스를 올리면 `역할 (x, y) = 원시값(raw 16-bit)`이 실시간으로 표시됨(줌/디스플레이 스케일링과 무관한 실제 픽셀 값).
- **상태바 줌 % 표시**: 현재 배율을 `확대: NNN%`로 표시, 줌/화면맞춤 시 자동 갱신.
- **패널 클릭으로 "활성화"**: 패널을 클릭하면 테두리로 강조되고 "활성 패널"로 지정된다. 히스토그램·Analysis 모드의 프로젝션/Otsu/블러 도구는 모두 이 활성 패널을 대상으로 동작한다(마우스 호버가 아니라 클릭 기준 — 클릭하기 전까지 아무 패널도 선택되지 않은 상태).
- **히스토그램 도킹**: 활성 패널의 강도 히스토그램(uint16 전체 범위 0–65535 기준, HQ/LQ/DN 간 직접 비교 가능)을 표시, 버튼으로 선형/로그 스케일 전환. Otsu/블러 미리보기가 켜져 있으면 그 처리 결과의 히스토그램을 보여준다(원본이 아님). 활성 패널이 바뀔 때만 재계산.

### 폴더 로딩

- **Pair 폴더 열기…**(`Ctrl+O`): 상위 폴더 하나를 고르면 하위의 `HQ`/`LQ`/`DN` 서브폴더를 자동 인식.
- **HQ/LQ/DN 폴더 열기…**: 역할별로 폴더를 개별 지정(서로 무관한 위치에 있어도 무방). 위 두 방식 모두 툴바의 "폴더 열기 ▾" 드롭다운 하나에 모여 있음.

## 3. 캡처 & 시각적 비교

- **ROI 드래그 캡처**(`C`): 보이는 패널에서 드래그한 영역을 원본 해상도로 잘라 `captures/{role}_{파일명}_{시각}.tif`로 저장.
- **병합 저장**(`Ctrl+Shift+S`): 현재 화면에 보이는 배율 기준으로 보이는 패널들을 가로로 이어 붙여 저장.
- **A/B Flicker**: `T`를 누르고 있는 동안 DN 패널에 HQ 이미지를 즉시 겹쳐 보여줌(떼면 원복) — 미세한 차이 비교용.
- **커튼 뷰**(`V`): DN 패널 안에 드래그 가능한 슬라이더를 오버레이해 HQ와 DN의 경계를 이동시키며 비교.
- **Difference Map**(`D`): DN과 HQ의 `|차이|`를 Inferno 컬러맵으로 시각화.

## 4. 정합(Matching) — Matching 모드

- **알고리즘**: OpenCV Template Matching(서브픽셀 포물선 보정 포함, 실제 구현) / ROMA·MatchAnything(스텁 — offset 0 반환, 추후 실제 모델로 교체 예정).
- **정합 실행**: `QThread`에서 HQ/LQ 전체 쌍을 배치 처리, 결과를 `LQ_{algorithm}/`에 저장하고 완료 시 파일 목록이 자동 갱신되며 DN 슬롯에 결과가 연결됨.
- **수동 보정 모드**(`M`): 켜져 있는 동안 방향키로 LQ를 0.1px 단위로 미세 이동, 실시간 미리보기.
- 진행/에러/최종 offset이 `logs/`에 기록됨.

## 5. Metrology(계측) — 항상 동작

- **상태바 지표**: 현재 로드된 이미지 전체(HQ vs DN) 기준 PSNR / SSIM / SNR / LPIPS / DISTS를 파일 전환·추론 완료 시점에 백그라운드 `QThread`(`MetricsWorker`)에서 계산해 표시. 줌/팬으로는 재계산되지 않음(과거 ROI 기준·`viewChanged`마다 동기 재계산하던 방식은 줌 1틱당 최대 ~330ms GUI 블로킹을 유발해 제거됨).
- **Line Profile**(`L`): 패널 위에 선을 그으면 하단 도킹에 HQ/LQ/DN 세 이미지의 밝기 프로필을 겹쳐서 표시, x축은 실제 픽셀 거리로 표기.
- 계산된 지표는 파일 전환 시 `logs/`에 함께 기록됨.

## 6. Image Restoration(모델 추론) — SR/DN Inference 모드

- **모델 열기**: `.pt`(TorchScript) 또는 `.onnx` 가중치 파일 선택. 모델 로딩은 백그라운드 스레드에서 수행(GUI 블로킹 없음).
- **전체 이미지 추론**: 로드된 LQ 전체(3000×3000)에 모델을 실행해 결과를 DN 패널에 표시.
- **ROI 추론**: 토글 후 LQ 패널에서 드래그한 영역만 추론. 경계 아티팩트 방지를 위해 여유 마진(16px)을 포함해 추론한 뒤 요청 영역만 잘라 원본 위에 합성.
- ⚠️ 아직 실제 학습된 모델이 없어 `tests/generate_dummy_model.py`로 만든 고정 샤픈 커널 더미 모델로 파이프라인만 검증된 상태. 실제 모델 연동 시 `src/inference/engine.py`의 전처리/후처리(정규화 [0,1], 단일 채널 (1,1,H,W)) 규약을 모델에 맞게 조정 필요.

## 7. Measure 모드 — result 폴더 토글 계측

HQ/SR·DN 각 역할 폴더 밑에 `result/{동일 파일명}` 이 있으면(예: `HQ/result/sem_0001.tif`), 단축키(`R`: HQ, `⇧R`: SR·DN)로 원본 ↔ result 이미지를 즉시 전환해서 볼 수 있다. 파일을 다른 것으로 넘겨도 토글 상태는 유지되며(새 파일의 result가 없으면 원본으로 표시), result 파일이 없는 상태에서 토글을 누르면 자동으로 되돌아가고 로그에 경고가 남는다. Analysis 모드에서 Otsu/블러를 적용한 뒤 "결과로 저장"을 누르면 바로 이 `result/` 경로에 저장되어 Measure 모드에서 곧바로 확인할 수 있다.

## 8. Analysis 모드 — 클릭으로 선택한 패널 대상 분석 도구

- **X/Y Projection (전체)**: 활성 패널 전체의 열(column)별/행(row)별 평균 밝기 곡선을 하단 Projection 도킹에 표시.
- **밴드 프로젝션**: "Y-band → X Proj."를 켜면 활성 패널 위에 드래그 가능한 가로 밴드(높이 30px 상당)가 나타나고, 그 y-구간 안에서만 평균낸 X projection이 실시간으로 갱신됨. "X-band → Y Proj."는 세로 밴드로 반대 방향(x-구간 → Y projection) 동작. 네 프로젝션 토글은 상호 배타적이며, 활성 패널을 바꾸면 밴드도 새 패널로 옮겨진다.
- **Otsu 이진화 / 스무딩(블러)**: 활성 패널에 미리보기로 적용(둘은 상호 배타적). 켜져 있는 동안 히스토그램/프로젝션은 처리된 이미지를 기준으로 계산된다.
- **결과로 저장**: 현재 적용된 Otsu/블러 결과를 활성 패널 역할의 `result/{파일명}`으로 저장 — Measure 모드의 result 토글과 바로 연동됨.
- Line Profile(`L`)과 Histogram 도킹도 이 모드에서 그대로 사용 가능(둘 다 모드-공통 기능).

## 9. 아키텍처

```
src/
├── ui/        # MainWindow, 파일 목록/히스토그램/프로젝션/Line Profile 도킹 — PyQt 위젯
├── viewer/    # SyncGraphicsView(동기화 뷰), ViewerPanel(밴드 셀렉터 포함) — PyQt 위젯
├── core/      # TIF I/O, ROI 크롭/병합, QSettings, 로깅 설정 — 순수 함수
├── matching/  # 정합 알고리즘(algorithms.py, 순수) + QThread 워커(worker.py, 얇은 래퍼)
├── analysis/  # PSNR/SSIM/SNR/LPIPS/DISTS, Difference Map, Line Profile 샘플링, 히스토그램,
│              # X/Y projection, Otsu/스무딩(processing.py) — 순수 함수
└── inference/ # 모델 로딩/추론(engine.py, 순수) + QThread 워커(worker.py, 얇은 래퍼)
```

`matching`/`analysis`/`inference`는 PyQt 의존성이 전혀 없는 순수 Python으로 분리되어 있어(CLAUDE.md 아키텍처 방향), 나중에 원격 서버(FastAPI 등)로 계산을 옮기더라도 이 모듈들은 그대로 재사용 가능하다.

## 10. 데이터 생성 / 테스트

- `tests/generate_dummy.py`: HQ/LQ 더미 SEM 이미지 30쌍 생성(`samples/`). `--variant`로 shift_small/shift_large/heavy_noise/lowres 등 정합 난이도가 다른 세트 추가 생성 가능(`samples_variants/`), ground-truth shift가 CSV로 함께 저장됨.
- `tests/generate_dummy_model.py`: SR/DN Inference 모드 검증용 더미 `.pt`/`.onnx` 모델 생성.
- 테스트 161개, `QT_QPA_PLATFORM=offscreen uv run pytest tests/`로 헤드리스 실행.

## 알려진 한계

- ROMA / MatchAnything 정합 알고리즘은 스텁(항상 offset 0).
- SR/DN Inference 모드는 실제 학습된 모델 없이 더미 모델로만 검증됨.
- 밴드 프로젝션의 밴드 폭(30px)은 현재 고정값 — 드래그로 위치만 옮길 수 있고 크기 조절 UI는 없음.
- DISTS는 VGG16 사전학습 가중치를 최초 1회 네트워크로 내려받아야 함(LPIPS의 AlexNet과 동일한 성격) — 오프라인 환경에서는 자동으로 "N/A"로 표시.
- (검토 후 보류) 썸네일 필름스트립: Geeqie의 파노라마 뷰에 해당하나, 대용량 16-bit TIF의 백그라운드 썸네일 생성/캐싱이 별도 엔지니어링 작업이라 현재 교집합 기반 텍스트 파일 목록 대비 이득이 크지 않다고 판단해 보류.
- (검토 후 보류) FastStone 스타일 돋보기(magnifier) 툴: 이미 존재하는 커튼뷰/A-B Flicker/Difference Map이 픽셀 단위 비교 목적을 상당 부분 커버하고 있어 우선순위를 낮춤.
