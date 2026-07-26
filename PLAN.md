# 📋 프로젝트 기획안: IR-Viewer (SEM Metrology Viewer & Aligner)

## 1. 프로젝트 개요
* **프로젝트명:** IR-Viewer (Image Restoration Viewer)
* **목적:** 대용량(3000x3000) SEM `.tif` 이미지 기반의 Denoising 및 Super Resolution 모델 개발을 위한 전용 비교, 분석, 정합 데스크톱 애플리케이션 개발.
* **핵심 가치:** 
  * 완벽히 동기화된 N분할 시각적 비교 및 고도화된 뷰어 경험 (A/B 토글, 커튼 뷰).
  * 딥러닝 기반 정밀 이미지 매칭 (ROMA, MatchAnything) 및 수동 보정.
  * SEM 계측(Metrology)에 특화된 정량적 지표 및 단면 프로필 실시간 분석.
* **개발 방식:** `uv` 기반 파이썬 환경에서 **Claude Code CLI**를 통한 Agentic Workflow 개발.

---

## 2. 상세 기능 명세 (Functional Specifications)

### A. 동기화 및 고급 시각화 뷰어
* **N분할 화면 지원:** HQ(HR), LQ(LR), DN, SR 결과를 동시에 띄울 수 있는 Splitter 뷰. (1~3분할 단축키 지원)
* **Pan & Zoom 동기화:** 마우스 휠(Zoom)이나 드래그(Pan) 시 활성화된 모든 패널의 좌표와 배율 완벽 동기화.
* **LR 실시간 Resize:** LR 이미지를 로드할 때 HQ 해상도(3000x3000)에 맞춰 실시간 Upscale 렌더링.
* **A/B Flicker 모드:** 특정 키(Tab 등)를 누르는 동안 HQ ↔ DN 이미지가 즉시 교체되며 미세한 차이를 확인하는 고속 토글 기능.
* **Curtain View (오버레이):** 한 패널 안에서 슬라이더를 마우스로 끌어 두 이미지의 경계를 이동시키며 비교.

### B. 이미지 캡처 및 내보내기 (Export & Capture)
* **저장 옵션 1 (병합 저장):** 현재 확대된 뷰를 기준으로 비교 중인 패널들을 가로로 병합(Side-by-side)하여 저장.
* **저장 옵션 2 (활성 뷰 저장):** 현재 확대된 영역 중 선택된 패널의 이미지만 저장.
* **저장 옵션 3 (전체 저장):** 원본 전체 해상도 저장.
* **ROI 마우스 캡처:** 드래그 캡처 모드 활성화(단축키 `C`) 시 마우스로 영역을 드래그하여 즉시 크롭 및 저장.

### C. 정량적 분석 및 SEM 계측 (Metrology)
* **실시간 ROI Metric 계산:** 화면에 확대된 영역 기준 PSNR, SSIM, LPIPS, SNR(신호대잡음비) 실시간 계산 및 표시.
* **Difference Map 시각화:** $\vert{}HQ - DN\vert{}$ 잔차 이미지를 Jet/Inferno 컬러맵으로 렌더링하여 왜곡/아티팩트 영역 직관적 파악.
* **1D Line Profile Plot:** 이미지에 선을 그으면 하단 패널에 위치별 Pixel Intensity(휘도) 그래프를 출력. 여러 이미지의 프로필을 중첩(Overlay)하여 엣지 선명도 비교.
* **간이 LER(Line Edge Roughness) 분석:** 선형 패턴의 엣지 프로필 시각화 지원.

### D. 딥러닝 매칭 및 실시간 추론 연동
* **매칭 파이프라인:** `LQ(LR)` + `HQ(HR)` 폴더 로드 ➡️ 알고리즘 선택(Template Matching, ROMA, MatchAnything) ➡️ 실행 ➡️ `LQ_{algorithm}` 폴더에 정렬된 결과 자동 저장.
* **정밀 보정 지원:** 매칭된 특징점(Keypoint) 시각화 및 Sub-pixel 단위의 수동 Shift(방향키) 미세 조정 기능.
* **실시간 모델 추론(옵션):** 학습된 `.pt`/`.onnx` 가중치를 로드하여 뷰어 내 특정 ROI 영역에 대해 즉각적인 Denoising/SR 추론 실행.

---

## 3. 기술 스택 및 아키텍처

* **언어 및 환경:** Python 3.10+, `uv` (패키지 관리 및 가상환경)
* **GUI 프레임워크:** PyQt6 (UI 스레드와 연산 스레드 분리 필수)
* **데이터 처리:** OpenCV, `tifffile` (대용량 TIF I/O), NumPy
* **딥러닝 프레임워크:** PyTorch, Torchvision
* **유틸리티:** Loguru (로깅)

### 📂 디렉토리 구조 (Claude Code용 설계도)
```text
ir_viewer/
├── pyproject.toml         # uv 의존성 및 프로젝트 메타데이터
├── main.py                # 진입점 (Entry Point)
├── src/
│   ├── ui/                # PyQt6 위젯, 메인 윈도우, 다이얼로그 (DockWidget 포함)
│   ├── viewer/            # QGraphicsView 기반 동기화 뷰어, 커튼뷰, 1D Profile 뷰
│   ├── core/              # TIF I/O, QSettings(상태 유지), 로깅 매니저
│   ├── matching/          # OpenCV TM, ROMA, MatchAnything 래퍼 (QThread Worker)
│   └── analysis/          # PSNR, SSIM 실시간 계산, LER 측정 수학 로직
├── samples/               # 테스트용 3000x3000 TIF 이미지 (HQ/LQ 쌍)
└── logs/                  # 실행 로그 (.log)

# 개발 순서
## 프로젝트 초기화를 진행해줘. 
1. uv를 이용해 pyproject.toml을 세팅하고 PyQt6, opencv-python, numpy, tifffile, loguru, torch 모듈을 추가해.
2. Git repo를 초기화하고 .gitignore를 작성해.
3. tests/generate_dummy.py 스크립트를 작성해서 3000x3000 사이즈의 16-bit grayscale TIF 샘플 이미지(HQ와 노이즈/블러가 낀 LQ) 30쌍을 samples/HQ, samples/LQ에 생성하도록 해.

**✅ 평가 기준**
- `uv sync` 및 `uv run python -c "import PyQt6, cv2, numpy, tifffile, torch, loguru"` 가 에러 없이 성공한다.
- `.gitignore`가 `.venv/`, `__pycache__/`, `*.log`, `logs/`, `samples/` 등 생성물을 제외한다 (원본 소스만 커밋 대상).
- `samples/HQ`, `samples/LQ`에 각 30장씩 생성되며, `tifffile.imread`로 읽었을 때 `shape == (3000, 3000)`, `dtype == uint16`이다.
- LQ 이미지가 HQ 대비 노이즈/블러가 실제로 적용되어 있다 (예: LQ의 PSNR(HQ, LQ) < 40dB, 또는 LQ 표준편차/고주파 성분이 HQ보다 낮음을 스크립트로 확인).

## src/ 뼈대를 만들고 메인 UI를 작성해.
1. QMainWindow를 상속받은 메인 창과 우측/하단에 도킹 가능한(QDockWidget) 파일 리스트를 만들어. QSettings로 앱 종료 시 레이아웃 상태를 기억해야 해.
2. src/viewer/ 폴더에 커스텀 QGraphicsView를 만들어. 이 뷰어는 N개(최대 3분할)가 화면에 배치될 때 마우스 Wheel(Zoom)과 Scroll(Pan) 이벤트가 완벽히 동기화되어야 해. 
3. 단축키(좌우 화살표, 1/2/3 숫자키)로 뷰어 분할 모드를 변경하고 다음/이전 이미지를 넘기는 기능을 연동해. 파일은 tif 확장자 기준으로 로드해.

**✅ 평가 기준**
- 도킹 위젯을 재배치한 뒤 앱을 종료했다가 재실행하면 창 크기/위치/도킹 레이아웃이 그대로 복원된다.
- 3분할 상태에서 한 패널을 확대/이동하면 나머지 패널의 배율과 중심 좌표가 동일 프레임 내에 반영된다 (좌표 오차 1px 이내, 눈에 띄는 지연 없음).
- `1`/`2`/`3` 키로 분할 수가 즉시 전환되고, 좌/우 화살표로 파일 목록의 다음/이전 이미지로 넘어간다.
- 파일 리스트에는 `.tif` 확장자 파일만 표시된다 (다른 확장자 혼입 시 필터링 확인).

## 이미지 캡처 및 시각적 비교 기능을 추가해.
1. 마우스로 드래그하면(QRubberBand) 해당 ROI를 크롭하여 바로 저장하는 단축키(C) 기능을 추가해.
2. 현재 뷰에 보이는 대로 패널들을 가로로 병합하여 저장하는 단축키(Ctrl+Shift+S) 기능을 구현해.
3. 뷰어에 'A/B Flicker 모드(Tab키 유지 시 HQ/DN 이미지 교체)'와 '커튼 뷰(마우스로 드래그할 수 있는 슬라이더 오버레이)' 기능을 추가해.

**✅ 평가 기준**
- `C` 드래그로 지정한 화면 영역과 저장된 크롭 이미지의 픽셀 좌표/크기가 원본 이미지 좌표계 기준으로 일치한다 (뷰 배율 변환 오차 없음).
- `Ctrl+Shift+S` 저장 결과가 현재 확대 배율 기준으로 각 패널을 가로로 병합하며, 해상도 손실이나 크롭 밀림이 없다.
- `Tab` 키를 누르고 있는 동안 이미지 전환이 체감 가능한 지연(예: 100ms 초과) 없이 이루어지고, 키를 떼면 즉시 원래 이미지로 복귀한다.
- 커튼 뷰 슬라이더를 드래그하면 경계선이 마우스 위치를 끊김 없이(프레임 드롭 없이) 따라가며, 경계 좌우 이미지가 정확히 잘려 표시된다.

## src/matching/ 모듈을 구현해.
1. GUI가 멈추지 않도록 QThread를 상속받은 MatchingWorker를 만들어.
2. OpenCV Template Matching과 딥러닝(임시로 ROMA 아키텍처 스터브 코드 작성) 옵션을 UI 콤보박스에 추가해.
3. 매칭 완료 시 LQ_{algo} 폴더에 정렬된 3000x3000 이미지를 동일한 파일명으로 저장하고, 결과를 UI의 파일 리스트에 즉시 갱신해.
4. 사용자가 방향키로 Sub-pixel 미세 조정을 할 수 있는 수동 보정 모드를 추가해.

**✅ 평가 기준**
- 매칭 실행 중에도 UI(스크롤, 다른 이미지 클릭 등)가 멈추지 않고 반응한다 (QThread 분리 검증). 진행 상태 표시와 취소가 가능하다.
- `tests/generate_dummy.py`로 인위적으로 N픽셀 shift시킨 테스트 쌍을 Template Matching에 넣었을 때, 검출된 offset이 실제 shift 값과 오차 1px 이내로 일치한다.
- 매칭 완료 후 `LQ_{algorithm}/`에 원본과 동일 파일명·크기(3000x3000)로 저장되고, 파일 리스트가 수동 새로고침 없이 자동 갱신된다.
- 방향키 1회 입력이 sub-pixel 단위(예: 0.1px)로 정렬을 이동시키며, 조정값이 되돌리기(undo) 가능하다.

## SEM 이미지 평가를 위한 Metrology 기능과 정량 지표를 추가해.
1. 화면에 마우스로 선을 그으면 하단 도킹 팝업으로 1D Line Profile(휘도 그래프)을 출력하는 기능을 만들어. 여러 패널의 프로필을 한 그래프에 겹쳐서(Overlay) 보여줘.
2. 현재 화면에 표시된 ROI 영역을 기준으로 PSNR과 SSIM을 실시간으로 계산해서 상태 표시줄(Status Bar)에 띄워줘.
3. 잔차를 시각화하는 Difference Map(Jet 컬러맵 적용) 뷰 모드를 추가해.
4. src/core/ 로깅 시스템을 완성해서, 모든 매칭 시간, 에러, 지표 계산 결과가 logs/ 폴더에 날짜별 .log 파일로 기록되게 해.

**✅ 평가 기준**
- 그은 선을 따라 표시되는 intensity profile 값이 해당 좌표의 실제 픽셀값(NumPy로 직접 조회한 값)과 정확히 일치한다. 여러 패널의 프로필이 한 그래프에 겹쳐 표시되고 범례로 구분된다.
- PSNR/SSIM 값이 `scikit-image`(`peak_signal_noise_ratio`, `structural_similarity`) 등 레퍼런스 구현 결과와 오차 ±0.01 이내로 일치하고, ROI를 이동/확대하면 상태바 값이 즉시(다음 프레임 내) 갱신된다.
- Difference map의 색상이 `|HQ-DN|` 잔차 크기에 단조 비례하며, 인위적으로 삽입한 아티팩트 영역이 육안으로 식별된다.
- `logs/` 아래 날짜별 `.log` 파일이 생성되고, 매칭 소요시간·에러 스택트레이스·지표 계산 결과가 각각 기록되며, 의도적으로 에러를 유발했을 때도 앱이 죽지 않고 로그로 남는다.


# UI layout Mockup
- plan 생성 시 UI를 어떤식으로 구성할껀지 표시해줘.