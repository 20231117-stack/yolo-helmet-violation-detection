# 건설현장 안전모 미착용 탐지 오탐 감소 (YOLOv8 + MOT + 시간적 다수결)

YOLOv8 PPE 탐지 모델은 **프레임마다 독립적으로** 판정하기 때문에, 같은 작업자가 착용(초록)과 미착용(빨강) 사이를 오가는 **깜빡임 오탐**이 생깁니다.
이 프로젝트는 탐지 모델은 그대로 두고, **다중 객체 추적(MOT, ByteTrack)**과 **작업자별 시간적 다수결**을 더해 순간적인 오판을 걸러내고, 실제로 지속되는 위반만 경고합니다.

![compare](report_images/compare_1_helmet_misjudged.jpg)
*왼쪽: 기존 방식(프레임 단위), 파란 헬멧을 쓴 ID 11을 "미착용"으로 오판 / 오른쪽: 개선 방식, "착용"으로 정상 판정*

## 참고 코드 (Baseline)

- 원본 저장소: [snehilsanyal/Construction-Site-Safety-PPE-Detection](https://github.com/snehilsanyal/Construction-Site-Safety-PPE-Detection)
- YOLOv8n으로 학습된 `models/best.pt` (10 classes: Hardhat, NO-Hardhat, Person, Safety Vest 등)
- 원본은 프레임 단위 탐지만 제공하며, 작업자 ID 추적과 위반자 기록은 향후 과제(future work)로 남겨져 있습니다.

## 개선 내용

| 구분 | 기존 (Baseline) | 개선 (Improved) |
|---|---|---|
| 판정 단위 | 프레임마다 독립 판정 | **추적 ID(작업자)별** 판정 (ByteTrack, ID 유지 2초) |
| 사람과 안전모 연결 | 없음 | Person 박스 상단 머리 영역 안의 Hardhat / NO-Hardhat만 인정 |
| 순간 오판 처리 | 그대로 경고 | 최근 15프레임 **신뢰도 가중 다수결** + 히스테리시스 |
| 새로 나타난 대상 | 즉시 판정 | **1초 이상 추적된 뒤** 판정 (사람으로 잘못 잡힌 물체 제거) |
| 장면 전환 (편집 영상) | 처리 없음 | 프레임 간 색 분포가 급변하면 **추적과 투표 기록 초기화** |
| 위반 기록 | 없음 | 위반 이벤트(ID, 시작, 종료, 지속시간) CSV와 증거 사진 자동 저장 |
| 화면 | 박스만 표시 | 작업자별 카드(사진, 탐지 신뢰도, 판정 확신도, 위험도), 현장 위험도 |

**판정 규칙**
1. 작업자마다 최근 15프레임의 판정(착용 / 미착용)과 탐지 신뢰도를 저장합니다.
2. 신뢰도로 가중한 미착용 비율이 0.7 이상이면 미착용, 0.3 이하면 착용으로 확정하고, 그 사이 값이면 이전 상태를 유지합니다.
3. 머리가 보이지 않는 프레임은 투표에서 제외합니다.
4. 위험도: 미착용이 3초 이상 지속되면 **높음**, 미착용 확정 직후이거나 판정이 흔들리면 **주의**, 착용이면 **안전**입니다.

## 결과

### 메인 시연 영상: 지붕 철근 공사 현장 (`site_rooftop_crew.mp4`, 41명 추적, 전원 착용)

| 지표 | 기존 | 개선 |
|---|---|---|
| 상태 깜빡임 | 18회 | **0회** |
| 미착용 경고 (모두 오탐) | 9건 | **0건** |
| 0.5초 미만 순간 오탐 | 9건 | **0건** |
| 처리 속도 | 13.6 FPS | 13.6 FPS (투표 연산 0.3 ms/프레임) |

### 정답(Ground Truth) 기반 정량 평가 (3개 영상, 5,484 샘플 = 작업자 × 프레임)

미착용(NO HELMET)을 양성(Positive)으로 두고 계산했습니다.

| 지표 | 기존 | 개선 |
|---|---|---|
| Accuracy | 0.985 | **0.999** |
| Precision | 0.778 | **1.000** |
| Recall | 0.840 | **0.975** |
| **F1-score** | 0.808 | **0.987** |
| FP (오탐 프레임) | 48 | **0** |
| FN (놓친 프레임) | 32 | **5** |
| 오경보 이벤트 | 16건 | **0건** |

![confusion](report_images/confusion_matrix.png)
![metrics](report_images/metrics_comparison.png)

- **mAP**는 탐지 모델의 성능이며, 본 프로젝트는 모델을 바꾸지 않았으므로 기존과 동일합니다. (원본 모델: mAP50 0.809, mAP50-95 0.507)
- 남은 FN 5프레임은 위반을 확정하기까지의 지연(약 0.17초)입니다.

| 평가 영상 | 정답 |
|---|---|
| `site_rooftop_crew.mp4` | 전원 착용 |
| `site_workers_walking.mp4` | 전원 착용 |
| `eval_videos/hq_ppe1.mp4` | 6.0초부터 안전모 벗음 (벗는 동작 중인 5.6~6.0초는 제외) |

### Ablation: 기능을 하나씩 추가했을 때의 변화

| 단계 | FP | FN | Precision | Recall | F1 | 오경보 |
|---|---|---|---|---|---|---|
| 1. 기존 (프레임 단위) | 48 | 32 | 0.778 | 0.840 | 0.808 | 16 |
| 2. + 추적만 (작업자별 마지막 상태 유지) | 135 | 1 | 0.596 | 0.995 | 0.745 | 14 |
| 3. + 다수결 (15프레임) | 78 | 2 | 0.717 | 0.990 | 0.832 | 3 |
| 4. + 히스테리시스 (0.7 / 0.3) | 10 | 5 | 0.951 | 0.975 | 0.963 | 1 |
| 5. + 신뢰도 가중 | 10 | 5 | 0.951 | 0.975 | 0.963 | 1 |
| 6. + 신규 트랙 1초 확인 (최종) | **0** | 5 | **1.000** | 0.975 | **0.987** | **0** |

![ablation](report_images/ablation.png)

- **추적만 추가하면 오히려 나빠집니다.** 한 번 잘못 내린 "미착용" 판정이 계속 유지되기 때문입니다. 추적은 다수결과 함께 써야 효과가 있습니다.
- 가장 큰 개선은 **히스테리시스**입니다. 단순 다수결(50%)은 경계에서 판정이 흔들리지만, 0.7 / 0.3 기준을 두면 확실할 때만 상태가 바뀝니다.
- **신뢰도 가중**은 이번 평가 영상에서는 추가 효과가 없었습니다. 탐지 신뢰도가 비슷한 장면이 대부분이기 때문으로 보입니다.
- **신규 트랙 확인**은 배관 등 물체가 순간적으로 사람으로 잡혀 생긴 마지막 오탐을 제거했습니다.

### 편집 영상(장면 전환) 대응: 실패 발견 → 원인 분석 → 해결

광고 영상 `hardhat.mp4`(장면 전환 약 40회)로 추가 실험한 결과, 처음에는 개선 방식이 오히려 나빠졌습니다.

| hardhat.mp4 (정답: 3.6~10.1초 미착용, 이후 착용) | FP | FN | F1 | 오경보 |
|---|---|---|---|---|
| 기존 (프레임 단위) | 5 | 61 | 0.802 | 2 |
| 개선 (장면 전환 처리 전) | 38 | 82 | 0.653 | 0 |
| **개선 (장면 전환 처리 후)** | **0** | 65 | **0.800** | **0** |

- **원인:** 장면이 바뀌어도 추적기가 다른 사람에게 같은 ID를 이어 붙여, 이전 장면의 "미착용" 판정이 남았습니다(FP 증가). 또 장면마다 새 ID에 1초 확인이 걸려 위반을 놓쳤습니다(FN 증가).
- **해결:** 연속 프레임의 색 분포(HSV 히스토그램, Bhattacharyya 거리)가 0.4를 넘으면 장면 전환으로 보고 추적과 투표 기록을 초기화합니다. 한 전환은 0.5초 안에 한 번만 세고, 전환 직후 등장한 사람은 1초 확인을 면제합니다.
- **기준값 0.4의 근거:** 끊김 없는 CCTV 영상 5개에서 프레임 간 거리는 최대 0.15였고, 광고의 장면 전환은 0.4~0.72였습니다. 따라서 일반 영상에서는 전환이 잘못 감지되지 않으며, 위 3개 평가 영상의 결과(F1 0.987)도 그대로입니다.

### 투표 창 크기 실험

![sweep](report_images/window_sweep_site_rooftop_crew.png)

## 실행 방법

```bash
pip install -r requirements.txt

# 파일 이름만 입력하면 분석, 결과 저장, 결과 요약 출력까지 자동 진행
python run_demo.py

# 직접 실행
python ppe_monitor.py --show                                   # 기본 영상 (site_rooftop_crew.mp4)
python ppe_monitor.py --video source_files/hardhat.mp4 --show  # 다른 영상
python ppe_monitor.py --video 0 --show                         # 웹캠

# 정량 평가 (혼동행렬, Accuracy, Precision, Recall, F1, Ablation)
python ppe_monitor.py --video source_files/site_rooftop_crew.mp4
python ppe_monitor.py --video source_files/site_workers_walking.mp4
python ppe_monitor.py --video eval_videos/hq_ppe1.mp4
python evaluate_metrics.py
```

`results_monitor/`에 결과 영상, 위반 기록(`events_*.csv`), 증거 사진, 그래프가 저장되고, `results_eval/`에 평가 결과가 저장됩니다.

## 파일 구성

| 파일 | 설명 |
|---|---|
| `ppe_monitor.py` | 추적, 다수결 판정, 모니터링 화면, 결과 저장 |
| `run_demo.py` | 영상 파일 이름을 입력하면 전체 과정을 자동 실행 |
| `evaluate_metrics.py` | 정답 기반 혼동행렬, 지표 계산, Ablation 실험, 그래프 생성 |
| `models/best.pt` | 원본 저장소의 YOLOv8n 모델 (변경 없음) |

## 한계 및 향후 과제

- 사람이 촘촘히 겹쳐 있으면 옆 사람의 안전모가 연결될 수 있습니다 (머리 영역 기반 연결의 한계).
- 야구모자나 후드를 안전모로 인식하는 등 YOLO 모델 자체의 오인식은 투표로 해결할 수 없습니다.
- 다수결 때문에 실제 위반 경고가 약 0.2초 늦게 뜹니다.
- 장면 전환이 매우 잦은 편집 영상에서는 장면마다 판정을 다시 모아야 해서 기존 방식보다 나아지지 않습니다 (F1 0.80 수준). 본 방법은 끊김 없는 CCTV 영상에 맞춰 설계되었습니다.
- 평가 영상이 3개이므로, 더 많은 현장 영상으로 검증하는 것이 필요합니다.

## 테스트 영상 출처

- `site_rooftop_crew.mp4`: [Uze1ess/PPE_compliance](https://github.com/Uze1ess/PPE_compliance)의 테스트 영상을 960×540으로 변환
- `site_workers_walking.mp4`: [RUI-LIU7/Helmet_Detection](https://github.com/RUI-LIU7/Helmet_Detection)의 테스트 영상
- `hardhat.mp4`: 원본 저장소([snehilsanyal/Construction-Site-Safety-PPE-Detection](https://github.com/snehilsanyal/Construction-Site-Safety-PPE-Detection))의 테스트 영상
- `eval_videos/hq_ppe1.mp4`: [its-kind-of/PPE-Detection-YOLO](https://github.com/its-kind-of/PPE-Detection-YOLO)의 `ppe1.mp4`를 960×540으로 변환
