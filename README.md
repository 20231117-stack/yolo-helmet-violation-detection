# 건설현장 안전모 미착용 탐지 오탐 감소
YOLOv8 + 다중 객체 추적(MOT) + 시간적 다수결

기존 YOLOv8 탐지 결과를 프레임마다 독립적으로 사용하면, 같은 작업자가 안전모를 착용하고 있어도 순간적으로 미착용으로 잘못 판단되는 경우가 있다.

이번 프로젝트에서는 기존 탐지 모델은 그대로 사용하고, ByteTrack과 작업자별 시간적 다수결을 추가하였다. 동일한 작업자를 추적하면서 여러 프레임의 결과를 종합해 불필요한 미착용 경고를 줄이는 것을 목표로 하였다.

**개선 전 (기존 방식)**

![개선 전](report_images/before_baseline.webp)

**개선 후**

![개선 후](report_images/after_improved.webp)

같은 영상에서 기존 방식은 파란 안전모를 쓴 ID 11을 "미착용"으로 잘못 판단하지만, 개선 후에는 "착용" 상태를 유지한다. 개선 후 화면에는 작업자별 ID와 착용 상태, 오른쪽 패널의 작업자 카드와 현장 위험도, 위반 기록이 함께 표시된다.

## 1. 참고 프로젝트

- 원본: [Construction-Site-Safety-PPE-Detection](https://github.com/snehilsanyal/Construction-Site-Safety-PPE-Detection)
- 사용 모델: YOLOv8n (`models/best.pt`)
- 탐지 클래스: Hardhat, NO-Hardhat, Person 등 총 10개

원본 프로젝트에서 제공하는 학습된 모델을 그대로 사용하였다. 모델을 다시 학습하기보다는 작업자 추적과 착용 상태 판단 방식을 개선하는 데 집중하였다.

## 2. 주요 개선 내용

| 구분 | 기존 방식 | 개선 방식 |
|---|---|---|
| 객체 추적 | 프레임별 탐지 | ByteTrack으로 작업자 ID 유지 |
| 안전모 연결 | 개별 객체 탐지 | 작업자 머리 영역 기준 연결 |
| 착용 판단 | 현재 프레임 기준 | 최근 15프레임 다수결 |
| 상태 변경 | 순간 오판이 바로 반영 | 히스테리시스로 상태 안정화 |
| 신규 객체 | 즉시 판단 | 1초 이상 추적 후 판단 |
| 장면 전환 | 별도 처리 없음 | 추적 및 투표 기록 초기화 |
| 위반 기록 | 없음 | CSV 및 증거 사진 저장 |
| 모니터링 | 탐지 박스 중심 | 작업자별 착용 상태와 위험도 표시 |

### 시간적 다수결

작업자별로 최근 15프레임의 탐지 결과와 신뢰도를 저장한다. 이를 이용해 미착용 비율을 계산하고 다음 기준에 따라 착용 상태를 결정한다.

- 미착용 비율 0.7 이상: 미착용
- 미착용 비율 0.3 이하: 착용
- 그 사이: 이전 상태 유지
- 판정 결과가 5개 미만: 확인 중

한두 프레임의 잘못된 탐지 결과만으로 상태가 바뀌지 않도록 하였다.

## 3. 실험 결과

### 3.1 정량 평가

3개 영상(`site_rooftop_crew.mp4`, `site_workers_walking.mp4`, `eval_videos/hq_ppe1.mp4`)에서 총 5,484개의 작업자×프레임 샘플을 평가하였다. 안전모 미착용을 양성으로 설정하였다.

| 지표 | 기존 | 개선 |
|---|---:|---:|
| Accuracy | 0.985 | 0.999 |
| Precision | 0.778 | 1.000 |
| Recall | 0.840 | 0.975 |
| F1-score | 0.808 | 0.987 |
| FP | 48 | 0 |
| FN | 32 | 5 |
| 오경보 | 16건 | 0건 |

![혼동행렬](report_images/confusion_matrix.png)

기존 YOLOv8 모델을 변경하지 않았으므로 모델 자체의 mAP는 동일하며, 여기서는 최종 착용 상태 판정 성능을 비교하였다.

### 3.2 Ablation 실험

기능을 하나씩 추가하며 각 기능의 효과를 비교하였다.

| 단계 | FP | F1 |
|---|---:|---:|
| 기존 방식 | 48 | 0.808 |
| 추적 추가 | 135 | 0.745 |
| 다수결 추가 | 78 | 0.832 |
| 히스테리시스 추가 | 10 | 0.963 |
| 신뢰도 가중 추가 | 10 | 0.963 |
| 신규 트랙 확인 추가 | 0 | 0.987 |

장면 전환 실험, 투표 창 크기 실험, 한계 분석 등 자세한 내용은 보고서에 정리하였다.

## 4. 실행 준비

학습된 모델(`models/best.pt`)과 시연·평가 영상(`source_files/`, `eval_videos/`)을 저장소에 포함하였으므로 별도 준비 없이 바로 실행할 수 있다. 모델은 [원본 저장소](https://github.com/snehilsanyal/Construction-Site-Safety-PPE-Detection)의 것을 그대로 사용하였고, 영상의 출처는 아래 "테스트 영상 출처"에 정리하였다.

## 5. 실행 방법

필요한 라이브러리를 설치한다.

```bash
pip install -r requirements.txt
```

영상 목록에서 번호나 파일 이름을 선택해 실행할 수 있다.

```bash
python run_demo.py
```

직접 실행하려면 다음 명령어를 사용한다.

```bash
python ppe_monitor.py --show
python ppe_monitor.py --video source_files/hardhat.mp4 --show
python ppe_monitor.py --video source_files/hardhat.mp4 --view both
python ppe_monitor.py --video 0 --show
```

마지막 줄은 웹캠으로 실행하는 명령어이다.

정량 평가 및 Ablation 실험은 3개 평가 영상을 먼저 실행해 프레임별 CSV를 만든 뒤 진행한다.

```bash
python ppe_monitor.py --video source_files/site_rooftop_crew.mp4
python ppe_monitor.py --video source_files/site_workers_walking.mp4
python ppe_monitor.py --video eval_videos/hq_ppe1.mp4
python evaluate_metrics.py
```

결과 영상과 기록은 `results_monitor/`, 평가 결과와 그래프는 `results_eval/`에 저장된다.

## 6. 파일 구성

| 파일 / 폴더 | 역할 |
|---|---|
| `ppe_monitor.py` | 객체 추적, 다수결, 장면 전환, 모니터링 및 기록 |
| `run_demo.py` | 영상 선택 및 자동 실행 |
| `evaluate_metrics.py` | 성능 평가, 혼동행렬, Ablation 실험 |
| `requirements.txt` | 필요한 라이브러리 목록 |
| `models/best.pt` | 원본 프로젝트의 학습된 YOLOv8n 모델 (변경 없음) |
| `source_files/` | 시연 영상 |
| `eval_videos/` | 정답 기반 평가 전용 영상 |
| `report_images/` | 개선 전후 비교 화면, 평가 그래프 |

## 7. 테스트 영상 출처

- `site_rooftop_crew.mp4`: [Uze1ess/PPE_compliance](https://github.com/Uze1ess/PPE_compliance)
- `site_workers_walking.mp4`: [RUI-LIU7/Helmet_Detection](https://github.com/RUI-LIU7/Helmet_Detection)
- `hardhat.mp4`: [Construction-Site-Safety-PPE-Detection](https://github.com/snehilsanyal/Construction-Site-Safety-PPE-Detection)
- `eval_videos/hq_ppe1.mp4`: [its-kind-of/PPE-Detection-YOLO](https://github.com/its-kind-of/PPE-Detection-YOLO)

일부 테스트 영상은 실행 및 평가를 위해 해상도를 변환하여 사용하였다.