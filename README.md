# 건설현장 안전모 미착용 탐지 오탐 감소
YOLOv8 + 다중 객체 추적(MOT) + 시간적 다수결

![실시간 모니터링 화면](report_images/demo_monitor.jpg)

작업자마다 ID와 착용 상태, 판정 확신도를 표시하고, 오른쪽 패널에 작업자 카드와 현장 위험도, 위반 기록을 보여준다.

기존 YOLOv8 탐지 결과를 프레임마다 독립적으로 사용하면, 같은 작업자가 안전모를 착용하고 있어도 순간적으로 미착용으로 잘못 판단되는 경우가 있다.

이번 프로젝트에서는 기존 탐지 모델은 그대로 사용하고, ByteTrack과 작업자별 시간적 다수결을 추가하였다. 동일한 작업자를 추적하면서 여러 프레임의 결과를 종합해 불필요한 미착용 경고를 줄이는 것을 목표로 하였다.

![기존 방식과 개선 방식 비교](report_images/compare_1_helmet_misjudged.jpg)

왼쪽은 안전모 착용자를 미착용으로 잘못 판단한 기존 결과이며, 오른쪽은 개선 후 착용 상태를 유지한 결과이다.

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

또한 새로 등장한 객체는 1초 이상 추적한 뒤 판정하고, 장면이 전환되면 기존 추적 기록을 초기화하도록 구현하였다.

### 모니터링 화면

![지붕 공사 현장 모니터링](report_images/demo_rooftop.jpg)

작업자 41명이 등장하는 지붕 공사 현장이다. 전원 착용 상태로 경고 없이 판정하며, 멀리 있거나 가려진 작업자는 "확인 중"으로 두고 바로 판정하지 않는다.

![미착용 감지 화면](report_images/demo_violation.jpg)

안전모를 손에 들고 있는 작업자를 미착용으로 감지한 화면이다. 미착용이 확정되면 테두리가 빨간색으로 바뀌고, 작업자 카드에 지속 시간과 위험도가, 아래에 위반 기록이 남는다.

## 3. 실험 결과

### 3.1 메인 시연 영상

`site_rooftop_crew.mp4`는 작업자 41명이 등장하며, 전원이 안전모를 착용하고 있는 영상이다.

| 평가 항목 | 기존 | 개선 |
|---|---:|---:|
| 상태 깜빡임 | 18회 | 0회 |
| 미착용 오경보 | 9건 | 0건 |
| 순간 오경보(0.5초 미만) | 9건 | 0건 |
| 처리 속도 | 13.6 FPS | 13.6 FPS |

기존 방식에서는 안전모를 착용한 사람에게도 9건의 경고가 발생했지만, 개선 후에는 해당 영상에서 오경보가 발생하지 않았다.

### 3.2 정량 평가

3개 영상에서 총 5,484개의 작업자×프레임 샘플을 평가하였다. 안전모 미착용을 양성으로 설정하였다.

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

![성능 비교](report_images/metrics_comparison.png)

F1-score는 0.808에서 0.987로 증가했고, 잘못된 미착용 판정(FP)은 48개에서 0개로 줄었다.

기존 YOLOv8 모델을 변경하지 않았으므로 모델 자체의 mAP는 동일하며, 여기서는 최종 착용 상태 판정 성능을 비교하였다.

평가 영상은 `site_rooftop_crew.mp4`, `site_workers_walking.mp4`, `eval_videos/hq_ppe1.mp4`를 사용하였다.

### 3.3 Ablation 실험

어떤 기능이 실제로 효과가 있었는지 확인하기 위해 기능을 하나씩 추가하며 비교하였다.

| 단계 | FP | F1 |
|---|---:|---:|
| 기존 방식 | 48 | 0.808 |
| 추적 추가 | 135 | 0.745 |
| 다수결 추가 | 78 | 0.832 |
| 히스테리시스 추가 | 10 | 0.963 |
| 신뢰도 가중 추가 | 10 | 0.963 |
| 신규 트랙 확인 추가 | 0 | 0.987 |

![Ablation 결과](report_images/ablation.png)

추적만 추가했을 때는 오히려 잘못된 판정이 유지되면서 성능이 떨어졌다. 이후 다수결과 히스테리시스를 적용하면서 오탐이 감소하였다.

신뢰도 가중은 이번 평가에서 추가적인 개선 효과가 없었으며, 신규 트랙 확인 기능을 통해 남아 있던 순간 오탐을 줄일 수 있었다.

### 3.4 장면 전환 문제 개선

장면 전환이 많은 `hardhat.mp4`를 테스트했을 때는 개선 방식의 성능이 오히려 떨어지는 문제가 있었다.

| 구분 | FP | FN | F1 |
|---|---:|---:|---:|
| 기존 방식 | 5 | 61 | 0.802 |
| 장면 전환 처리 전 | 38 | 82 | 0.653 |
| 장면 전환 처리 후 | 0 | 65 | 0.800 |

장면이 바뀌어도 이전 작업자의 추적 ID와 판정이 남는 것이 원인이었다.

이를 해결하기 위해 HSV 히스토그램을 이용한 장면 전환 감지를 추가하고, 전환 시 추적 정보와 투표 기록을 초기화하도록 수정하였다.

그 결과 FP는 38개에서 0개로 줄었지만 F1은 기존 방식과 비슷한 수준이었다.

### 3.5 투표 창 크기 실험

![투표 창 크기 실험](report_images/window_sweep_site_rooftop_crew.png)

투표 창 크기를 1~45프레임 범위에서 비교하였다. 메인 영상에서는 5프레임 이상부터 오경보가 발생하지 않았으며, 최종적으로 15프레임을 사용하였다.

## 4. 실행 방법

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
```

정량 평가 및 Ablation 실험은 3개 평가 영상을 먼저 실행해 프레임별 CSV를 만든 뒤 진행한다.

```bash
python ppe_monitor.py --video source_files/site_rooftop_crew.mp4
python ppe_monitor.py --video source_files/site_workers_walking.mp4
python ppe_monitor.py --video eval_videos/hq_ppe1.mp4
python evaluate_metrics.py
```

결과 영상과 기록은 `results_monitor/`, 평가 결과와 그래프는 `results_eval/`에 저장된다.

## 5. 파일 구성

| 파일 / 폴더 | 역할 |
|---|---|
| `ppe_monitor.py` | 객체 추적, 다수결, 장면 전환, 모니터링 및 기록 (추가) |
| `run_demo.py` | 영상 선택 및 자동 실행 (추가) |
| `evaluate_metrics.py` | 성능 평가, 혼동행렬, Ablation 실험 (추가) |
| `requirements.txt` | 필요한 라이브러리 목록 (추가) |
| `source_files/` | 시연 영상 |
| `eval_videos/` | 정답 기반 평가 전용 영상 (추가) |
| `report_images/` | 모니터링 화면, 비교 화면, 평가 그래프 (추가) |
| `models/best.pt` | 원본 YOLOv8n 모델 (변경 없음) |
| `assets/`, `data/`, `results/`, `output/` | 원본 프로젝트 자료 (변경 없음) |

## 6. 한계 및 향후 개선

- 후드나 일반 모자를 안전모로 지속적으로 오인하는 문제는 다수결만으로 해결하기 어렵다.
- 작업자가 밀집된 상황에서는 다른 사람의 안전모가 잘못 연결될 수 있다.
- 여러 프레임을 확인하기 때문에 실제 미착용 경고가 약 0.17초 늦어질 수 있다.
- 장면 전환이 잦은 영상에서는 성능 개선 효과가 제한적이다.
- 평가 영상이 3개이므로 더 다양한 환경에서 검증이 필요하다.

이번 프로젝트에서는 기존 탐지 모델을 변경하지 않고 추적과 시간적 판정 방식을 추가하여 순간적인 오경보를 줄이고자 하였다. 실제 실험을 통해 각 기능의 효과와 한계를 함께 확인하였다.

## 7. 테스트 영상 출처

- `site_rooftop_crew.mp4`: [Uze1ess/PPE_compliance](https://github.com/Uze1ess/PPE_compliance)
- `site_workers_walking.mp4`: [RUI-LIU7/Helmet_Detection](https://github.com/RUI-LIU7/Helmet_Detection)
- `hardhat.mp4`: [Construction-Site-Safety-PPE-Detection](https://github.com/snehilsanyal/Construction-Site-Safety-PPE-Detection)
- `eval_videos/hq_ppe1.mp4`: [its-kind-of/PPE-Detection-YOLO](https://github.com/its-kind-of/PPE-Detection-YOLO)

일부 테스트 영상은 실행 및 평가를 위해 해상도를 변환하여 사용하였다.