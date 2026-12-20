# 비보잉 동작 분류

MediaPipe Pose 관절 좌표로 탑록, 풋워크, 윈드밀, 플레어, 헤드스핀, 프리즈를 구분한다. 관절 좌표를 30fps로 맞추고, 0.5초 간격의 1초 조각을 만들어 모델에 넣는다.

## CSV만으로 시연 영상 보기

1. GitHub에서 **Code → Download ZIP**을 누르고 압축을 푼다.
2. **Python 3.9 64비트**를 설치한 Windows에서 `requirements.txt`가 있는 폴더를 연다. VS Code 터미널이나 PowerShell에서 아래 명령을 실행한다.

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe pipeline/scripts/p10_render_csv_demo.py --final final_20ep --unseal
```

3. **`pipeline/results/csv_demo_final_20ep.mp4`**를 연다. 데모 3과 직접 촬영 구간을 이어 붙인 **2분 30초** 영상이다. 왼쪽에는 스켈레톤, 오른쪽에는 실제 정답과 모델 예측이 나온다. 예측한 동작의 확률은 크게, 나머지 다섯 동작의 확률은 그 아래에 작게 표시한다. 정답 기술이 없는 휴식·전환 구간은 **동작 없음**으로 표시한다.

이 명령은 저장소에 포함된 관절 좌표와 아래 예측 CSV를 읽는다. 원본 영상이나 모델 재학습 없이 실행할 수 있다. MP4는 명령을 실행한 PC에서 생성된다.

| 영상 구간 | 예측 CSV |
|---|---|
| 데모 3 | [pred_demo3_final_20ep_fix.csv](pipeline/results/pred_demo3_final_20ep_fix.csv) |
| 직접 촬영 | [final_self_windows_final_20ep.csv](pipeline/results/final_self_windows_final_20ep.csv) |

## 모델을 다시 실행해 평가와 시연 재현하기

위에서 패키지를 설치한 뒤 아래 순서로 실행한다. `p2`는 관절 좌표를 학습용 조각으로 만들고, `p4`와 `p8`은 제공된 체크포인트로 예측 CSV를 다시 저장한다. 마지막 `p10`은 새로 만든 CSV를 영상으로 보여 준다.

```powershell
.\.venv\Scripts\python.exe pipeline/scripts/p2_create_dataset.py --no-airchair --out c3
.\.venv\Scripts\python.exe pipeline/scripts/p4_predict.py --final final_20ep --split demo3 --unseal --fix-isolated
.\.venv\Scripts\python.exe pipeline/scripts/p8_continuous_test.py --evaluate --unseal --final final_20ep
.\.venv\Scripts\python.exe pipeline/scripts/p10_render_csv_demo.py --final final_20ep --unseal
```

`--unseal`은 최종 평가 데이터를 사용할 때 지정한다. 데모 3의 보정 후 점수는 [평가 JSON](pipeline/results/eval_demo3_final_20ep_fix.json)의 `fix_isolated.macro_acc` 두 번째 값이다. 직접 촬영 점수는 [평가 JSON](pipeline/results/final_self_summary_final_20ep.json)의 `inside.acc`에서 확인한다.

## 데이터

| 용도 | 영상 수 | 관절 좌표 위치 |
|---|---:|---|
| 초기 학습 | 36 | `pipeline/data/keypoints_csv/train/` |
| 개발 중 확인 | 12 | `pipeline/data/keypoints_csv/demo1/` |
| 최종 학습에 추가 | 12 | `pipeline/data/keypoints_csv/demo2/` |
| 데모 3 최종 평가 | 12 | `pipeline/data/sealed/demo3/` |
| 직접 촬영 최종 평가 | 1 | `pipeline/data/sealed/self_test/` |

공개 영상의 출처와 사용 구간은 [영상 목록](videos/dataset.csv)에, 직접 촬영 영상의 정답 구간은 [정답 CSV](videos/self_test/self_continuous_20261211_01_labels.csv)에 있다. 최종 학습에는 초기 학습 영상과 데모 2에서 만든 1초 조각 914개를 사용했다. 클래스 번호는 [labels.json](pipeline/data/labels.json)에 있다.

## 교차검증과 재학습

```powershell
.\.venv\Scripts\python.exe pipeline/scripts/p3_train.py --cv --variant E --model r2_bn --data c3 --extra demo2_cv --folds 8 --cos --cv-seeds 0 1 2
.\.venv\Scripts\python.exe pipeline/scripts/p3_train.py --final --variant E --model r2_bn --data c3 --extra demo2_cv --cos --seeds 0 1 2
```

교차검증에서는 검증 묶음마다 동작별로 댄서 한 명씩을 빼고 평가한다. 두 번째 명령은 최종 체크포인트를 다시 생성한다.

## 최종 평가 결과

| 평가 | 정답률 | 계산 기준 |
|---|---:|---|
| 교차검증 | 96.0% | 검증 8묶음과 시드 3개의 클래스 평균 정답률 |
| 데모 3 | 98.2% | 예측 보정 후 여섯 동작의 정답률을 각각 구한 뒤 평균 |
| 직접 촬영 | 95.4% | 하나의 동작 구간에 들어간 1초 조각 65개 중 62개 정답 |
| 두 최종 평가 합계 | 97.4% | 데모 3과 직접 촬영의 전체 1초 조각 308개 중 300개 정답 |

[정답률 이미지](pipeline/results/accuracy.jpg) · [최종 평가 혼동행렬](pipeline/results/confusion_matrix_final_demo.jpg) · [1초 조각 집계 JSON](pipeline/results/final_test_window_results.json)

[실험 기록](pipeline/STEPS.md)은 중간 실험도 포함한다.

## 원본 영상과 스켈레톤을 함께 보여 주는 시연

`p9`는 원본 화면을 포함한다. 데모 3 원본 클립을 `videos/demo3/<관절 CSV와 같은 파일 이름>.mp4`에, 직접 촬영 원본을 `videos/self_test/_raw/self_continuous_20261211_01.mp4`에 둔 뒤 실행한다.

```powershell
.\.venv\Scripts\python.exe pipeline/scripts/p9_final_demo_video.py --final final_20ep --unseal
```
