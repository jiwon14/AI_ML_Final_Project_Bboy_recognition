# 비보잉 동작 분류

MediaPipe Pose의 관절 좌표로 탑록, 풋워크, 윈드밀, 플레어, 헤드스핀, 프리즈를 구분한다. 관절 좌표는 30fps로 맞추고 1초씩, 0.5초 간격으로 잘라 모델에 넣는다.

## 데이터

| 용도 | 영상 수 | 관절 좌표 |
|---|---:|---|
| 초기 학습 | 36 | `pipeline/data/keypoints_csv/train/` |
| 개발 중 확인 | 12 | `pipeline/data/keypoints_csv/demo1/` |
| 최종 학습에 추가 | 12 | `pipeline/data/keypoints_csv/demo2/` |
| 데모 3 최종 평가 | 12 | `pipeline/data/sealed/demo3/` |
| 직접 촬영 최종 평가 | 1 | `pipeline/data/sealed/self_test/` |

원본 영상은 포함하지 않는다. 공개 영상의 출처와 사용 구간은 [영상 목록](videos/dataset.csv)에, 직접 촬영 영상의 정답 구간은 [정답 CSV](videos/self_test/self_continuous_20261211_01_labels.csv)에 있다. 최종 학습에는 초기 학습 영상과 데모 2에서 만든 1초 조각 914개를 사용했다. 클래스 번호는 [labels.json](pipeline/data/labels.json)에 있다.

## 실행

Python 3.9 환경에서 저장소 루트를 기준으로 실행한다. 관절 좌표 CSV가 있으므로 p2부터 실행한다. p4와 p8은 저장소에 있는 최종 체크포인트 3개로 평가한다.

```bash
python -m pip install -r requirements.txt
python pipeline/scripts/p2_create_dataset.py --no-airchair --out c3
python pipeline/scripts/p4_predict.py --final final_20ep --split demo1
python pipeline/scripts/p4_predict.py --final final_20ep --split demo3 --unseal --fix-isolated
python pipeline/scripts/p8_continuous_test.py --evaluate --unseal --final final_20ep
```

`--unseal`은 데모 3과 직접 촬영 데이터에 대한 최종 평가를 실행하는 옵션이다.

### 교차검증과 재학습

```bash
python pipeline/scripts/p3_train.py --cv --variant E --model r2_bn --data c3 --extra demo2_cv --folds 8 --cos --cv-seeds 0 1 2
python pipeline/scripts/p3_train.py --final --variant E --model r2_bn --data c3 --extra demo2_cv --cos --seeds 0 1 2
```

교차검증에서는 검증 묶음마다 동작별로 댄서 한 명씩을 빼고 평가한다. 두 번째 명령은 최종 체크포인트를 다시 생성한다.

### 최종 평가 결과

보고서와 같은 1초 조각을 기준으로 평가했다. 데모 3과 직접 촬영은 예측 보정 후 결과다.

| 평가 | 정답률 | 계산 기준 |
|---|---:|---|
| 교차검증 | 96.0% | 8묶음과 3시드에서 계산한 클래스 평균 정답률을 평균 |
| 데모 3 | 98.2% | 여섯 동작의 정답률을 각각 구한 뒤 평균 |
| 직접 촬영 | 95.4% | 하나의 동작 구간에 들어간 조각 65개 중 62개 정답 |
| 두 최종 평가 합계 | 97.4% | 데모 3과 직접 촬영의 전체 조각 308개 중 300개 정답 |

[정답률 이미지](pipeline/results/accuracy.jpg) · [최종 평가 혼동행렬](pipeline/results/confusion_matrix_final_demo.jpg) · [1초 조각 집계 JSON](pipeline/results/final_test_window_results.json)

[실험 기록](pipeline/STEPS.md)은 중간 실험도 포함한다.

### 원본 영상이 있는 경우

관절을 새로 추출하거나 원본 화면이 들어간 시연을 만들 때는 원본 영상이 필요하다. 렌더링은 FFmpeg와 코드에 지정된 한글 글꼴을 사용한다. 공개 영상은 `videos/<split>/<동작>/<clip>.mp4`에 둔다.

```bash
python pipeline/scripts/p9_final_demo_video.py --final final_20ep --unseal
```
