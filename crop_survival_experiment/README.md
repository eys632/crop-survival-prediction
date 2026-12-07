# 작물 상태 예측 실험

논문 **「스마트 농업의 작물 생존 예측을 위한 인공지능 분석」**에서 보고한 모델과 주요 설정을 참고하여, 같은 원자료를 검증 가능한 절차로 다시 분석합니다. 논문과 동일한 점수를 재현했다고 주장하는 코드는 아닙니다.

## 먼저 확인할 내용

- `train.csv`: 88,858행, 10열. 정답 `Crop_Damage`가 있습니다.
- `test.csv`: 59,310행, 9열. 정답이 없어 정확도를 계산할 수 없습니다.
- 원자료의 목표값은 **0=생존, 1=기타 원인 손상, 2=농약 손상**입니다. 1과 2는 손상 정도의 순서가 아닙니다.
- `Number_Weeks_Used`는 train에서 9,000개, 공개 test에서 5,893개가 결측입니다.
- train의 클래스 수는 0번 74,238개, 1번 12,307개, 2번 2,313개입니다. 전부 0번으로 예측해도 전체 기준 정확도는 약 83.55%입니다.
- 입력은 식별자 `ID`와 정답을 뺀 8개 변수입니다.

## 실행 순서

Python 3.12를 권장합니다. 압축을 푼 폴더에서 실행하세요.

```bash
python -m pip install -r requirements.txt
python experiment.py --data-dir data --output-dir results --include-rnn
```

위 명령은 기준모델과 논문의 다섯 모델을 실행합니다. LSTM과 GRU는 각각 50 epoch를 실행합니다. 설치한 환경과 CPU/GPU에 따라 시간이 달라집니다.

먼저 트리 모델 세 개만 실행하려면 다음 명령을 사용합니다.

```bash
python experiment.py --data-dir data --output-dir results_trees
```

단계별 설명을 읽으며 실행하려면 `crop_survival_experiment.ipynb`를 사용하세요. 같은 폴더의 `data` 안에 CSV 두 개가 있으면 됩니다. 노트북에는 실험에 필요한 함수가 포함되어 있어 `experiment.py`를 import하지 않습니다.

## 이번 실험의 설계

| 항목 | 설정 | 이유 |
|---|---|---|
| 주 분석 | 원래의 3개 클래스 유지 | 손상 원인 정보를 임의로 없애지 않음 |
| 데이터 분할 | train 내부 60% 학습, 20% 검증, 20% 최종평가; seed=42 | 공개 test에는 정답이 없음 |
| 클래스 비율 | 두 번의 분할에서 `stratify=y` | 소수 클래스도 각 분할에 유지 |
| 수치형 결측 | 학습 부분의 중앙값 | 결측 때문에 약 10%를 삭제하지 않음 |
| 수치형 표준화 | 학습 부분의 평균·표준편차 | 검증·평가 정보가 전처리 학습에 섞이지 않음 |
| 범주형 처리 | 최빈값 대체 후 원핫인코딩 | 범주 번호를 연속적인 수치로 취급하지 않음 |
| ID | 입력에서 제외, 결과 행 대응에 사용 | 식별자 자체를 원인 변수로 해석하지 않음 |
| 모델 선택 | 검증 데이터의 macro-F1 | 소수 손상 클래스도 동등하게 고려 |
| 최종평가 | 모델 및 선택 규칙 확정 후 holdout에서 한 번 비교 | 최종평가 결과로 다시 튜닝하지 않음 |
| 추가 평가 | weighted-F1, balanced accuracy, 클래스별 recall/F1, ROC-AUC | 정확도 하나로 손상 탐지 실패를 숨기지 않음 |

숫자 변수 네 개는 `Estimated_Insects_Count`, `Number_Doses_Week`, `Number_Weeks_Used`, `Number_Weeks_Quit`입니다. 범주 변수 네 개는 `Crop_Type`, `Soil_Type`, `Pesticide_Use_Category`, `Season`입니다. 원핫인코딩 후 실제 입력 특성은 14개입니다. 트리 모델에 표준화가 필수인 것은 아니지만, 모든 모델에 공통 입력을 주고 논문에서 언급한 표준화를 반영하기 위해 적용했습니다.

## 논문에서 가져온 설정과 보완한 설정

| 모델 | 논문 표 2에 있는 설정 | 이번 구현에서 명시한 추가 조건 |
|---|---|---|
| Random Forest | 트리 100개, 최대 깊이 10 | seed=42, CPU thread 수 지정 |
| XGBoost | 100회, 학습률 0.1, 최대 깊이 6 | 3클래스 확률 출력, hist 방식, seed=42 |
| LightGBM | 100회, 학습률 0.1, 최대 깊이 6 | num_leaves=31, 3클래스, seed=42 |
| LSTM | dropout 0.3, Adam, 학습률 0.001, 50 epoch, batch 64 | 순환층 1개, units=32, Dense softmax 출력 |
| GRU | dropout 0.3, Adam, 학습률 0.001, 50 epoch, batch 64 | 순환층 1개, units=32, Dense softmax 출력 |

논문에는 분할 비율과 난수, 결측치 대체 방법, 하이퍼파라미터 탐색 범위, 순환 신경망의 상세 구조가 충분히 제시되지 않습니다. 논문은 목표값을 0/1로 설명하지만 원자료에는 2도 있습니다. 2를 1에 합쳤는지, 그대로 3분류했는지, 제거했는지는 원 코드 없이 확정할 수 없습니다. 위 추가 조건들은 그 빈칸을 채우기 위한 **이번 실험의 가정**입니다. 논문 표의 점수와 이번 점수는 같은 검증 조건의 비교가 아닙니다.

`--target-mode binary`를 사용하면 1과 2를 모두 손상(1)으로 합친 **별도의 이진분류 실험**이 됩니다. 기본값은 `threeclass`입니다. 이진분류 결과를 원래의 3분류 점수와 직접 비교하지 마세요.

```bash
python experiment.py --data-dir data --output-dir results_binary --target-mode binary
```

## LSTM과 GRU의 해석

이 CSV에는 개체별 시간 순서와 시점 열이 없습니다. 다른 농장/표본의 연속 행을 이어 붙여 시간창을 만들지 않습니다. 입력은 `(표본 수, 1개 시점, 14개 특성)`으로 설정합니다. 따라서 이 모델들은 표 형식 데이터에 순환층을 적용한 비교일 뿐, 시간적 의존성을 학습한 시계열 모델이라는 주장의 근거가 되지 않습니다. 실제 시계열 예측에는 농장·개체 식별자, 관측 시점, 반복 관측이 필요합니다.

## SHAP 추가 실습

기타 원인 손상(1번)에 대한 LightGBM 설명을 검증 표본 300개로 생성하는 코드를 포함했습니다.

```bash
python -m pip install -r requirements_shap.txt
python shap_analysis.py --data-dir data --class-id 1
```

`--class-id 0`은 생존, `--class-id 2`는 농약 손상에 대한 설명입니다. 결과의 양수 SHAP은 **선택한 클래스의 모델 원점수**를 높이는 방향입니다. 모든 그림을 생존 확률에 대한 설명으로 읽으면 안 됩니다. 원핫인코딩 열을 따로 표시하며, 논문의 SHAP 그림과 동일한 설정을 복제한 결과가 아닙니다.

## 점수를 읽는 방법

- Accuracy: 전체에서 맞힌 비율입니다. 다수 클래스에 크게 영향을 받습니다.
- Macro-F1: 각 클래스 F1을 동일 비중으로 평균합니다. 이번 모델 선택 기준입니다.
- Weighted-F1: 각 클래스의 표본 수를 반영한 F1 평균입니다. 논문 수치와 대응시킬 때도 논문의 평균 방식이 불명확하다는 점을 남겨야 합니다.
- Balanced accuracy: 클래스별 재현율의 평균입니다.
- ROC-AUC: 최종 예측 번호가 아니라 **클래스별 예측확률**로 계산합니다. 3분류는 OvR-macro와 OvO-macro를 구분합니다. AUC가 높아도 argmax로 정한 손상 클래스의 재현율이 낮을 수 있습니다.

단일 라벨 분류에서 weighted recall은 정확도와 같아질 수 있습니다. 두 수치가 같다는 것만으로 지표 계산이 틀렸다고 판단하지 않습니다.

## 남겨야 할 한계

- 같은 입력값 조합의 반복이 있지만 표본 ID는 고유합니다. 범주화·반올림된 독립 관측일 수도 있어 임의로 중복 행을 삭제하지 않습니다. 반복 수와 라벨 충돌을 데이터 점검 결과로 남깁니다.
- 실제 농장 구분과 시점을 알 수 없어 이번 무작위 분할 결과가 새 농장이나 미래 계절의 성능을 보장하지 않습니다. 해당 정보가 생기면 농장 단위 또는 시간 순서 분할이 필요합니다.
- 50 epoch의 마지막 가중치를 사용합니다. 조기 종료나 탐색을 추가한다면 검증 데이터만 사용하고 최종평가에는 손대지 않아야 합니다.
- 소수 클래스 가중치나 재표본추출은 기본 실험에 적용하지 않았습니다. 이후 개선 실험에서 같은 분할과 평가 규칙을 유지하여 비교할 수 있습니다.
- SHAP은 모델이 입력 정보를 사용하는 방식에 대한 설명입니다. 농약을 바꾸면 생존율이 바뀐다는 인과효과나 최적 농약 투여량을 증명하지 않습니다.

## 출처

- 논문: 노미진, 「스마트 농업의 작물 생존 예측을 위한 인공지능 분석」, 스마트미디어저널, 14(3), 2025, pp.19-26. https://doi.org/10.30693/SMJ.2025.14.3.19
- 데이터: https://www.kaggle.com/datasets/sumeetsawant/av-jantahack-machine-learning-in-agriculture
- 데이터 사전 확인: https://www.analyticsvidhya.com/blog/2021/06/classification-of-crops-using-machine-learning/ (클래스 정의만 참고; 그 글의 전처리 순서를 그대로 따르지 않음)
- 전처리 누수 방지: https://scikit-learn.org/stable/common_pitfalls.html
- 다중분류 AUC: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html
- LSTM 입력 구조: https://www.tensorflow.org/api_docs/python/tf/keras/layers/LSTM

실제 실행 버전과 분할 ID, 가정은 결과의 metadata JSON에도 기록됩니다.

## 실제 실행 결과

3분류, seed=42, 60/20/20 분할, LSTM·GRU 각각 50 epoch로 실행했습니다. 검증 macro-F1로 선택된 모델은 **LightGBM**입니다. 아래는 선택 이후 확인한 최종평가 결과입니다.

| model | accuracy | f1_weighted | f1_macro | recall_class_1 | recall_class_2 |
| --- | --- | --- | --- | --- | --- |
| Dummy | 0.8355 | 0.7606 | 0.3035 | 0.0000 | 0.0000 |
| RandomForest | 0.8406 | 0.7857 | 0.3645 | 0.0853 | 0.0173 |
| XGBoost | 0.8453 | 0.8004 | 0.3860 | 0.1556 | 0.0000 |
| LightGBM | 0.8458 | 0.8019 | 0.3905 | 0.1625 | 0.0022 |
| LSTM | 0.8398 | 0.7743 | 0.3313 | 0.0431 | 0.0000 |
| GRU | 0.8399 | 0.7741 | 0.3309 | 0.0423 | 0.0000 |

LightGBM은 농약 손상 463개 중 1개만 해당 클래스로 맞혔습니다. 정확도 84.58%를 손상 탐지 능력이 충분하다는 뜻으로 해석하지 않습니다. 이 결과는 원문의 미공개 분할·라벨 처리와 동일한 평가 조건이 아닙니다.
