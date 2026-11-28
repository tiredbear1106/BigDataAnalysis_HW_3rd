# Titanic 생존 예측: 특성 공학 파이프라인 비교

## 실행 방법
1. Kaggle "Titanic - Machine Learning from Disaster"의 `train.csv`를 `data/train.csv`에 둡니다.
2. `pip install -r requirements.txt`
3. `python titanic_pipeline.py`

결과는 `outputs/figures`, `outputs/tables`에 저장됩니다. 난수 시드는 42입니다.

## 데이터
[Kaggle Titanic](https://www.kaggle.com/competitions/titanic/data)에서 `train.csv`를 내려받습니다. 데이터는 저장소에 포함하지 않았습니다.

## Google Colab에서 실행
새 노트북에서 아래 코드를 실행합니다. 파일 선택 창에서는 `train.csv`를 선택합니다.

```python
!git clone https://github.com/tiredbear1106/BigDataAnalysis_HW_3rd.git
%cd BigDataAnalysis_HW_3rd
!pip install -q -r requirements.txt

from google.colab import files
uploaded = files.upload()

!mkdir -p data
!mv train.csv data/train.csv
!python titanic_pipeline.py
```

## 실험 원칙
- 전처리와 변수 선택은 모두 Pipeline 안에서 학습 데이터로만 fit 합니다(데이터 누수 방지).
- 설정 비교와 선택은 5-fold 교차검증 점수를 기준으로 하고, test 점수는 확인용입니다.
- Base는 전처리가 없으므로 결측 없는 원본 수치형 4개(Pclass, SibSp, Parch, Fare)만 사용합니다.
- 범주형 결측치는 모든 실험에서 최빈값으로 채웁니다.
