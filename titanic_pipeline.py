# -*- coding: utf-8 -*-
"""
Titanic 생존 예측: 특성 공학(Feature Engineering) 파이프라인 비교 실험

실행 방법
    1) Kaggle에서 받은 train.csv를 data/train.csv 에 둔다.
    2) python titanic_pipeline.py
    3) 결과는 outputs/figures (그림), outputs/tables (표)에 저장된다.

'# %%' 는 VS Code 등에서 셀 단위로 실행하기 위한 구분선이다.
"""
# %% 0. 라이브러리와 설정
import argparse
from pathlib import Path

import matplotlib

import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, OrdinalEncoder,
                                   RobustScaler, StandardScaler)

# 선택 라이브러리: 설치되어 있지 않으면 해당 부분만 건너뛴다.
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None
try:
    import shap
except ImportError:
    shap = None

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/train.csv")
parser.add_argument("--out", default="outputs")
args, _ = parser.parse_known_args()

matplotlib.use("Agg")  # 창을 띄우지 않고 파일로 저장
import matplotlib.pyplot as plt

SEED = 42
N_SELECT = 8  # 변수 선택에서 남길 변수 개수
TARGET = "Survived"
FIG_DIR = Path(args.out) / "figures"
TAB_DIR = Path(args.out) / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_table(table, name, index=False):
    table.to_csv(TAB_DIR / f"{name}.csv", index=index, encoding="utf-8-sig")
    print(f"\n===== {name} =====")
    print(table.to_string(index=index))


# %% STEP 01. 데이터 준비
if not Path(args.data).exists():
    raise SystemExit(f"데이터 파일이 없습니다: {args.data}\n"
                     "Kaggle Titanic의 train.csv를 내려받아 위 경로에 두세요.")
df = pd.read_csv(args.data)
print("데이터 shape:", df.shape)
print(df.head())

descriptions = {
    "PassengerId": "승객 번호(식별자)", "Survived": "생존 여부(0=사망, 1=생존), 타겟",
    "Pclass": "객실 등급(1, 2, 3)", "Name": "이름", "Sex": "성별", "Age": "나이",
    "SibSp": "함께 탄 형제자매/배우자 수", "Parch": "함께 탄 부모/자녀 수",
    "Ticket": "티켓 번호", "Fare": "요금", "Cabin": "객실 번호",
    "Embarked": "탑승 항구(C, Q, S)",
}
column_table = pd.DataFrame({
    "컬럼": df.columns,
    "설명": [descriptions.get(c, "") for c in df.columns],
    "자료형": [str(t) for t in df.dtypes],
    "고유값 수": [df[c].nunique() for c in df.columns],
    "결측치 수": df.isna().sum().values,
})
save_table(column_table, "01_columns")

# %% STEP 02. 탐색적 데이터 분석 (EDA)
# (1) 결측치 비율
missing = (df.isna().mean() * 100).sort_values(ascending=False).round(2)
missing_table = missing[missing > 0].rename_axis("컬럼").reset_index(name="결측 비율(%)")
save_table(missing_table, "02_missing")
plt.figure(figsize=(7, 4))
sns.barplot(data=missing_table, x="컬럼", y="결측 비율(%)")
plt.xlabel("Column")
plt.ylabel("Missing (%)")
plt.title("Missing value ratio")
save_fig("01_missing_barplot")

# (2) 타겟 분포
target_table = df[TARGET].value_counts().rename_axis(TARGET).reset_index(name="인원")
target_table["비율(%)"] = (target_table["인원"] / len(df) * 100).round(2)
save_table(target_table, "03_target")
plt.figure(figsize=(5, 4))
sns.countplot(data=df, x=TARGET)
plt.title("Target distribution")
save_fig("02_target_countplot")

# (3) 수치형 변수 분포: Histogram, Boxplot
num_eda = ["Age", "Fare", "SibSp", "Parch"]
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, col in zip(axes.ravel(), num_eda):
    sns.histplot(data=df, x=col, hue=TARGET, bins=30, multiple="stack", ax=ax)
    ax.set_title(f"Histogram of {col}")
save_fig("03_histogram")

fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, col in zip(axes, num_eda):
    sns.boxplot(data=df, y=col, x=TARGET, ax=ax)
    ax.set_title(f"Boxplot of {col}")
save_fig("04_boxplot")

# (4) 이상치 탐색: IQR 방식
rows = []
for col in num_eda:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((df[col] < low) | (df[col] > high)).sum())
    rows.append({"변수": col, "하한": round(low, 2), "상한": round(high, 2),
                 "이상치 수": n_out,
                 "비율(%)": round(n_out / df[col].notna().sum() * 100, 2)})
save_table(pd.DataFrame(rows), "04_outliers_iqr")
save_table(df.describe().T.round(2).rename_axis("변수").reset_index(), "05_describe")

# (5) 범주형 변수와 생존율
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, col in zip(axes, ["Sex", "Pclass", "Embarked"]):
    sns.barplot(data=df, x=col, y=TARGET, errorbar=None, ax=ax)
    ax.set_title(f"Survival rate by {col}")
    ax.set_ylim(0, 1)
    save_table(df.groupby(col)[TARGET].agg(["count", "mean"]).round(3).reset_index(),
               f"06_survival_by_{col}")
save_fig("05_survival_barplot")

# (6) 상관관계: Heatmap
corr = df.drop(columns="PassengerId").select_dtypes("number").corr()
plt.figure(figsize=(7, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation heatmap (numeric columns)")
save_fig("06_corr_heatmap")


# %% STEP 03-4. 파생 변수 생성
def add_features(data):
    """한 행의 값만 사용해 파생 변수를 만든다(다른 행의 통계를 쓰지 않아 데이터 누수가 없다)."""
    d = data.copy()
    d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
    d["IsAlone"] = (d["FamilySize"] == 1).astype(int)
    d["FarePerPerson"] = d["Fare"] / d["FamilySize"]
    d["HasCabin"] = d["Cabin"].notna().astype(int)
    title = d["Name"].str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
    title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    d["Title"] = title.where(title.isin(["Mr", "Mrs", "Miss", "Master"]), "Rare")
    age_group = pd.cut(d["Age"], bins=[0, 12, 18, 35, 60, np.inf],
                       labels=["Child", "Teen", "Young", "Adult", "Senior"])
    d["AgeGroup"] = age_group.astype(object).where(d["Age"].notna(), "Unknown")
    return d


RAW_NUM = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
RAW_CAT = ["Sex", "Embarked"]
NEW_NUM = ["FamilySize", "IsAlone", "FarePerPerson", "HasCabin"]
NEW_CAT = ["Title", "AgeGroup"]
ALL_NUM, ALL_CAT = RAW_NUM + NEW_NUM, RAW_CAT + NEW_CAT
# Base: 어떤 전처리도 하지 않으므로, 결측이 없는 원본 수치형 변수만 사용할 수 있다.
BASE_COLS = ["Pclass", "SibSp", "Parch", "Fare"]

data = add_features(df)
for col in ALL_CAT:
    # 문자열 결측치를 np.nan으로 통일 (pandas 버전에 상관없이 동작하도록)
    data[col] = data[col].astype(object).where(data[col].notna(), np.nan)
X = data[ALL_NUM + ALL_CAT]
y = data[TARGET]

# 테스트 데이터는 마지막 평가에만 사용한다.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
print("\ntrain:", X_train.shape, " test:", X_test.shape)


# %% 파이프라인 구성 함수
def make_encoder(kind):
    if kind == "onehot":
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    # 입력 변수(X)의 Label Encoding에는 OrdinalEncoder를 쓴다.
    # (sklearn의 LabelEncoder는 타겟(y)용이다.)
    return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)


SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler,
           "robust": RobustScaler, "none": None}


def make_pipeline(model, impute, encode, scale, select, num_cols, cat_cols,
                  n_select=N_SELECT):
    num_steps = [("imputer", SimpleImputer(strategy=impute))]
    if SCALERS[scale] is not None:
        num_steps.append(("scaler", SCALERS[scale]()))
    # 범주형은 평균/중앙값을 구할 수 없으므로 항상 최빈값으로 채운다.
    cat_steps = [("imputer", SimpleImputer(strategy="most_frequent")),
                 ("encoder", make_encoder(encode))]
    # Label Encoding 결과도 숫자이므로 같은 스케일러를 적용한다.
    if encode == "label" and SCALERS[scale] is not None:
        cat_steps.append(("scaler", SCALERS[scale]()))
    prep = ColumnTransformer([("num", Pipeline(num_steps), num_cols),
                              ("cat", Pipeline(cat_steps), cat_cols)])
    steps = [("prep", prep)]
    if select:
        selector = SelectFromModel(
            RandomForestClassifier(n_estimators=300, random_state=SEED),
            max_features=n_select, threshold=-np.inf)  # 중요도 상위 N개
        steps.append(("select", selector))
    steps.append(("model", clone(model)))
    return Pipeline(steps)


def make_base_pipeline(model):
    return Pipeline([("model", clone(model))])


models = {
    "LogisticRegression": LogisticRegression(max_iter=5000, random_state=SEED),
    "RandomForest": RandomForestClassifier(n_estimators=300, random_state=SEED),
}
if XGBClassifier is not None:
    models["XGBoost"] = XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        eval_metric="logloss", random_state=SEED)
if LGBMClassifier is not None:
    models["LightGBM"] = LGBMClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        random_state=SEED, verbose=-1)
print("비교 모델:", list(models))


def evaluate(pipe, cols):
    """train 5-fold 교차검증 + test 평가"""
    scores = cross_validate(pipe, X_train[cols], y_train, cv=cv,
                            scoring=["accuracy", "f1", "roc_auc"],
                            return_train_score=True)
    pipe.fit(X_train[cols], y_train)
    pred = pipe.predict(X_test[cols])
    proba = pipe.predict_proba(X_test[cols])[:, 1]
    result = {
        "CV Acc": scores["test_accuracy"].mean(),
        "CV Acc std": scores["test_accuracy"].std(),
        "CV F1": scores["test_f1"].mean(),
        "CV AUC": scores["test_roc_auc"].mean(),
        # 과적합 정도: 학습 점수 - 검증 점수 (클수록 과적합)
        "과적합 Gap": (scores["train_accuracy"] - scores["test_accuracy"]).mean(),
        "Test Acc": accuracy_score(y_test, pred),
        "Test Precision": precision_score(y_test, pred, zero_division=0),
        "Test Recall": recall_score(y_test, pred),
        "Test F1": f1_score(y_test, pred),
        "Test AUC": roc_auc_score(y_test, proba),
    }
    return {k: round(float(v), 4) for k, v in result.items()}


# %% STEP 05 + 필수 실험 비교표 (Base, Exp-1 ~ Exp-3)
EXPERIMENTS = {
    "Base": None,
    "Exp-1": dict(impute="mean", encode="onehot", scale="standard", select=False),
    "Exp-2": dict(impute="median", encode="label", scale="minmax", select=True),
    "Exp-3": dict(impute="most_frequent", encode="onehot", scale="robust", select=True),
}
results = []
for exp_name, cfg in EXPERIMENTS.items():
    for model_name, model in models.items():
        if cfg is None:
            pipe, cols = make_base_pipeline(model), BASE_COLS
        else:
            pipe = make_pipeline(model, num_cols=ALL_NUM, cat_cols=ALL_CAT, **cfg)
            cols = ALL_NUM + ALL_CAT
        results.append({"실험": exp_name, "모델": model_name, **evaluate(pipe, cols)})
results = pd.DataFrame(results)
save_table(results, "07_main_experiments")

plt.figure(figsize=(9, 4))
sns.barplot(data=results, x="실험", y="CV Acc", hue="모델")
plt.xlabel("Experiment")
plt.ylim(0.5, 0.9)
plt.title("5-fold CV accuracy by experiment")
plt.legend(title="Model", loc="lower right")
save_fig("07_experiment_comparison")

# %% STEP 03-1 ~ 03-3. 한 번에 한 요소만 바꾸는 통제 실험
DEFAULT = dict(impute="median", encode="onehot", scale="standard", select=False)
FACTORS = {
    "impute": ["mean", "median", "most_frequent"],
    "encode": ["onehot", "label"],
    "scale": ["none", "standard", "minmax", "robust"],
}
rows = []
for factor, options in FACTORS.items():
    for option in options:
        cfg = {**DEFAULT, factor: option}
        for model_name, model in models.items():
            pipe = make_pipeline(model, num_cols=ALL_NUM, cat_cols=ALL_CAT, **cfg)
            rows.append({"비교 요소": factor, "방법": option, "모델": model_name,
                         **evaluate(pipe, ALL_NUM + ALL_CAT)})
save_table(pd.DataFrame(rows), "08_one_factor")

# %% 파생 변수의 효과: 같은 전처리에서 파생 변수만 넣고 빼기
rows = []
for label, num_cols, cat_cols in [("원본 변수만", RAW_NUM, RAW_CAT),
                                  ("원본 + 파생 변수", ALL_NUM, ALL_CAT)]:
    for model_name, model in models.items():
        pipe = make_pipeline(model, num_cols=num_cols, cat_cols=cat_cols, **DEFAULT)
        rows.append({"변수 구성": label, "모델": model_name,
                     **evaluate(pipe, num_cols + cat_cols)})
save_table(pd.DataFrame(rows), "09_feature_engineering_effect")

# %% STEP 04. 변수 선택: 제거 전/후 비교
rows = []
for exp_name in ["Exp-1", "Exp-2", "Exp-3"]:
    for select in [False, True]:
        cfg = {**EXPERIMENTS[exp_name], "select": select}
        for model_name, model in models.items():
            pipe = make_pipeline(model, num_cols=ALL_NUM, cat_cols=ALL_CAT, **cfg)
            rows.append({"전처리": exp_name,
                         "변수 선택": f"후(상위 {N_SELECT}개)" if select else "전(전체)",
                         "모델": model_name, **evaluate(pipe, ALL_NUM + ALL_CAT)})
save_table(pd.DataFrame(rows), "10_selection_before_after")

# 어떤 변수가 선택되었는지 확인 (train 데이터로만 계산)
for exp_name in ["Exp-2", "Exp-3"]:
    pipe = make_pipeline(models["LogisticRegression"], num_cols=ALL_NUM,
                         cat_cols=ALL_CAT, **EXPERIMENTS[exp_name])
    pipe.fit(X_train, y_train)
    names = pipe.named_steps["prep"].get_feature_names_out()
    selector = pipe.named_steps["select"]
    importance = pd.DataFrame({
        "변수": [n.split("__", 1)[1] for n in names],
        "중요도": selector.estimator_.feature_importances_.round(4),
        "선택": selector.get_support(),
    }).sort_values("중요도", ascending=False)
    save_table(importance, f"11_rf_importance_{exp_name}")
    plt.figure(figsize=(8, max(4, len(importance) * 0.3)))
    sns.barplot(data=importance, y="변수", x="중요도", hue="선택", dodge=False)
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.legend(title="Selected")
    plt.title(f"Random Forest feature importance ({exp_name})")
    save_fig(f"08_rf_importance_{exp_name}")

# %% 가산점 1. GridSearchCV (Pipeline 전체를 탐색)
grids = {
    "LogisticRegression": {"model__C": [0.01, 0.1, 1, 10, 100]},
    "RandomForest": {"model__max_depth": [3, 5, 7, None],
                     "model__min_samples_leaf": [1, 3, 5]},
}
searches, rows = {}, []
for model_name, grid in grids.items():
    pipe = make_pipeline(models[model_name], num_cols=ALL_NUM, cat_cols=ALL_CAT,
                         **DEFAULT)
    grid = {**grid,
            "prep__num__imputer__strategy": ["mean", "median", "most_frequent"]}
    search = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy", n_jobs=-1)
    search.fit(X_train, y_train)
    searches[model_name] = search
    tuned = evaluate(clone(search.best_estimator_), ALL_NUM + ALL_CAT)
    rows.append({"모델": model_name, "최적 파라미터": str(search.best_params_), **tuned})
save_table(pd.DataFrame(rows), "12_gridsearch")
print("\n주의: GridSearchCV로 고른 설정의 CV 점수는 약간 낙관적으로 나온다.")

# %% 가산점 2. 설명 가능성: 최종 모델 선택은 CV 점수 기준 (test 점수로 고르지 않는다)
best_name = max(searches, key=lambda k: searches[k].best_score_)
best_model = searches[best_name].best_estimator_
print("\n최종 모델:", best_name, searches[best_name].best_params_)

# Permutation Importance: 변수 하나를 섞었을 때 test 정확도가 얼마나 떨어지는가
perm = permutation_importance(best_model, X_test, y_test, n_repeats=30,
                              random_state=SEED, scoring="accuracy")
perm_table = pd.DataFrame({"변수": X_test.columns,
                           "중요도 평균": perm.importances_mean.round(4),
                           "표준편차": perm.importances_std.round(4)}
                          ).sort_values("중요도 평균", ascending=False)
save_table(perm_table, "13_permutation_importance")
plt.figure(figsize=(8, 5))
plt.barh(perm_table["변수"][::-1], perm_table["중요도 평균"][::-1],
         xerr=perm_table["표준편차"][::-1])
plt.xlabel("Drop in test accuracy")
plt.title(f"Permutation importance ({best_name})")
save_fig("09_permutation_importance")

if shap is None:
    print("shap 미설치: SHAP 분석을 건너뜁니다. (pip install shap)")
else:
    prep = best_model.named_steps["prep"]
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    train_t = pd.DataFrame(prep.transform(X_train), columns=names)
    test_t = pd.DataFrame(prep.transform(X_test), columns=names)
    final_estimator = best_model.named_steps["model"]
    if best_name == "LogisticRegression":
        explanation = shap.LinearExplainer(final_estimator, train_t)(test_t)
    else:
        explanation = shap.TreeExplainer(final_estimator)(test_t)
        if explanation.values.ndim == 3:  # (샘플, 변수, 클래스) -> 생존(1)만 사용
            explanation = explanation[:, :, 1]
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    save_fig("10_shap_summary")

print(f"\n완료. 결과 폴더: {Path(args.out).resolve()}")
