import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)


warnings.filterwarnings("ignore")

CSV_PATH = "v_all_sales_202604280954.csv"
RANDOM_STATE = 42


def create_onehot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def load_data(csv_path):
    df = pd.read_csv(csv_path, encoding="utf-8", low_memory=False)
    print("Размер исходного датасета:", df.shape)
    return df


def check_required_columns(df):
    required_columns = [
        "event_category",
        "ticket_provider",
        "event_name",
        "venue",
        "event_datetime",
        "sector",
        "row",
        "seat",
        "sales_channel",
        "sales_channel_extra",
        "api",
        "ticket_sold_at",
        "tariff",
        "face_value_total",
        "face_value_discount",
        "sale_amount",
        "service_fee_accrued",
        "percent",
        "commission",
        "payment_method",
        "promo_code",
        "barcode",
        "ticket_status",
        "ticket_qty",
        "refund_date"
    ]

    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(
            "В датасете не хватает столбцов:\n"
            + "\n".join(missing_columns)
        )


def prepare_types(df):
    df = df.copy()

    date_columns = [
        "event_datetime",
        "ticket_sold_at",
        "refund_date"
    ]

    for col in date_columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    numeric_columns = [
        "row",
        "seat",
        "ticket_qty",
        "face_value_total",
        "face_value_discount",
        "sale_amount",
        "service_fee_accrued",
        "percent",
        "commission"
    ]

    if "withholding_amount" in df.columns:
        numeric_columns.append("withholding_amount")

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def create_target_variable(df):
    status_lower = df["ticket_status"].astype(str).str.lower()

    refund_mask = (
        status_lower.str.contains("возвращ", na=False)
        | (df["ticket_qty"] < 0)
        | df["refund_date"].notna()
    )

    returned_barcodes = set(
        df.loc[refund_mask, "barcode"]
        .dropna()
        .astype(str)
    )

    sales_mask = (
        status_lower.str.contains("продано", na=False)
        & (df["ticket_qty"] > 0)
    )

    sales_df = df.loc[sales_mask].copy()

    sales_df["is_refunded"] = (
        sales_df["barcode"]
        .astype(str)
        .isin(returned_barcodes)
        .astype(int)
    )

    print("\nРазмер датасета продаж:", sales_df.shape)

    print("\nРаспределение целевой переменной:")
    print(sales_df["is_refunded"].value_counts())

    print("\nДоли классов:")
    print(sales_df["is_refunded"].value_counts(normalize=True))

    return sales_df


def create_features(sales_df):
    sales_df = sales_df.copy()

    sales_df["days_before_event"] = (
        sales_df["event_datetime"] - sales_df["ticket_sold_at"]
    ).dt.total_seconds() / 86400

    sales_df["event_month"] = sales_df["event_datetime"].dt.month
    sales_df["event_weekday"] = sales_df["event_datetime"].dt.weekday
    sales_df["event_hour"] = sales_df["event_datetime"].dt.hour

    sales_df["sale_month"] = sales_df["ticket_sold_at"].dt.month
    sales_df["sale_weekday"] = sales_df["ticket_sold_at"].dt.weekday
    sales_df["sale_hour"] = sales_df["ticket_sold_at"].dt.hour

    sales_df["has_promo_code"] = (
        sales_df["promo_code"].notna()
        & ~sales_df["promo_code"].astype(str).str.strip().isin(["", "-", "nan", "None"])
    ).astype(int)

    sales_df["has_discount"] = (
        sales_df["face_value_discount"].fillna(0) > 0
    ).astype(int)

    sales_df["sector_number"] = pd.to_numeric(
        sales_df["sector"].astype(str).str.extract(r"(\d+)")[0],
        errors="coerce"
    )

    return sales_df


def get_feature_lists():
    categorical_features = [
        "event_category",
        "ticket_provider",
        "event_name",
        "venue",
        "sector",
        "sales_channel",
        "sales_channel_extra",
        "api",
        "tariff",
        "payment_method"
    ]

    numeric_features = [
        "row",
        "seat",
        "face_value_total",
        "face_value_discount",
        "sale_amount",
        "service_fee_accrued",
        "percent",
        "commission",
        "days_before_event",
        "event_month",
        "event_weekday",
        "event_hour",
        "sale_month",
        "sale_weekday",
        "sale_hour",
        "has_promo_code",
        "has_discount",
        "sector_number"
    ]

    return categorical_features, numeric_features


def create_preprocessor_onehot(categorical_features, numeric_features):
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=False))
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", create_onehot_encoder())
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    return preprocessor


def create_preprocessor_ordinal(categorical_features, numeric_features):
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ordinal",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    return preprocessor


def get_models(categorical_features, numeric_features):
    models = {
        "Dummy majority": {
            "model": DummyClassifier(strategy="most_frequent"),
            "preprocessor": create_preprocessor_onehot(categorical_features, numeric_features)
        },

        "Logistic Regression": {
            "model": LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                solver="saga",
                random_state=RANDOM_STATE
            ),
            "preprocessor": create_preprocessor_onehot(categorical_features, numeric_features)
        },

        "Decision Tree": {
            "model": DecisionTreeClassifier(
                max_depth=10,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ),
            "preprocessor": create_preprocessor_onehot(categorical_features, numeric_features)
        },

        "Random Forest": {
            "model": RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ),
            "preprocessor": create_preprocessor_onehot(categorical_features, numeric_features)
        },

        "Extra Trees": {
            "model": ExtraTreesClassifier(
                n_estimators=200,
                max_depth=15,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ),
            "preprocessor": create_preprocessor_onehot(categorical_features, numeric_features)
        },

        "Hist Gradient Boosting": {
            "model": HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=31,
                random_state=RANDOM_STATE
            ),
            "preprocessor": create_preprocessor_ordinal(categorical_features, numeric_features)
        }
    }

    return models


def evaluate_model(model_name, pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)

    if hasattr(pipeline.named_steps["model"], "predict_proba"):
        y_proba = pipeline.predict_proba(X_test)[:, 1]
    else:
        y_proba = None

    accuracy = accuracy_score(y_test, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    if y_proba is not None:
        roc_auc = roc_auc_score(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)
    else:
        roc_auc = np.nan
        pr_auc = np.nan

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    result = {
        "model": model_name,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }

    return result, y_pred, y_proba, cm


def train_and_evaluate_models(models, X_train, X_test, y_train, y_test):
    results = []
    trained_models = {}
    predictions = {}

    for model_name, model_info in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", model_info["preprocessor"]),
                ("model", model_info["model"])
            ]
        )

        pipeline.fit(X_train, y_train)

        result, y_pred, y_proba, cm = evaluate_model(
            model_name,
            pipeline,
            X_test,
            y_test
        )

        results.append(result)
        trained_models[model_name] = pipeline

        predictions[model_name] = {
            "y_pred": y_pred,
            "y_proba": y_proba,
            "confusion_matrix": cm
        }

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="f1_score",
        ascending=False
    )

    return results_df, trained_models, predictions


def evaluate_with_threshold(y_true, y_proba, threshold):
    y_pred = (y_proba >= threshold).astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


def find_best_threshold(y_true, y_proba):
    thresholds = np.arange(0.01, 1.00, 0.01)

    threshold_results = []

    for threshold in thresholds:
        result = evaluate_with_threshold(
            y_true,
            y_proba,
            threshold
        )
        threshold_results.append(result)

    threshold_results_df = pd.DataFrame(threshold_results)

    threshold_results_df = threshold_results_df.sort_values(
        by="f1_score",
        ascending=False
    )

    return threshold_results_df


def tune_threshold_for_best_model(results_df, predictions, y_test):
    best_model_name = results_df.iloc[0]["model"]
    y_proba = predictions[best_model_name]["y_proba"]

    if y_proba is None:
        print("\nДля лучшей модели нет predict_proba, подбор порога невозможен.")
        return None, None, None

    threshold_results_df = find_best_threshold(
        y_test,
        y_proba
    )

    best_threshold_row = threshold_results_df.iloc[0]
    best_threshold = best_threshold_row["threshold"]

    y_pred_tuned = (y_proba >= best_threshold).astype(int)
    tuned_cm = confusion_matrix(y_test, y_pred_tuned)

    print("\nЛучшие пороги для модели:", best_model_name)
    print(threshold_results_df.head(10).to_string(index=False))

    print("\nЛучший порог по F1-score:", round(best_threshold, 2))
    print("F1-score:", round(best_threshold_row["f1_score"], 4))
    print("Precision:", round(best_threshold_row["precision"], 4))
    print("Recall:", round(best_threshold_row["recall"], 4))
    print("Balanced Accuracy:", round(best_threshold_row["balanced_accuracy"], 4))

    print("\nClassification report с подобранным порогом:")
    print(classification_report(y_test, y_pred_tuned, zero_division=0))

    print("Матрица ошибок с подобранным порогом:")
    print(tuned_cm)

    return best_threshold, y_pred_tuned, tuned_cm


def plot_metric_comparison(results_df, metric, title):
    plt.figure(figsize=(11, 5))
    plt.bar(results_df["model"], results_df[metric])
    plt.title(title)
    plt.xlabel("Модель")
    plt.ylabel(metric)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.show()


def plot_main_metrics(results_df):
    plot_metric_comparison(
        results_df,
        "f1_score",
        "Сравнение моделей по F1-score"
    )

    plot_metric_comparison(
        results_df,
        "recall",
        "Сравнение моделей по Recall"
    )

    plot_metric_comparison(
        results_df,
        "precision",
        "Сравнение моделей по Precision"
    )

    plot_metric_comparison(
        results_df,
        "roc_auc",
        "Сравнение моделей по ROC-AUC"
    )

    plot_metric_comparison(
        results_df,
        "pr_auc",
        "Сравнение моделей по PR-AUC"
    )


def plot_best_model_results(results_df, predictions, y_test):
    best_model_name = results_df.iloc[0]["model"]

    best_cm = predictions[best_model_name]["confusion_matrix"]
    best_y_proba = predictions[best_model_name]["y_proba"]

    print("\nЛучшая модель по F1-score при стандартном пороге 0.5:", best_model_name)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=best_cm,
        display_labels=["Не возврат", "Возврат"]
    )

    disp.plot()
    plt.title(f"Матрица ошибок: {best_model_name}, threshold = 0.5")
    plt.tight_layout()
    plt.show()

    if best_y_proba is not None:
        RocCurveDisplay.from_predictions(
            y_test,
            best_y_proba
        )
        plt.title(f"ROC-кривая: {best_model_name}")
        plt.tight_layout()
        plt.show()

        PrecisionRecallDisplay.from_predictions(
            y_test,
            best_y_proba
        )
        plt.title(f"Precision-Recall кривая: {best_model_name}")
        plt.tight_layout()
        plt.show()

    return best_model_name


def plot_tuned_threshold_confusion_matrix(tuned_cm, best_model_name, best_threshold):
    if tuned_cm is None:
        return

    disp = ConfusionMatrixDisplay(
        confusion_matrix=tuned_cm,
        display_labels=["Не возврат", "Возврат"]
    )

    disp.plot()
    plt.title(f"Матрица ошибок: {best_model_name}, threshold = {best_threshold:.2f}")
    plt.tight_layout()
    plt.show()


def print_best_model_report(best_model_name, predictions, y_test):
    y_pred = predictions[best_model_name]["y_pred"]

    print("\nClassification report для лучшей модели при стандартном пороге 0.5:")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("Матрица ошибок при стандартном пороге 0.5:")
    print(confusion_matrix(y_test, y_pred))


def print_short_summary(results_df, sales_df, best_threshold):
    best_by_f1 = results_df.sort_values(by="f1_score", ascending=False).iloc[0]
    best_by_roc_auc = results_df.sort_values(by="roc_auc", ascending=False).iloc[0]
    best_by_pr_auc = results_df.sort_values(by="pr_auc", ascending=False).iloc[0]

    total_sales = len(sales_df)
    total_refunds = int(sales_df["is_refunded"].sum())
    refund_share = sales_df["is_refunded"].mean() * 100

    print("\nКраткий вывод:")
    print(f"Всего продаж: {total_sales}")
    print(f"Возвратов: {total_refunds}")
    print(f"Доля возвратов: {refund_share:.2f}%")

    print(
        f"Лучшая модель по F1-score при пороге 0.5: {best_by_f1['model']} "
        f"(F1 = {best_by_f1['f1_score']:.4f})"
    )

    print(
        f"Лучшая модель по ROC-AUC: {best_by_roc_auc['model']} "
        f"(ROC-AUC = {best_by_roc_auc['roc_auc']:.4f})"
    )

    print(
        f"Лучшая модель по PR-AUC: {best_by_pr_auc['model']} "
        f"(PR-AUC = {best_by_pr_auc['pr_auc']:.4f})"
    )

    if best_threshold is not None:
        print(f"Для лучшей модели дополнительно подобран оптимальный порог: {best_threshold:.2f}")


def main():
    df = load_data(CSV_PATH)
    check_required_columns(df)

    df = prepare_types(df)

    sales_df = create_target_variable(df)
    sales_df = create_features(sales_df)

    categorical_features, numeric_features = get_feature_lists()

    X = sales_df[categorical_features + numeric_features].copy()
    y = sales_df["is_refunded"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    models = get_models(categorical_features, numeric_features)

    results_df, trained_models, predictions = train_and_evaluate_models(
        models,
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\nИтоговая таблица метрик при стандартном пороге 0.5:")
    print(results_df.to_string(index=False))

    best_model_name = plot_best_model_results(
        results_df,
        predictions,
        y_test
    )

    print_best_model_report(
        best_model_name,
        predictions,
        y_test
    )

    best_threshold, y_pred_tuned, tuned_cm = tune_threshold_for_best_model(
        results_df,
        predictions,
        y_test
    )

    plot_tuned_threshold_confusion_matrix(
        tuned_cm,
        best_model_name,
        best_threshold
    )

    plot_main_metrics(results_df)

    print_short_summary(
        results_df,
        sales_df,
        best_threshold
    )


if __name__ == "__main__":
    main()
