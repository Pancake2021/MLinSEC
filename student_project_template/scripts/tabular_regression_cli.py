#!/usr/bin/env python3
import os
import json
import uuid
import time
import logging
import base64
from pathlib import Path
from typing import Optional, List, Dict

import joblib
import numpy as np
import pandas as pd
import typer

from sklearn.model_selection import train_test_split, cross_validate, GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# ВАЖНО: для сохранения графиков в консольном режиме используем бэкенд Agg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

app = typer.Typer(help="CLI для табличной регрессии (sklearn) — упрощённый проект без бэкенда/фронтенда")

DATA_CSV = Path("/app/data/california_housing.csv")
ARTIFACT_DIR = Path("/app/artifacts")
LOG_DIR = Path("/app/logs")
RANDOM_STATE = 42


def setup_logging(run_name: str) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{run_name}.log"
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
        handlers=[
            logging.FileHandler(log_path, mode='w', encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.info("Логи пишутся в %s", log_path)
    return log_path


def ensure_dirs():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def save_json(data: dict, path: Path):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def evaluate(y_true, y_pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": rmse(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
    }


def build_pipelines(num_features):
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), list(num_features)),
    ], remainder="drop")

    lin_pipe = Pipeline(steps=[("prep", preprocess), ("model", LinearRegression())])
    rf_pipe = Pipeline(steps=[("prep", preprocess), ("model", RandomForestRegressor(random_state=RANDOM_STATE))])
    return lin_pipe, rf_pipe


def _b64_img(path: Optional[Path]) -> Optional[str]:
    if not path or not path.exists():
        return None
    data = path.read_bytes()
    return f"data:image/png;base64,{base64.b64encode(data).decode('utf-8')}"


def _html_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _corr_with_target(num_df: pd.DataFrame, method: str) -> Dict[str, float]:
    if 'target' not in num_df.columns:
        return {}
    try:
        corr = num_df.corr(method=method, numeric_only=True)['target'].drop('target')
        return {k: float(v) for k, v in corr.dropna().items()}
    except Exception:
        return {}


def render_eda_html(out_dir: Path, summary_path: Path, hist_path: Optional[Path], corr_path: Optional[Path],
                    violin_path: Optional[Path], box_path: Optional[Path]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "report.html"

    # Загрузка сводки
    try:
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
    except Exception:
        summary = {}

    hist_b64 = _b64_img(hist_path) if hist_path and hist_path.exists() else None
    corr_b64 = _b64_img(corr_path) if corr_path and corr_path.exists() else None
    violin_b64 = _b64_img(violin_path) if violin_path and violin_path.exists() else None
    box_b64 = _b64_img(box_path) if box_path and box_path.exists() else None

    # Табличные блоки
    def dict_to_table(d: dict) -> str:
        if not isinstance(d, dict) or not d:
            return "<p><i>нет данных</i></p>"
        rows = []
        for k, v in d.items():
            v_str = _html_escape(str(v))
            rows.append(f"<tr><td>{_html_escape(str(k))}</td><td><pre>{v_str}</pre></td></tr>")
        return "<table class=\"kv\">" + "".join(rows) + "</table>"

    def list_to_table(lst: List) -> str:
        if not isinstance(lst, list) or not lst:
            return "<p><i>нет данных</i></p>"
        rows = [f"<tr><td>{_html_escape(str(i+1))}</td><td>{_html_escape(str(v))}</td></tr>" for i, v in enumerate(lst)]
        return "<table class=\"kv\"><tr><th>#</th><th>feature</th></tr>" + "".join(rows) + "</table>"

    # Простая стилизация
    css = """
    body{font-family:system-ui,-apple-system,Segoe UI,Roboto,Ubuntu,Arial,sans-serif; margin:20px;}
    h1,h2{margin:0.2rem 0 0.6rem}
    .meta{color:#444}
    .grid{display:grid; grid-template-columns:1fr; gap:16px}
    @media(min-width:1100px){.grid{grid-template-columns:1fr 1fr}}
    figure{margin:0}
    img{max-width:100%; height:auto; border:1px solid #e5e7eb; border-radius:6px}
    .box{border:1px solid #e5e7eb; border-radius:8px; padding:12px}
    table.kv{border-collapse:collapse; width:100%}
    table.kv td, table.kv th{border:1px solid #e5e7eb; padding:6px; vertical-align:top}
    code,pre{background:#f6f8fa; padding:2px 4px; border-radius:4px}
    footer{margin-top:24px; color:#666; font-size:12px}
    """

    shape = summary.get("shape")
    cols = summary.get("columns")
    num_cols = summary.get("numeric_columns")
    na_counts = summary.get("na_counts")
    describe = summary.get("describe_numeric")
    target_corr = summary.get("target_corr")
    top_target_features = summary.get("top_target_features")

    # Таблица корреляций target → features
    def corr_to_table(d: dict) -> str:
        if not d:
            return "<p><i>целевой переменной нет или корреляции не вычислены</i></p>"
        # сортировка по |corr|
        items = sorted(d.items(), key=lambda kv: abs(kv[1]), reverse=True)
        rows = [f"<tr><td>{_html_escape(k)}</td><td>{v:.4f}</td><td>{abs(v):.4f}</td></tr>" for k, v in items]
        return "<table class=\"kv\"><tr><th>feature</th><th>corr</th><th>|corr|</th></tr>" + "".join(rows) + "</table>"

    html = f"""
<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8" />
<title>EDA Report</title>
<style>{css}</style>
</head>
<body>
  <h1>EDA Report</h1>
  <p class="meta">Сгенерировано: {time.strftime('%Y-%m-%d %H:%M:%S')}</p>

  <div class="box">
    <h2>Сводка датасета</h2>
    <p>Размерность: <b>{_html_escape(str(shape)) if shape else 'n/a'}</b></p>
    <p>Числовые колонки (n={len(num_cols) if num_cols else 0}):<br><code>{_html_escape(', '.join(num_cols)) if num_cols else 'n/a'}</code></p>
    <p>Все колонки (n={len(cols) if cols else 0}):<br><code>{_html_escape(', '.join(cols)) if cols else 'n/a'}</code></p>
  </div>

  <div class="grid">
    <div class="box">
      <h2>Гистограммы</h2>
      {('<figure><img src="' + (hist_b64 or '') + '" alt="histograms"/></figure>' ) if hist_b64 else '<p><i>нет изображения</i></p>'}
    </div>
    <div class="box">
      <h2>Корреляционная матрица</h2>
      {('<figure><img src="' + (corr_b64 or '') + '" alt="correlation"/></figure>') if corr_b64 else '<p><i>нет изображения</i></p>'}
    </div>
  </div>

  <div class="box">
    <h2>Пропуски по колонкам</h2>
    {dict_to_table(na_counts)}
  </div>

  <div class="box">
    <h2>Статистики числовых признаков (describe)</h2>
    {dict_to_table(describe)}
  </div>

  <div class="box">
    <h2>Корреляции с целевой (target)</h2>
    {corr_to_table(target_corr)}
  </div>

  <div class="grid">
    <div class="box">
      <h2>Срезы по квантилям target — violinplot</h2>
      {('<figure><img src="' + (violin_b64 or '') + '" alt="violin by target quantiles"/></figure>') if violin_b64 else '<p><i>целевой переменной нет или визуализация не сформирована</i></p>'}
    </div>
    <div class="box">
      <h2>Срезы по квантилям target — boxplot</h2>
      {('<figure><img src="' + (box_b64 or '') + '" alt="boxplot by target quantiles"/></figure>') if box_b64 else '<p><i>целевой переменной нет или визуализация не сформирована</i></p>'}
    </div>
  </div>

  <footer>Автогенерация отчёта EDA • {time.strftime('%Y-%m-%d')}</footer>
</body>
</html>
"""

    html_path.write_text(html, encoding='utf-8')
    return html_path


@app.command()
def eda(
    data_csv: Path = typer.Option(DATA_CSV, exists=True, dir_okay=False, help="Путь к CSV с данными"),
    out_dir: Path = typer.Option(Path("/app/artifacts/eda"), help="Куда сохранять графики EDA"),
    sample_rows: int = typer.Option(0, min=0, max=50000, help="Сэмплировать N строк (0 = весь датасет)"),
    corr_method: str = typer.Option("pearson", help="Метод корреляции: pearson|spearman|kendall"),
    html_report: bool = typer.Option(True, help="Генерировать HTML отчёт (report.html)"),
    target_slices_top_n: int = typer.Option(3, min=1, max=8, help="Сколько топ-фич по |corr| использовать для срезов по квантилям target"),
    target_quantiles: int = typer.Option(4, min=2, max=10, help="На сколько квантилей разбить target"),
):
    """Быстрый EDA: гистограммы, матрица корреляций, JSON-сводка и (опционально) HTML-отчёт c срезами по квантилям target."""
    run_id = f"eda_{uuid.uuid4()}"
    log_path = setup_logging(run_id)
    ensure_dirs()
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Загрузка данных: %s", data_csv)
    df = pd.read_csv(data_csv)
    if sample_rows and sample_rows > 0 and sample_rows < len(df):
        df = df.sample(n=sample_rows, random_state=RANDOM_STATE).reset_index(drop=True)
        logging.info("Сэмплирование данных: %s строк", len(df))

    # 1) Гистограммы по числовым
    hist_path = None
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] > 0:
        ncols = 4
        nrows = int(np.ceil(num_df.shape[1] / ncols))
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(ncols*4, nrows*3))
        axes = np.array(axes).reshape(-1)
        last_i = -1
        for i, col in enumerate(num_df.columns):
            ax = axes[i]
            ax.hist(num_df[col].dropna(), bins=30, color='#4e79a7', alpha=0.85)
            ax.set_title(col)
            last_i = i
        for j in range(last_i+1, len(axes)):
            axes[j].axis('off')
        fig.tight_layout()
        hist_path = out_dir / "histograms.png"
        fig.savefig(hist_path, dpi=150)
        plt.close(fig)
        logging.info("Сохранены гистограммы: %s", hist_path)
    else:
        logging.info("Числовых колонок не найдено, пропускаю гистограммы")

    # 2) Матрица корреляций между числовыми
    corr_path = None
    if num_df.shape[1] > 1:
        corr = num_df.corr(method=corr_method, numeric_only=True)
        plt.figure(figsize=(min(12, 1.1*num_df.shape[1]), min(10, 1.1*num_df.shape[1])))
        sns.heatmap(corr, annot=False, cmap='viridis')
        plt.title(f'Correlation matrix ({corr_method})')
        corr_path = out_dir / "correlation.png"
        plt.tight_layout()
        plt.savefig(corr_path, dpi=150)
        plt.close()
        logging.info("Сохранена корреляционная матрица: %s", corr_path)
    else:
        logging.info("Недостаточно числовых колонок для корреляции")

    # 3) Корреляции с целевой + срезы по квантилям target
    violin_path = None
    box_path = None
    target_corr = {}
    top_target_features: List[str] = []
    if 'target' in df.columns and 'target' in num_df.columns and num_df.shape[1] > 1:
        target_corr = _corr_with_target(num_df, corr_method)
        if target_corr:
            # топ по абсолютной корреляции
            sorted_feats = sorted(target_corr.items(), key=lambda kv: abs(kv[1]), reverse=True)
            top_target_features = [k for k, _ in sorted_feats[:target_slices_top_n]]
            logging.info("Топ фич по |corr| с target: %s", top_target_features)
            # квантильные бины target
            try:
                df['_target_bin'] = pd.qcut(df['target'], q=target_quantiles, duplicates='drop')
                # Сделаем более короткие метки
                df['_target_bin_str'] = df['_target_bin'].astype(str)
                # VIOLINPLOT
                n = len(top_target_features)
                fig, axes = plt.subplots(nrows=n, ncols=1, figsize=(min(12, 4*n), 3.5*n))
                if n == 1:
                    axes = [axes]
                for i, feat in enumerate(top_target_features):
                    sns.violinplot(x=df['_target_bin_str'], y=df[feat], ax=axes[i], inner='box', color="#7cb342")
                    axes[i].set_title(f"{feat} by target quantiles")
                    axes[i].set_xlabel("target quantile bin")
                    axes[i].set_ylabel(feat)
                fig.tight_layout()
                violin_path = out_dir / "target_quantiles_violin.png"
                fig.savefig(violin_path, dpi=150)
                plt.close(fig)
                logging.info("Сохранён violinplot: %s", violin_path)
                # BOXPLOT
                fig, axes = plt.subplots(nrows=n, ncols=1, figsize=(min(12, 4*n), 3.5*n))
                if n == 1:
                    axes = [axes]
                for i, feat in enumerate(top_target_features):
                    sns.boxplot(x=df['_target_bin_str'], y=df[feat], ax=axes[i], color="#42a5f5")
                    axes[i].set_title(f"{feat} by target quantiles")
                    axes[i].set_xlabel("target quantile bin")
                    axes[i].set_ylabel(feat)
                fig.tight_layout()
                box_path = out_dir / "target_quantiles_box.png"
                fig.savefig(box_path, dpi=150)
                plt.close(fig)
                logging.info("Сохранён boxplot: %s", box_path)
            except Exception as e:
                logging.warning("Не удалось построить срезы по квантилям target: %s", e)
        else:
            logging.info("Корреляции с target не вычислены (возможно, мало числовых фич)")
    else:
        logging.info("Целевая колонка 'target' отсутствует или не числовая — пропускаю срезы по квантилям")

    # 4) Краткая сводка в JSON
    summary = {
        "shape": list(df.shape),
        "columns": df.columns.tolist(),
        "numeric_columns": num_df.columns.tolist(),
        "na_counts": df.isna().sum().to_dict(),
        "describe_numeric": num_df.describe().to_dict(),
        "target_corr": target_corr,
        "top_target_features": top_target_features,
        "log_path": str(log_path),
        "out_dir": str(out_dir),
    }
    summary_path = out_dir / "eda_summary.json"
    save_json(summary, summary_path)
    logging.info("Сохранена EDA сводка: %s", summary_path)

    html_path = None
    if html_report:
        logging.info("Генерация HTML отчёта")
        html_path = render_eda_html(out_dir, summary_path, hist_path, corr_path, violin_path, box_path)
        logging.info("Сохранён HTML отчёт: %s", html_path)

    typer.echo(json.dumps({
        "status": "ok",
        "hist": str(hist_path) if hist_path else None,
        "corr": str(corr_path) if corr_path else None,
        "violin": str(violin_path) if violin_path else None,
        "box": str(box_path) if box_path else None,
        "summary": str(summary_path),
        "html": str(html_path) if html_path else None,
        "log_path": str(log_path)
    }, ensure_ascii=False))


@app.command()
def train(
    data_csv: Path = typer.Option(DATA_CSV, exists=True, dir_okay=False, help="Путь к CSV с данными (ожидается колонка target)"),
    artifacts_dir: Path = typer.Option(ARTIFACT_DIR, help="Папка для артефактов"),
    test_size: float = typer.Option(0.2, min=0.05, max=0.5, help="Доля теста"),
    cv_folds: int = typer.Option(3, min=2, max=10, help="Фолды для кросс-валидации"),
    gridsearch: bool = typer.Option(False, help="GridSearchCV для RF"),
):
    """Обучение модели на предоставленном CSV и сохранение артефактов с логами."""
    run_id = str(uuid.uuid4())
    log_path = setup_logging(f"train_{run_id}")
    ensure_dirs()

    logging.info("Загрузка данных: %s", data_csv)
    df = pd.read_csv(data_csv)
    if 'target' not in df.columns:
        raise typer.BadParameter("В CSV должна быть колонка 'target'.")

    X = df.drop(columns=['target'])
    y = df['target']

    logging.info("Форма данных: X=%s y=%s", X.shape, y.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE
    )
    logging.info("Трейн/тест: train=%s test=%s", X_train.shape, X_test.shape)

    dummy = DummyRegressor(strategy="mean")
    dummy.fit(X_train, y_train)
    y_pred_dummy = dummy.predict(X_test)
    baseline_metrics = evaluate(y_test, y_pred_dummy)
    logging.info("Бейзлайн: %s", baseline_metrics)

    lin_pipe, rf_pipe = build_pipelines(num_features=X.columns)

    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "MAE": "neg_mean_absolute_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2",
    }

    logging.info("Старт cross_validate LinearRegression")
    res_lin = cross_validate(
        lin_pipe, X_train, y_train, scoring=scoring, cv=cv, n_jobs=-1, return_train_score=False
    )
    logging.info("Старт cross_validate RandomForest")
    res_rf = cross_validate(
        rf_pipe, X_train, y_train, scoring=scoring, cv=cv, n_jobs=-1, return_train_score=False
    )

    def summarize_cv(res):
        return {k: float(np.mean(v)) for k, v in res.items() if k.startswith("test_")}

    cv_summary = {
        "baseline": baseline_metrics,
        "linear": summarize_cv(res_lin),
        "rf": summarize_cv(res_rf),
    }
    logging.info("CV summary: %s", cv_summary)

    best_model = rf_pipe
    best_score = None
    best_params = None
    if gridsearch:
        logging.info("Старт GridSearchCV")
        param_grid = {
            "model__n_estimators": [100, 300],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_split": [2, 5],
        }
        grid = GridSearchCV(
            rf_pipe, param_grid=param_grid, scoring="neg_root_mean_squared_error", cv=cv, n_jobs=-1
        )
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        best_score = float(-grid.best_score_)
        best_params = grid.best_params_
        logging.info("GridSearchCV завершен: best_score=%s best_params=%s", best_score, best_params)

    logging.info("Финальное обучение лучшей модели")
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)
    test_metrics = evaluate(y_test, y_pred)
    logging.info("Test metrics: %s", test_metrics)

    run_id2 = str(uuid.uuid4())
    timestamp = int(time.time())
    model_path = artifacts_dir / f"model_{run_id2}.joblib"
    metrics_path = artifacts_dir / f"metrics_{run_id2}.json"
    summary_path = artifacts_dir / "summary_latest.json"

    logging.info("Сохранение модели: %s", model_path)
    joblib.dump(best_model, model_path)

    save_json(
        {
            "run_id": run_id2,
            "timestamp": timestamp,
            "cv_summary": cv_summary,
            "gridsearch": gridsearch,
            "best_params": best_params,
            "test_metrics": test_metrics,
            "model_path": str(model_path),
            "log_path": str(log_path),
        },
        metrics_path,
    )
    save_json(
        {
            "last_run_id": run_id2,
            "last_model_path": str(model_path),
            "last_test_metrics": test_metrics,
            "last_log_path": str(log_path),
        },
        summary_path,
    )

    typer.echo(json.dumps({
        "status": "ok",
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "summary_path": str(summary_path),
        "log_path": str(log_path),
        "test_metrics": test_metrics,
        "best_params": best_params,
    }, ensure_ascii=False))


def _load_model(model_path: Optional[Path]) -> Pipeline:
    if model_path and model_path.exists():
        return joblib.load(model_path)
    summary_path = ARTIFACT_DIR / "summary_latest.json"
    if summary_path.exists():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        p = Path(data.get("last_model_path", ""))
        if p.exists():
            return joblib.load(p)
    candidates = sorted(ARTIFACT_DIR.glob("model_*.joblib"), key=lambda x: x.stat().st_mtime, reverse=True)
    if candidates:
        return joblib.load(candidates[0])
    raise FileNotFoundError("Модель не найдена. Сначала выполните команду train.")


@app.command()
def predict(
    input_csv: Path = typer.Option(..., exists=True, dir_okay=False, help="CSV с признаками"),
    out_csv: Path = typer.Option(Path("/app/artifacts/predictions.csv"), help="Путь сохранения предсказаний"),
    model_path: Optional[Path] = typer.Option(None, help="Путь к .joblib модели"),
):
    """Инференс по CSV (колонки должны совпадать с обучением). Пишет лог в /app/logs."""
    log_path = setup_logging(f"predict_{uuid.uuid4()}")
    ensure_dirs()

    model = _load_model(model_path)
    df = pd.read_csv(input_csv)
    preds = model.predict(df)
    out = df.copy()
    out["prediction"] = preds
    out.to_csv(out_csv, index=False)
    logging.info("Сохранены предсказания: %s", out_csv)
    typer.echo(json.dumps({"status": "ok", "saved": str(out_csv), "log_path": str(log_path)}, ensure_ascii=False))


@app.command("sample-data")
def sample_data(
    out: Path = typer.Option(Path("/app/artifacts/example_features.csv"), help="Путь для примера признаков"),
    n: int = typer.Option(10, min=1, max=5000, help="Количество строк"),
):
    """Сохранить пример признаков из /app/data/california_housing.csv (без целевой переменной)."""
    log_path = setup_logging(f"sample_{uuid.uuid4()}")
    ensure_dirs()

    df = pd.read_csv(DATA_CSV)
    if 'target' not in df.columns:
        raise typer.BadParameter("В /app/data/california_housing.csv нет колонки 'target'.")
    X = df.drop(columns=['target']).head(n)
    out.parent.mkdir(parents=True, exist_ok=True)
    X.to_csv(out, index=False)
    logging.info("Сохранён пример признаков: %s, rows=%s", out, len(X))
    typer.echo(json.dumps({"status": "ok", "saved": str(out), "rows": len(X), "log_path": str(log_path)}, ensure_ascii=False))


@app.command()
def evaluate_csv(
    input_csv: Path = typer.Option(..., exists=True, dir_okay=False, help="CSV с признаками и колонкой target"),
    model_path: Optional[Path] = typer.Option(None, help="Путь к .joblib модели"),
):
    """Оценить метрики (MAE, RMSE, R2) на CSV с колонкой target. Пишет лог в /app/logs."""
    log_path = setup_logging(f"evaluate_{uuid.uuid4()}")
    ensure_dirs()

    model = _load_model(model_path)
    df = pd.read_csv(input_csv)
    if "target" not in df.columns:
        raise typer.BadParameter("В CSV должна присутствовать колонка 'target'.")
    y = df["target"]
    X = df.drop(columns=["target"])  # предположим совпадение по фичам
    preds = model.predict(X)
    metrics = evaluate(y, preds)
    logging.info("Metrics: %s", metrics)
    typer.echo(json.dumps({"status": "ok", "metrics": metrics, "log_path": str(log_path)}, ensure_ascii=False))


if __name__ == "__main__":
    app()