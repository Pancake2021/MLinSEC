# Упрощённый ML-проект: Регрессия на табличных данных (scikit-learn)

Этот репозиторий — минимальный шаблон для задач регрессии на табличных данных. Цель — показать современную, но лаконичную структуру проекта: воспроизводимая установка, понятные команды запуска, разделение данных/кода/артефактов, ведение логов.

### Проектная структура
- data/ — входные данные (ожидается california_housing.csv, целевая колонка: target)
- notebooks/ — исследовательские ноутбуки (ожидается notebooks/tabular_regression.ipynb)
- scripts/ — CLI-скрипты (ожидается scripts/tabular_regression_cli.py)
- artifacts/ — сохраняемые модели и промежуточные артефакты (создаётся при первом запуске)
- logs/ — логи выполнения команд (создаётся при первом запуске)

### Инициализация данных
- Локально: data/california_housing.csv (целевой столбец: target)

### CLI: scripts/tabular_regression_cli.py
Доступные команды

1) eda — быстрый разведочный анализ
- Что делает: гистограммы числовых признаков, корреляционная матрица, JSON-сводка и (опционально) HTML-отчёт с срезами по квантилям target.
- Пример (локально):
  - python scripts/tabular_regression_cli.py eda --data-csv data/california_housing.csv --out-dir artifacts/eda --html-report
- Ключевые опции:
  - --data-csv PATH (по умолчанию /app/data/california_housing.csv)
  - --out-dir PATH (по умолчанию /app/artifacts/eda)
  - --sample-rows INT (0 = весь датасет)
  - --corr-method [pearson|spearman|kendall] (по умолчанию pearson)
  - --html-report / --no-html-report
  - --target-slices-top-n INT (топ фич по |corr| для срезов)
  - --target-quantiles INT (число квантилей)
- Результаты:
  - artifacts/eda/histograms.png, correlation.png, target_quantiles_violin.png, target_quantiles_box.png
  - artifacts/eda/eda_summary.json (shape, columns, numeric_columns, na_counts, describe_numeric, target_corr, top_target_features)
  - artifacts/eda/report.html (если включено)

2) train — обучение модели
- Что делает: обучает DummyRegressor (бейслайн), LinearRegression и RandomForestRegressor в Pipeline с масштабированием числовых признаков; выполняет кросс-валидацию; опционально запускает GridSearchCV; сохраняет артефакты.
- Пример (локально, без GridSearch):
  - python scripts/tabular_regression_cli.py train --data-csv data/california_housing.csv --artifacts-dir artifacts --no-gridsearch
- Ключевые опции:
  - --data-csv PATH (CSV с колонкой target)
  - --artifacts-dir PATH (по умолчанию /app/artifacts)
  - --test-size FLOAT [0.05..0.5] (по умолчанию 0.2)
  - --cv-folds INT [2..10] (по умолчанию 3)
  - --gridsearch / --no-gridsearch (по умолчанию False)
- GridSearchCV (если включён --gridsearch):
  - model__n_estimators [100, 300]
  - model__max_depth [None, 10, 20]
  - model__min_samples_split [2, 5]
- Сохраняемые артефакты:
  - /app/artifacts/model_*.joblib
  - /app/artifacts/metrics_*.json (cv_summary, test_metrics, best_params при gridsearch)
  - /app/artifacts/summary_latest.json (last_model_path, last_test_metrics)

3) predict — пакетный инференс
- Пример:
  - python scripts/tabular_regression_cli.py predict --input artifacts/example_features.csv --out artifacts/preds.csv
- Опции:
  - --input PATH (CSV с признаками, без обязательного наличия target)
  - --out PATH (по умолчанию /app/artifacts/predictions.csv)
  - --model-path PATH (опционально; иначе берётся последняя модель из summary_latest.json или самый свежий model_*.joblib)
- Результат:
  - Исходный CSV + добавленная колонка prediction

4) sample-data — генерация примера признаков
- Пример:
  - python scripts/tabular_regression_cli.py sample-data --out artifacts/example_features.csv --n 10
- Источник данных:
  - /app/data/california_housing.csv (должна присутствовать колонка target; при сохранении она отбрасывается)

5) evaluate-csv — оценка по CSV с target
- Пример:
  - python scripts/tabular_regression_cli.py evaluate-csv --input data/california_housing.csv
- Опции:
  - --input PATH (CSV с колонкой target)
  - --model-path PATH (опционально)
- Метрики:
  - MAE, RMSE, R2 (возвращаются также в JSON stdout)

Логи и формат вывода
- Логи пишутся в logs/ (локально) или /app/logs (по умолчанию в контейнере). Имена содержат префикс действия:
  - train_*.log, predict_*.log, evaluate_*.log, sample_*.log, eda_*.log
- Все команды печатают JSON в stdout (status, пути артефактов и log_path)

### Ноутбук: notebooks/tabular_regression.ipynb
- Назначение: интерактивный прототип пайплайна — EDA, бейзлайн, модели, CV, GridSearchCV, финальная оценка, сохранение артефактов.
- Артефакты:
  - /app/artifacts/model_*.joblib
  - /app/artifacts/metrics_*.json
  - /app/artifacts/summary_latest.json
- Замечание: по шагам и метрикам соответствует CLI (при совпадении данных и random seed).

### Быстрый старт
1) Подготовьте данные: сохраните data/california_housing.csv (целевой столбец: target)
2) EDA (локально):
   - python scripts/tabular_regression_cli.py eda --data-csv data/california_housing.csv --out-dir artifacts/eda --html-report
3) Обучение модели:
   - python scripts/tabular_regression_cli.py train --data-csv data/california_housing.csv --artifacts-dir artifacts --no-gridsearch
   - С GridSearch:
     - python scripts/tabular_regression_cli.py train --data-csv data/california_housing.csv --artifacts-dir artifacts --gridsearch
4) Сэмпл признаков:
   - python scripts/tabular_regression_cli.py sample-data --out artifacts/example_features.csv --n 10
5) Предсказание:
   - python scripts/tabular_regression_cli.py predict --input artifacts/example_features.csv --out artifacts/preds.csv
6) Оценка на CSV с target:
   - python scripts/tabular_regression_cli.py evaluate-csv --input data/california_housing.csv

Типичные проблемы
- Файл не найден: проверьте, что путь к CSV корректен и есть колонка target
- Нет артефактов/логов: скрипт создаёт директории автоматически; проверьте права доступа
- Ошибки импорта: активируйте виртуальное окружение и установите зависимости
- выполняете CLI команду из readme, а она не работает? Это потому что readme сгенерирован LLMкой и здорово, что вы дочитали до этого момента! :)

Примечания
- Проект сознательно упрощён: без бэкенда и фронтенда
- Если работаете только через ноутбук, используйте те же пути к данным/артефактам, что и в CLI
