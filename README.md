# Інтелектуальна система адаптивного пошуку товарних пропозицій

Локальний пошук за прикладом у каталогах WDC Products, FPV й імпортованих каталогах. CLI і вебзастосунок використовують спільний TF-IDF-відбір і ранжування. Доступні `renorm` (типовий метод), `fixed` та опційні `adaptive-corrected`, `b10` (історична B10) і `ca-b10` (Catalog-Adaptive B10). Історична Logistic Regression залишається доступною через Python API.

Фінальне WDC TEST-оцінювання завершено для шести методів на 4500 готових парах. Збережені метрики описують класифікацію пар. Переглянутий TEST не використовують для підбору параметрів або незалежного підтвердження подальших змін. [Результати](docs/final_evaluation/test_results.md) · [Відтворюваність](docs/final_evaluation/reproducibility.md)

Наскрізний пошук оцінено окремо на 1 000 запитах WDC seen-validation small. Відома відповідність потрапила до спільного пулу Top-20 для 971 запиту. [Порівняння чотирьох методів і команда відтворення](docs/search_system/wdc_validation_search.md)

На цій самій когорті окремо виміряно вплив вилучення половини доступних назв, брендів та описів на відбір кандидатів і ранжування. [Результати за сценаріями, межі інтерпретації та відтворення](docs/search_system/wdc_missingness.md)

Третій етап: виконано [діагностику поточного v1](docs/method_diagnostics.md) на TRAIN і початковому TUNE, підготовлено [математичну пропозицію v2 та план перевірки](docs/method_v2_proposal.md). V2 ще не реалізовано й не оцінено. Поточний v1 і попередні результати збережено без змін; [побайтовий знімок](snapshots/adaptive_v1/README.md) містить код, залежності, конфігурацію й контрольні суми.

- [Методика й формули](docs/experiment_methodology.md).
- [Валідаційні результати, абляції та графіки](docs/validation_results.md).
- [JSON результатів](docs/validation/results.json), [CSV метрик](docs/validation/metrics.csv), [зафіксований протокол](docs/validation/protocol.json).
- [Початковий аудит](docs/data_audit.md), [перевірка valpair](docs/validation_data_audit.json), [конфігурація validation](docs/validation_config.json).

## Середовище

Перевірено на Windows, CPython **3.12.10**, ізольованому `.venv` без системних пакетів. PowerShell із кореня проєкту:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt -r requirements-web.txt
.\.venv\Scripts\python.exe -m pip check
```

`python` має вказувати на Python 3.12.10. Якщо доступний Python Launcher, можна використати `py -3.12 -m venv .venv` і звірити версію в середовищі. `requirements-lock.txt` містить перевірені точні версії, а `requirements.txt` — дозволені діапазони.

Для повного `pytest` потрібні два локальні артефакти preflight із контрольними сумами з frozen-конфігурації. Дані та bundle зберігаються поза Git. [Frozen-конфігурація](docs/final_method/frozen_configuration.json)

- `data/external/wdcproducts80cc20rnd000un_train_small.json.gz`
- `data/processed/final_method/frozen_models.joblib`

Для тестів історичної B10 і CA-B10 потрібні також перевірені пакети з таблиці нижче.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Повний набір потребує Git і доступної ревізії `8dcf5db`. Він запускає оригінальні історичні тести в тимчасовому checkout, де preflight читає TRAIN і frozen bundle. Прикладні тести перевіряють поточний loader і числові еталони. [Команди відтворення](docs/search_system/frozen_v1_reproducibility.md)

## Локальний вебінтерфейс

Після встановлення залежностей запустіть сервер із кореня репозиторію.

```powershell
.\.venv\Scripts\python.exe -m uvicorn web_app:app --host 127.0.0.1 --port 8000 --workers 1
```

Відкрийте [127.0.0.1:8000](http://127.0.0.1:8000/). Знайдіть пропозицію за частиною назви або точним ID, виберіть її й натисніть «Знайти відповідності». За замовчуванням використовується Renormalization, до 20 кандидатів і до 5 результатів. Вебзастосунок використовує той самий `SearchEngine`, що й CLI.

На сторінці «Каталоги» створіть власний каталог, завантажте канонічний CSV або JSON і відкрийте результати імпорту. Нові пропозиції доступні одразу. Користувацькі каталоги відновлюються зі SQLite після перезапуску. Типовий шлях — `data/user_catalogs/catalogs.sqlite3`. Для іншого шляху задайте `USER_CATALOG_DB_PATH` перед запуском. Використовуйте один процес із одним Uvicorn worker. Для іншого порту задайте `WEB_LOCAL_PORT` з тим самим значенням, що й `--port`. [Імпорт, правила оновлення й шаблони](docs/search_system/user_catalog_import.md)

Task 10.3 перевіряє повний сценарій користувацького каталогу, відновлення по обидва боки COMMIT та роботу на граничних обсягах. Час імпорту й пошуку та споживання пам’яті виміряно на синтетичних каталогах із 100, 1000, 2500 і 5000 пропозицій. [Експлуатаційний звіт і команда відтворення](docs/search_system/system_performance.md) · [Матриця вимог](docs/search_system/requirements_matrix.md)

Натисніть «Порівняти» біля результату, щоб переглянути назви, джерела, описи й наявні характеристики двох пропозицій поруч. Для пропусків таблиця показує «Не вказано». Позначки збігу та відмінності стосуються записаних значень окремих полів. Артикули зіставляються лише в межах одного відомого джерела. Посилання «До результатів» зберігає метод, обидва ліміти, фільтр джерел і фрагмент назви.

| Каталог | Типовий локальний файл | Змінна середовища для іншого розташування |
|---|---|---|
| FPV-двигуни | `data/external/fpv_motors/fpv_motors_offers_pilot.csv` | `FPV_CATALOG_PATH` |
| WDC validation small | `data/external/wdcproducts80cc20rnd000un_valid_small.json.gz` | `WDC_CATALOG_PATH` |

FPV відкривається першим за наявності файлу. Для відсутнього або некоректного каталогу сторінка показує його стан. Після зміни файлів перезапустіть сервер. Fixed Weighted доступний разом із Renormalization. Adaptive corrected v1 з’являється після перевірки локального frozen bundle та середовища.

Для демонстрації обох каталогів потрібні обидва файли з таблиці. Без локальних пакетів пошук і порівняння працюють із Renormalization та Fixed Weighted. Опційні методи перевіряються незалежно.

| Метод | Типовий шлях до перевіреного пакета | Змінна середовища |
|---|---|---|
| Adaptive corrected v1 | `data/processed/final_method/frozen_models.joblib` | Конфігурація frozen v1 у репозиторії |
| Історична B10 | `results/wdc_adaptive_lr/adaptive_lr.joblib` | `B10_BUNDLE_PATH` |
| CA-B10 | `results/wdc_catalog_adaptive_lr/catalog_lr.joblib` | `CA_B10_BUNDLE_PATH` |

CA-B10 є основним запропонованим навченим методом. Коефіцієнти зафіксовано в Task 12.1. Словник та IDF для його ознак будуються на поточній ревізії каталогу під час ініціалізації. У CLI використайте `--method ca-b10`, у вебформі — «CA-B10 · адаптивний пошук». Після зміни пакета або шляху перезапустіть сервер. Для вебзапуску TRAIN не потрібен. Зіставлення на Abt-Buy показало виграш CA-B10 за MRR@5 та Hit@1. Renormalization залишається типовою через результати на інших каталогах і сценаріях. [Інтеграція CA-B10](docs/search_system/ca_b10_integration.md) · [Підсумок експериментів](docs/thesis_experimental_synthesis.md) · [Матеріали магістерської](docs/thesis_materials_index.md)

Після запуску знайдіть `PH09` у FPV або імпортуйте синтетичний шаблон у власний каталог. Для автоматичної перевірки вебшару виконайте `.\.venv\Scripts\python.exe -B -m pytest -q tests/test_web_app.py tests/test_web_catalogs.py`. Вебтести використовують синтетичні каталоги й оригінальні пакети для перевірки corrected, історичної B10 та CA-B10. [Сценарій демонстрації CA-B10](docs/search_system/ca_b10_integration.md#демонстрація) · [Попередній вебаудит](docs/search_system/demo_readiness.md)

Пошук працює в межах локального каталогу. Ціни й характеристики FPV відображають збережені значення на момент збору. У WDC validation немає даних про продавців та URL. Оцінка подібності допомагає впорядкувати потенційні збіги, тотожність пропозицій потребує перевірки. У FPV-пілоту недостатньо підтверджених міток для оцінки точності. [Архітектура](docs/search_system/architecture.md#вебінтерфейс)

## Дані й аудит

Завантажте [офіційний 80pair.zip](https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/wdc-products/80pair.zip) зі [сторінки WDC Products](https://webdatacommons.org/largescaleproductcorpus/wdc-products/) у `data/external/80pair.zip`. Сирі дані в GitHub не зберігаються.

```powershell
.\.venv\Scripts\python.exe list_archive.py data/external/80pair.zip
.\.venv\Scripts\python.exe -X utf8 audit_wdc.py --archive data/external/80pair.zip --output-dir docs --extract-dir data/external
.\.venv\Scripts\python.exe -X utf8 prepare_validation.py --download
```

Перший аудит перевіряє всі 9 gzip JSONL-файлів і розпаковує лише small train/validation та зарезервований 100un test. Оригінальний ZIP не змінюється. Його SHA256: `b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a`.

`prepare_validation.py --download` завантажує додатковий офіційний `val_pair.zip` лише за відсутності локального `data/external/valpair.zip`. Якщо архів уже є, `--download` не потрібний. Перевіряються вкладена структура, хеші та витік даних; різні наявні архіви/файли не перезаписуються. Зарезервований test читається лише через metadata-проєкцію для порівняння ID, кластерів і текстових відбитків; його мітки й метрики не аналізуються.

**Фактична проблема valpair:** додаткові small 050un/100un мають однаковий JSONL і містять 110 train-пропозицій та 27 train-пар. Вони відхилені. Використано дозволений fallback — початкову seen-validation без зміни рядків. Конфігурація першого аудиту `docs/wdc_config.json` збережена як історичний артефакт; поточний вибір — `docs/validation_config.json`.

| Роль | Файл у `data/external/` | Пари | Позитивні / негативні |
| --- | --- | ---: | ---: |
| Train | `wdcproducts80cc20rnd000un_train_small.json.gz` | 2500 | 500 / 2000 |
| Validation, seen fallback | `wdcproducts80cc20rnd000un_valid_small.json.gz` | 2500 | 500 / 2000 |
| Зарезервований test | `wdcproducts80cc20rnd100un_gs.json.gz` | — | У цьому етапі не аналізуються |

80% corner cases — параметр добору складних кластерів, а не частка hard-negative пар. Спільні train/validation кластери відповідають seen-режиму, тоді як повторних offer IDs між ними немає. Перенесення результатів на unseen-test не доведено.

## Відтворення валідаційного порівняння

```powershell
.\.venv\Scripts\python.exe -X utf8 run_validation.py --train data/external/wdcproducts80cc20rnd000un_train_small.json.gz --valid data/external/wdcproducts80cc20rnd000un_valid_small.json.gz --data-config docs/validation_config.json --out docs/validation/results.json
.\.venv\Scripts\python.exe -X utf8 report_validation.py --results docs/validation/results.json --out-dir docs/validation --report docs/validation_results.md
```

`run_validation.py` приймає лише train і validation; аргументу `--test` немає. Перед fit записується `protocol.json`. У JSON результатів є хеші коду/даних і вибрані на tuning параметри. Друга команда створює Markdown, CSV, PNG/SVG з готового JSON без навчання або добору параметрів.

TF-IDF та field discriminativeness оцінюються лише на train. Validation детерміновано розділено за кластерами, seed `20261101`: TUNE — 729 пар (250 позитивних), REPORT — 728 (250 позитивних). Між частинами немає спільних кластерів чи пропозицій; 1043 негативні пари між частинами виключено з обох, вихідний файл збережено. Такий внутрішній протокол змінює баланс класів і не відтворює опубліковану повну benchmark-оцінку.

Порівнюються title TF-IDF/cosine, fixed weighted, available-group renormalization та adaptive evidence-aware similarity. Три атрибутні методи мають однакові ознаки й групи `{title, identifier}`, `{description}`, `{brand}` із бюджетами 0.70/0.15/0.15. Усередині першої групи збережено співвідношення 4/7 і 3/7. Модельні токени з назви більше не збільшують coverage як незалежне джерело.

Adaptive додає train-розрізнювальність, ручні множники надійності та shrinkage за покриттям груп. Main penalty=0, prior reference=0.20; gamma із 0.5/1.0/1.5 і пороги 0.01–0.99 обираються лише на TUNE. Окремо перевіряються абляції coverage/informativeness/reliability із власним TUNE-порогом та порогом повної моделі. Історичні raw-attribute методи з префіксом `legacy_` — додаткова діагностика.

На REPORT маскуються лише description/brand: 0/10/20/30/50%, seeds 11/22/33, одна маска на offer ID/поле для всіх пар і методів. Пороги та параметри після маскування не змінюються. Графіки показують середнє ± вибіркове SD масок, не довірчий інтервал. Фактична частка втрати порівнюваних полів пари теж збережена.

## Межі інтерпретації

Діагностику v1 можна відтворити без мережі та без відкриття TEST:

```powershell
.\.venv\Scripts\python.exe -X utf8 diagnose_method.py
```

Скрипт перевіряє хеші історичного коду й даних, бере заморожені пороги та читає з validation лише рядки початкового TUNE після маршрутизації за кластерними ID. JSON/CSV у `docs/diagnostics/` містять статистики й окремі TRAIN/TUNE помилки. Переглянутий REPORT надалі є development-матеріалом для v2; новий seed не робить його незалежною підтверджувальною вибіркою.

Ідентифікатор — евристика з назви й залишається корельованим із нею. «Інформативність» тут означає глобальну розрізнювальність каналу, а не інформацію окремого значення. Надійність `[1,1,1,0.70]` задано вручну: це гіпотеза для sensitivity-абляції, а не доведена точність вилучення чи надійність вебджерела. Coverage і score не є каліброваними ймовірностями. WDC не містить окремих KV/статора/напруги FPV-двигунів. Наукову новизну й перевагу adaptive ще не доведено.

`matching.scores`, `run_experiment.py` та `plot_results.py` збережені для відтворення стартового прототипу. Поточні grouped-методи використовують `matching.evidence_scores`, `run_validation.py` та `report_validation.py`; старий фінальний runner на цьому етапі не запускається. `search_cli.py` доопрацьовано як окремий пошуковий прототип: він будує TF-IDF на каталозі без міток, відбирає кандидатів і ранжує Fixed/Renormalization. Він не дає незалежних test-метрик.

`.gitignore` виключає raw/external/processed дані, архіви, `.venv`, кеші, `tmp/` і великі результати. Компактні validation JSON/CSV/PNG/SVG у `docs/validation/` дозволені для збереження разом із кодом. `docs/code_validation.json` фіксує історичний стан першого аудиту; актуальні перевірки другого етапу — `docs/validation/pipeline_validation.json`. Шаблон `data/motor_offers_template.csv` залишається окремою початковою заготовкою; схема фактичного FPV-пілоту описана нижче.

## FPV Motors: аудит і ручна перевірка

У `data/external/fpv_motors/` локально розміщено `fpv_motors_offers_pilot.csv` та `fpv_motors_pair_candidates.csv`. [Аудит FPV](docs/fpv_dataset_audit.md) фіксує 32 пропозиції з 6 магазинів, 7 кандидатних пар і три потенційні міжмагазинні відповідності. **Підтверджених міток немає**: 3 позитивні та 4 негативні мітки є лише пропозиціями. Дані поки не придатні для незалежних Precision/Recall/F1.

```powershell
.\.venv\Scripts\python.exe -X utf8 audit_fpv.py
.\.venv\Scripts\python.exe -m pytest -q
```

Аудит створює `docs/fpv_dataset_audit.json` і `data/external/fpv_motors/review_queue.csv` з оригінальними полями обох сторін, запропонованою міткою та окремими полями ручного рішення. Правила — у [протоколі анотування](data/annotation_guidelines.md). Заповнюйте `confirmed_label_1_match_0_nonmatch`, `review_status`, рецензента, дату й джерельне свідчення тільки після перевірки. Неоднозначні пари залишайте `uncertain` без мітки. Повторний аудит зберігає ручну роботу; за зміни джерел або складу пар відмовляється перезаписувати чергу. Для нової версії вкажіть інші шляхи через `--review-queue` і `--out`.

Окремий `fpv_dataset.py` імпортує CSV без змін WDC. `load_fpv_dataset(...).matching_pairs()` повертає сумісні з `FeatureExtractor` пари **без `label`**. Технічні поля зберігаються окремо; алгоритми поки використовують наявні title/description/brand та identifier із назви. `confirmed_pairs(review_path)` призначено лише для майбутнього окремого експорту повністю перевірених рядків; воно відхиляє незавершені перевірки й невідповідні хеші. FPV-метрики та фінальні експерименти на цьому етапі не виконувалися.

Обидва CSV та черга залишаються локальними: `data/external/` виключено `.gitignore`. Відтворення потребує наданих вхідних CSV із SHA-256, наведеними у звіті; синтетична заміна для наукових результатів не використовується.

## Logistic Regression і порівняння відомих методів на development

Окремий етап у [docs/known_methods/](docs/known_methods/methodology.md) порівнює TF-IDF, Fixed Weighted Similarity, Renormalization, незмінений grouped Adaptive v1 і Logistic Regression. LR отримує чотири подібності й чотири індикатори доступності: пропуск та спостережуваний нуль мають різне кодування. Нових залежностей немає.

```powershell
.\.venv\Scripts\python.exe -X utf8 run_known_methods.py
.\.venv\Scripts\python.exe -X utf8 report_known_methods.py
.\.venv\Scripts\python.exe -m pytest -q
```

Перша команда читає лише раніше перевірений `wdcproducts80cc20rnd000un_train_small.json.gz`, звіряючи його SHA-256 з історичним маніфестом. Вкладена перевірка 3×3 групує товарні сутності, а не рядки пар; обидва кінці пари мають належати відповідній частині. TF-IDF, інформативність v1 і LR навчаються заново всередині fold. Внутрішні OOF-прогнози визначають `C`, gamma й пороги; зовнішні development-пари застосовуються лише після цього. `protocol.json` із маніфестом поділів зберігається до fit.

Міжчастинні негативні пари виключаються: pooled оцінка охоплює 1135 пар, зокрема всі 500 позитивних і 635 негативних; 1365 негативних не входять до зовнішньої оцінки. Зміна балансу класів обмежує інтерпретацію; ці метрики не можна безпосередньо порівнювати зі старим REPORT. Увесь етап є розвідувальним development-порівнянням, оскільки TRAIN уже аналізувався раніше.

Результати: [таблиці та графіки](docs/known_methods/results.md), [аналіз помилок](docs/known_methods/error_analysis.md), [рекомендація](docs/known_methods/recommendation.md), [JSON](docs/known_methods/development_results.json). Є окремий аналіз офіційних hard negatives за FPR і дві перевірки пропусків 0/10/20/30/50%, seeds 11/22/33: description/brand та всі групи з одночасним приховуванням title/identifier. Пороги кожного зовнішнього fold незмінні для всіх масок.

Перевірки: **329 тестів пройшли**, `pip check` не виявив порушень залежностей. [Машинний звіт перевірки](docs/known_methods/pipeline_validation.json) містить результати звіряння JSON/CSV, контрольні суми коду й підтвердження незмінності 50 попередніх WDC/FPV-файлів.

`report_known_methods.py` читає готові JSON/CSV, створює таблиці й PNG/SVG без навчання або добору параметрів. Для зміненого протоколу чи коду вкажіть новий `--out-dir`: runner відхиляє перезапис результатів з іншою конфігурацією. REPORT, фінальний TEST та непідтверджені FPV-мітки цей runner не використовує. FPV-матеріали збережено окремо, Adaptive v2 не реалізовано.

## Наскрізний пошуковий прототип

Додано потік **імпорт → нормалізація → TF-IDF-кандидати → similarity → ранжування → консоль/JSON**. Єдина `ProductOffer` підтримує WDC TRAIN (1000 пропозицій) і FPV-пілот (32 пропозиції, 6 магазинів), зберігаючи оригінальні поля й пропуски. Мітки відповідностей не використовуються.

```powershell
.\.venv\Scripts\python.exe -X utf8 search_cli.py --catalog-format wdc --catalog data/external/wdcproducts80cc20rnd000un_train_small.json.gz --query-id 1017836 --candidate-k 20 --top 5
.\.venv\Scripts\python.exe -X utf8 search_cli.py --catalog-format fpv --catalog data/external/fpv_motors/fpv_motors_offers_pilot.csv --query-id FP04 --candidate-k 20 --top 5 --other-stores-only
```

Default — **Renormalization**, відомий baseline. Для Fixed Weighted додайте `--method fixed`; для машинного виводу — `--json`. `--candidate-k` обмежує пул TF-IDF-кандидатів, `--top` — результати після ранжування. Власна пропозиція виключається; нульовий текстовий перетин не заповнюється довільними результатами. У WDC немає магазинів і URL, тому міжмагазинний фільтр доступний для FPV, а для WDC повідомляє про невідоме джерело.

Повторні запити Python API можуть використовувати один `SearchEngine`. Є точка підключення вже навчених LR та її `FeatureExtractor`, без навчання на запиті; CLI-завантаження артефакта з диска поки не реалізовано. Технічні FPV-параметри показуються як метадані, без нових правил зіставлення. Adaptive v1 не використовується як основний механізм і не змінювався.

[Компоненти й потік даних](docs/search_system/architecture.md), [параметри CLI та реальні демонстрації](docs/search_system/usage.md), [інтеграція frozen LR](docs/search_system/logistic_extension.md). JSON/текстові результати й перевірки збережено в `docs/search_system/`.

На етапі інтеграції пошукового прототипу пройшли **432 тести**, з яких 103 перевіряли пошуковий шар. Машинний звіт фіксує цей запуск, результати `pip check` і демонстрації. [Звіт перевірки](docs/search_system/pipeline_validation.json)

Демонстрації не підтверджують тотожність пропозицій; similarity не є каліброваною ймовірністю. На етапі демонстрацій Recall@K та інші метрики пошуку не обчислювалися. Історичні WDC/FPV-експерименти не переписувалися, фінальний TEST не використовувався. Нових залежностей немає; перевірка: `.\.venv\Scripts\python.exe -m pytest -q`.


## Зафіксований Adaptive v1 corrected

Окремий фінальний кандидат використовує **S = coverage × зважена подібність**, gamma=1, prior=0, identifier penalty=0. Історичний `matching.py` і v1 збережено. Групи title/identifier, description, brand та TRAIN-інформативність не змінено; успадковані ручні множники надійності залишаються гіпотезою. Формулу зафіксовано до нового development-запуску й після результатів не змінювали.

Матеріали — [специфікація](docs/final_method/method_specification.md), [development-порівняння](docs/final_method/development_comparison.md), [frozen-конфігурація](docs/final_method/frozen_configuration.json), [протокол майбутнього одноразового оцінювання](docs/final_method/final_evaluation_protocol.md), [стан реалізації](docs/final_method/implementation_status.md).

На тих самих 1135 TRAIN outer-парах corrected має F1=0.7897, v1=0.7922, Renormalization=0.7910, Fixed=0.7935. Переваги corrected не встановлено. Корекція усуває додатний prior і забезпечує 0 ≤ score ≤ coverage, але не гарантує глобального зниження score при кожному приховуванні. Статистики й пороги навчаються тільки на дозволених fit/inner-heldout частинах; п'ять попередніх baseline-оцінок повторно використано після перевірки даних, коду й пакетів. Для однієї фінальної конфігурації додатково виконано INNER-only калібровку та full-TRAIN fit без TEST.

Поточний CLI default залишається Renormalization. Для corrected CLI використовує прикладний loader з перевіркою оригінальної конфігурації та bundle v1. Шлях до офіційної конфігурації можна вказати явно або використати типовий. [Правила завантаження](docs/search_system/frozen_v1_reproducibility.md#прикладне-завантаження)

```powershell
.\.venv\Scripts\python.exe -X utf8 search_cli.py --catalog-format wdc --catalog data/external/wdcproducts80cc20rnd000un_train_small.json.gz --query-id 1017836 --candidate-k 20 --top 5 --method adaptive-corrected --method-config docs/final_method/frozen_configuration.json
.\.venv\Scripts\python.exe -m pytest -q
```

Локальний артефакт — `data/processed/final_method/frozen_models.joblib`; він містить full-TRAIN TF-IDF, інформативність, LR і зафіксовані параметри шести методів. SHA-256 вказано в конфігурації. `data/processed/` виключено з Git: для іншого пристрою потрібно окремо зберегти/відновити цей артефакт із перевіркою хешу. Відсутній артефакт не запускає автоматичного навчання на запиті.

Pipeline підготовки реалізовано окремо:

```powershell
.\.venv\Scripts\python.exe -X utf8 prepare_final_method.py
```

Цей етап уже виконано. Повторний запуск у той самий каталог відхиляється, щоб зберегти зафіксовані результати. Лише за обґрунтованої потреби відтворення можна використати новий каталог `--out-dir docs/final_method/reproduction`; він створить окремий bundle. Потрібно порівняти хеші параметрів із первинною конфігурацією й зупинитися за розбіжності, а не обирати вигідніший запуск. Формулу, сітки та правила не розширювати.

На етапі фіксації corrected пройшли **483 тести**. Звіт фіксує залежності, SHA-256, inner-only калібровку, перевірку пошуку та відновлення LF у п'яти файлах snapshot за історичним маніфестом. [Звіт перевірки](docs/final_method/pipeline_validation.json)

Після фіксації методу проведено одноразове pairwise-оцінювання WDC TEST із тими самими моделями й порогами. Для відтворення перевірки чисел використовуються збережені результати та контрольні суми. [Протокол відтворення](docs/final_evaluation/reproducibility.md)
