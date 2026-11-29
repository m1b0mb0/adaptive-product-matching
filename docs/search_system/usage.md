# Запуск пошукового прототипу

Потік: імпорт → нормалізація → TF-IDF-кандидати → similarity → ранжування → консоль/JSON. [Компоненти й схема даних](architecture.md), [розширення для frozen LR](logistic_extension.md).

Потрібне наявне середовище Python 3.12 із залежностями проєкту; нових пакетів немає. Команди виконуються з кореня проєкту в PowerShell.

## WDC TRAIN

```powershell
.\.venv\Scripts\python.exe -X utf8 search_cli.py --catalog-format wdc --catalog data/external/wdcproducts80cc20rnd000un_train_small.json.gz --query-id 1017836 --candidate-k 20 --top 5
```

Імпортуються 1000 унікальних пропозицій. Запит `1017836` — `APC Smart-UPS SRT 6000VA RM 230V`: для демонстрації взято лексикографічно найменший ID із непорожньою назвою, без добору за якістю видачі. CLI звіряє назву TRAIN-файлу й SHA-256; інші splits не приймаються.

У WDC TRAIN немає магазинів і URL. Вони залишаються невідомими; додавання `--other-stores-only` дасть зрозумілу помилку. Назва датасету, бренд і offer ID не підміняють магазин.

Сумісний старий аргумент: `--pairs data/external/wdcproducts80cc20rnd000un_train_small.json.gz` замість `--catalog`. Він підтримує тільки WDC TRAIN.

## FPV-пілот та інші магазини

```powershell
.\.venv\Scripts\python.exe -X utf8 search_cli.py --catalog-format fpv --catalog data/external/fpv_motors/fpv_motors_offers_pilot.csv --query-id FP04 --candidate-k 20 --top 5 --other-stores-only
```

Імпортуються лише 32 вихідні пропозиції з 6 магазинів. Candidate CSV, review queue та їхні мітки не потрібні й не читаються. FP04 — пропозиція FPVUA `Мотор RCINPOWER Wasp Major V2 Champion Edition 22.6-6.6 2160KV`. Фільтр виключає FPVUA й невідомі магазини до відбору top-K.

Для Fixed Weighted додайте `--method fixed`; default — відомий baseline Renormalization, а не авторський метод:

```powershell
.\.venv\Scripts\python.exe -X utf8 search_cli.py --catalog-format fpv --catalog data/external/fpv_motors/fpv_motors_offers_pilot.csv --query-id FP04 --candidate-k 20 --top 5 --other-stores-only --method fixed
```

Технічні поля зберігаються як спостережувані метадані. Наприклад, `voltage_s` у DR01 залишається порожнім, хоча запит FP04 має це поле. Неоднозначні DR05/DR06 залишаються каталоговими записами зі своїми вихідними статусами.

## Параметри та помилки

| Аргумент | Призначення |
| --- | --- |
| `--catalog` | Шлях до WDC TRAIN gzip JSONL або FPV offers CSV |
| `--catalog-format wdc\|fpv` | Формат; default `wdc`, також `--format` |
| `--query-id` | ID конкретної пропозиції з каталогу |
| `--candidate-k` | Максимум TF-IDF-кандидатів, default 20 |
| `--top` | Максимум результатів після ранжування, default 5; також `--top-k` |
| `--method fixed\|renorm\|adaptive-corrected\|b10\|ca-b10` | Метод ранжування, default `renorm` |
| `--other-stores-only` | Лише відомі інші магазини; також `--other-sources-only` |
| `--json` | Машинний JSON замість консольного представлення |
| `--pairs` | Старий аргумент тільки для WDC TRAIN, взаємовиключний із `--catalog` |

Ліміти — додатні цілі числа. Якщо `top > candidate_k` або придатних кандидатів менше, результатів буде менше. Ліміти 20/5 обрано для демонстрації, без оптимізації за мітками чи development outer-результатами.

Порожній каталог, невідомий ID, пошкоджений файл, конфліктний повтор ID або невідомий магазин запиту при ввімкненому фільтрі дають повідомлення й exit code 2. Порожня/непредставна назва або відсутність ненульового текстового перетину дають порожню видачу. Випадкові товари для заповнення top-K не додаються.

При створенні рушія індекс назв і представлення Fixed, Renormalization та CA-B10 будуються на каталозі без міток. Історична B10 і Adaptive corrected v1 використовують свої TRAIN-fitted представлення для скорингу. Повторні запити до того самого рушія використовують уже побудовані компоненти.

```python
from product_catalog import load_fpv_catalog
from search_system import SearchEngine

catalog = load_fpv_catalog("data/external/fpv_motors/fpv_motors_offers_pilot.csv")
engine = SearchEngine(catalog, method="renorm")
candidates = engine.retrieve("FP04", candidate_k=20, other_sources_only=True)
results = engine.search("FP04", candidate_k=20, top_k=5, other_sources_only=True)
```

## Навчений режим B10

B10 ранжує той самий TF-IDF-пул за чотирма подібностями, чотирма бітами доступності та двома взаємодіями подібності назви з відсутністю опису або бренду. Renormalization розподіляє фіксовані бюджети між доступними групами та використовує TF-IDF поточного каталогу. B10 використовує зафіксовані TRAIN-IDF, коефіцієнти й порядок десяти ознак. Оцінка відповідності впорядковує видачу цього методу. Абсолютні оцінки різних методів можуть мати різні шкали, а зовнішнє калібрування B10 не встановлено. У JSON зберігається чинне поле `similarity_score`. [Модель і схема](wdc_adaptive_lr.md) · [Наскрізне оцінювання](wdc_search_adaptive_lr.md)

CLI і вебзастосунок за замовчуванням читають `results/wdc_adaptive_lr/adaptive_lr.joblib` відносно кореня репозиторію. `B10_BUNDLE_PATH` приймає локальний абсолютний шлях або шлях від кореня. Обидва варіанти вимагають того самого SHA-256 `1bcc7205befbf8b68b25503c35615ad70d6813dac114d294f163fd094fc1552b` і середовища з зафіксованими версіями. За недоступної моделі CLI завершується з кодом 2, а вебформа пояснює причину. Прямий запит `method=b10` повертає HTTP 400. [Loader](../../adaptive_lr_runtime.py) · [Фіксація залежностей](../../requirements-lock.txt)

```powershell
# Необов'язкове перевизначення розташування перевіреного пакета
$env:B10_BUNDLE_PATH = 'results/wdc_adaptive_lr/adaptive_lr.joblib'
.\.venv\Scripts\python.exe -B -X utf8 search_cli.py --catalog-format fpv --catalog data/external/fpv_motors/fpv_motors_offers_pilot.csv --query-id PH09 --method b10 --other-sources-only --top 3 --json
```

Для відтворення артефакту використайте історичний TRAIN, frozen v1 та чистий checkout реалізації Task 9.2 `c7a8e7d6c1f548abff6187bb2810b83aeff71fea`. Команда потребує порожнього місця призначення. Якщо типова директорія вже існує, задайте нову через `--out-dir`, а потім укажіть отриманий пакет через `B10_BUNDLE_PATH`. [Вхідні файли, середовище та SHA Task 9.2](wdc_adaptive_lr.md#full-train-fit-і-відтворюваність)

```powershell
.\.venv\Scripts\python.exe -B -X utf8 run_adaptive_lr.py --out-dir results/wdc_adaptive_lr
Get-FileHash -Algorithm SHA256 results/wdc_adaptive_lr/adaptive_lr.joblib
```

Для B10 виміряно пошук відомих відповідностей на раніше використаному WDC seen-validation. Перенесення на інші товарні категорії, мови й каталоги потребує незалежної перевірки. FPV перевірено як функціональний сценарій, без оцінювання якості ранжування. [Межі інтерпретації Task 9.3](wdc_search_adaptive_lr.md#межі-інтерпретації)

## Catalog-Adaptive B10

`ca-b10` використовує десять ознак у порядку B10 і коефіцієнти CA-B10 з Task 12.1. У цьому методі TF-IDF для подібності назв і описів походить із поточного каталогу. Вебзастосунок створює ці представлення для вбудованих і користувацьких каталогів під час побудови їхніх знімків. Історична `b10` має окремий пакет і лишається доступною.

```powershell
$env:CA_B10_BUNDLE_PATH = 'results/wdc_catalog_adaptive_lr/catalog_lr.joblib'
.\.venv\Scripts\python.exe -B -X utf8 search_cli.py --catalog-format fpv --catalog data/external/fpv_motors/fpv_motors_offers_pilot.csv --query-id PH09 --method ca-b10 --other-sources-only --top 3 --json
```

Змінна середовища необов'язкова для типового шляху. Невдала перевірка пакета дає exit code 2 без JSON. У вебі форма показує причину недоступності методу, а прямий запит до недоступного методу відхиляється. Поле `similarity_score` зберігає контракт. Оцінка відповідності ранжує кандидатів у межах методу. [Перевірка цілісності й демонстрація](ca_b10_integration.md)

## Збережені реальні демонстрації

| Каталог / метод | Пропозицій | Кандидатів | Результатів | ID найвищого score |
| --- | ---: | ---: | ---: | --- |
| WDC / Renormalization | 1000 | 20 | 5 | 84668470 |
| WDC / Fixed | 1000 | 20 | 5 | 84668470 |
| FPV / Renormalization | 32 | 20 | 5 | DR01 |
| FPV / Fixed | 32 | 20 | 5 | DR01 |

- [WDC Renormalization, консоль](wdc_renorm_demo.txt) / [JSON](wdc_renorm_demo.json), [WDC Fixed](wdc_fixed_demo.txt) / [JSON](wdc_fixed_demo.json).
- [FPV Renormalization, консоль](fpv_renorm_demo.txt) / [JSON](fpv_renorm_demo.json), [FPV Fixed](fpv_fixed_demo.txt) / [JSON](fpv_fixed_demo.json).
- [Маніфест](demo_manifest.json): точні команди, хеші двох джерел, правила вибору запитів.
- [Перевірка pipeline](pipeline_validation.json): тести, звіряння демонстрацій і незмінності історичних файлів.

Для FP04 найвище ранжується DR01 із Drono Store: `similarity_score=0.927338`, `retrieval_score=0.911767` у Renormalization. Це оцінки алгоритмів, не ймовірність або підтверджена правильна відповідність. URL та назва походять із CSV; вебсторінка під час пошуку не перевіряється.

Різницю етапів видно на WDC: 61195551 має retrieval score приблизно 0.721782, а 84668470 — 0.503881; після багатоканального ранжування 84668470 має вищий similarity score і стає першим результатом. Retrieval використовує лише назви; matching оцінює вже відібрані пари за чотирма наявними similarities. Правильність нового порядку без еталонної перевірки не встановлюється.

## Користувацькі каталоги у вебі

Для вебуправління каталогами відкрийте «Каталоги» на локальному сервері з одним worker. Укажіть за потреби `USER_CATALOG_DB_PATH` і `WEB_LOCAL_PORT` перед запуском. Імпортуйте CSV або JSON, виберіть пропозицію за назвою або точним зовнішнім ID і виконайте пошук. Після оновлення каталогу посилання на порівняння зі старої ревізії веде до 409 із переходом до актуальних результатів. [Налаштування запуску](../../README.md#локальний-вебінтерфейс) · [Канонічний імпорт](user_catalog_import.md)

```powershell
$env:USER_CATALOG_DB_PATH = 'data/user_catalogs/demo.sqlite3'
$env:WEB_LOCAL_PORT = '8001'
.\.venv\Scripts\python.exe -m uvicorn web_app:app --host 127.0.0.1 --port 8001 --workers 1
```

## Автоматизовані перевірки

Для перевірки каталогів, frozen-скорерів, конкурентності та відновлення зі SQLite запустіть `.\.venv\Scripts\python.exe -B -m pytest -q tests/test_web_catalogs.py`.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
```

Історичний звіт ранньої перевірки пошукового конвеєра, який зафіксував 432 успішні тести на Python 3.12.10, доступний разом із контрольними сумами. [Історичний звіт](pipeline_validation.json)

Для відтворення Task 10.3 потрібні локальні демонстраційні файли FPV і WDC validation та обидва перевірені frozen bundle. Команда нижче створює тимчасові SQLite і запускає один локальний Uvicorn. Запускайте прогони послідовно за подібного навантаження на ПК.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 benchmark_user_catalogs.py --output tmp/task103-primary.json
.\.venv\Scripts\python.exe -B -X utf8 benchmark_user_catalogs.py --output tmp/task103-repeat.json --reference tmp/task103-primary.json
```

`--reference` звіряє хеші синтетичних входів, вибір запитів, результати пошуку й ресурсні статуси. Часи та working set порівнюються описово. [Методика й результати](system_performance.md)

## Реалізовані можливості й обмеження

Вебзастосунок відкриває демонстраційні FPV/WDC та власні каталоги зі SQLite. Веб і CLI використовують наявний TF-IDF retrieval, Fixed/Renormalization, фільтр джерел і перевірені локальні frozen-скорери. Користувацькі імпорти приймають канонічні CSV/JSON. Зовнішні ID та технічні характеристики відображаються як метадані.

Пошук обмежений наявними пропозиціями обраного каталогу. Пропуски назв обмежують відбір, а ранжування працює з отриманим пулом. Для користувацьких каталогів застосовано початкові ресурсні ліміти. Дослідницькі результати для підтверджених відповідностей WDC validation наведено окремо. [Оцінювання WDC validation](wdc_frozen_logistic.md) · [Ліміти імпорту](user_catalog_import.md#ліміти-й-статуси)
