# Історична frozen Logistic Regression у наскрізному пошуку

На WDC seen-validation small історична LR дала найвище спостережене MRR@5 серед п’яти способів упорядкування, **0.5468333** проти **0.5309000** у Renormalization. Відомий партнер увійшов до Top-1 у 410 запитах і до Top-5 у 793. Для Renormalization ці числа становили 391 та 782. Усі порядки отримали ті самі пули з відомим партнером у 971 із 1 000 запитів. [Повні агрегати](wdc_frozen_logistic_summary.json)

## Протокол

Застосовано перевірений WDC validation small. Каталог має 1 000 пропозицій у 500 кластерах. Для кожної пари підтверджено два спрямовані запити. Використано ті самі qrels, що й у Task 6.3, та `candidate_k=20`, `top_k=5`, `other_sources_only=False`. Retriever виключає сам запит. Для кожного запиту формується один пул, який передається всім чотирьом ранжувальникам. TF-IDF оцінюється за вихідним порядком цього пулу. Рівні оцінки ранжувальника розв’язуються за retrieval score за спаданням і далі за ID. [Task 6.3](wdc_validation_search.md) · [Evaluator](../../search_evaluation.py) · [Порядок сортування](../../search_system.py)

Frozen LR використовує оцінку позитивного класу без порога класифікації. Для неї разом з estimator завантажується оригінальний TRAIN-fitted extractor. Loader перевіряє довірену конфігурацію, версії середовища, хеш scoring-коду, SHA тих самих байтів bundle, які десеріалізуються, та fitted-метадані. Вони охоплюють порядок восьми ознак, словники, IDF, коефіцієнти, перехоплення, класи та параметри LR. Під час завантаження і циклу запитів діє заборона `fit`. Каталогові TF-IDF для retrieval, Fixed і Renormalization будуються під час ініціалізації рушіїв. [Loader](../../frozen_v1_runtime.py) · [Frozen-конфігурація](../final_method/frozen_configuration.json) · [Runner](../../run_search_logistic.py)

## Метрики

Основні метрики обчислено за всіма 1 000 запитами. Для умовного MRR@5 знаменник становить 971 запит із відомим партнером у пулі. Позиції 6–20 дають нуль і в умовному показнику.

| Метод | Candidate Recall@20 | Hit@1 | Hit@5 | MRR@5 | Умовний MRR@5 | Поза пулом | У пулі поза Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.971 | 0.351 | 0.758 | 0.4950833 | 0.5098696 | 29 | 213 |
| Fixed Weighted | 0.971 | 0.379 | 0.769 | 0.5177833 | 0.5332475 | 29 | 202 |
| Renormalization | 0.971 | 0.391 | 0.782 | 0.5309000 | 0.5467559 | 29 | 189 |
| Frozen Adaptive corrected v1 | 0.971 | 0.377 | 0.758 | 0.5144667 | 0.5298318 | 29 | 213 |
| Frozen Logistic Regression | 0.971 | 0.410 | 0.793 | 0.5468333 | 0.5631651 | 29 | 178 |

### Парні порівняння

Позиції порівняно за 971 запитом зі збігом у пулі. Абсолютні різниці основних метрик включають 29 промахів retrieval. Спочатку різницю усереднено для двох напрямів кожного товарного кластера, потім для 500 кластерів. Умовна різниця MRR перерахована для спільних 971 запиту. Статистичну значущість не оцінювали. [Підрахунок](../../run_search_logistic.py) · [Повна точність](wdc_frozen_logistic_summary.json)

| LR мінус | Вище / так само / нижче | Увійшли / вибули Top-1 | Увійшли / вибули Top-5 | Δ Recall@20 | Δ Hit@1 | Δ Hit@5 | Δ MRR@5 | Δ умовного MRR@5 |
|---|---|---|---|---:|---:|---:|---:|---:|
| TF-IDF | 278 / 533 / 160 | 90 / 31 | 70 / 35 | 0 | +0.059 | +0.035 | +0.0517500 | +0.0532956 |
| Renormalization | 195 / 625 / 151 | 47 / 28 | 41 / 30 | 0 | +0.019 | +0.011 | +0.0159333 | +0.0164092 |

Renormalization використовує каталогові ознаки, frozen LR — TRAIN-fitted. Таблиця порівнює пошукові режими на спільних пулах. Щоб встановити окремий внесок формули, потрібен експеримент зі спільним extractor. WDC validation уже використовувався раніше і має 500 спільних кластерів з TRAIN за відсутності спільних offer ID. Тут виміряно пошук підтверджених відповідностей. Релевантність інших записів, перенос на нові сутності й зовнішнє калібрування оцінки LR потребують окремої перевірки. Історичний парний TEST має іншу одиницю оцінки та інші метрики. [Аудит WDC](../validation_data_audit.json) · [Парний TEST](../final_evaluation/test_results.md)

## Відтворення

Прогони виконано з чистого checkout `ddc28c28eba4185473d65a8d1e8fb12cf9fe9b49` з Python 3.12.10, NumPy 2.5.4, SciPy 1.18.1, pandas 2.3.3, scikit-learn 1.9.1 і joblib 1.6.0. Потрібні локальні validation small та офіційний bundle v1 за задокументованими шляхами. Кожен запуск потребує нової директорії. Команди виконуються з кореня репозиторію. [Середовище й артефакти](frozen_v1_reproducibility.md)

```powershell
.\.venv\Scripts\python.exe -B -X utf8 run_search_logistic.py --out-dir results/wdc_frozen_logistic
.\.venv\Scripts\python.exe -B -X utf8 run_search_logistic.py --out-dir results/wdc_frozen_logistic_replay
Get-FileHash -Algorithm SHA256 results/wdc_frozen_logistic/summary.json, results/wdc_frozen_logistic/per_query.jsonl
Get-FileHash -Algorithm SHA256 results/wdc_frozen_logistic_replay/summary.json, results/wdc_frozen_logistic_replay/per_query.jsonl
```

Для чотирьох попередніх методів звірено історичну канонічну проєкцію JSONL і повні незакруглені метрики Task 6.3. Можливі зміни ID або порядку кандидатів змінили б SHA проєкції. Окремий SHA канонічних рядків `[query_id, candidate_ids, retrieval_scores]` звірено з чистим контролем Task 8.2. Також звірено SHA validation, qrels, frozen-конфігурації та bundle. [Маніфест Task 6.3](wdc_validation_search_summary.json) · [Маніфест пулів Task 8.2](wdc_missingness_summary.json)

| Артефакт | SHA-256 |
|---|---|
| Проєкція Task 6.3 | `24724f043a45da228d9361af82fb981fa1a58af370466f70d0698d5aac470106` |
| Пули з retrieval scores | `ad6eb751f7f004a05a3ae1fac02f4362a3a39b49c77936c1da9b2e70f484357a` |
| Локальний `per_query.jsonl` з п'ятьма методами | `ac77bd61f13a344b98d57480014839877c201992b6d9186345136744dd127789` |
| `summary.json` | `2919ae63c53ab85c69cde3865df095838fa0d4733f8194fb67e1faba5ba5429b` |

Обидва файли побайтово збіглися між прогонами. Окремий перерахунок за збереженими порядками підтвердив метрики й переходи через межі Top-1 та Top-5. JSONL з ідентифікаторами пропозицій зберігається локально в `results/`. У JSON-підсумку Git SHA відповідає ревізії виконання. Якщо запустити з пізнішого коміту документації, це поле відобразить нову ревізію. [JSON-підсумок](wdc_frozen_logistic_summary.json)
