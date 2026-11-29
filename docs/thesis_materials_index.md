# Матеріали магістерської роботи

Для тексту, таблиць і захисту використовуйте [експериментальне узагальнення](thesis_experimental_synthesis.md). Повну точність чисел, знаменники й provenance зберігають машинні підсумки, на які посилаються звіти.

## Протоколи й результати

| Матеріал | Джерело | Що виміряно |
|---|---|---|
| Історичний WDC pairwise TEST | [Звіт](final_evaluation/test_results.md), [метрики CSV](final_evaluation/test_metrics.csv), [відтворення](final_evaluation/reproducibility.md) | Precision, Recall і F1 шести методів на 4 500 наперед заданих парах і фіксованих порогах |
| Історичне маскування пар | [Методика й графіки](final_evaluation/missingness_analysis.md), [агрегати CSV](final_evaluation/missingness_summary.csv) | Стійкість класифікації вже сформованих пар до пропусків за 0–50% і трьома seeds |
| WDC seen-validation | [Наскрізний baseline](search_system/wdc_validation_search.md), [JSON](search_system/wdc_validation_search_summary.json) | Candidate Recall@20, Hit@1/5 і MRR@5 на 1 000 запитах. TRAIN і validation мають спільні кластери |
| WDC seen-validation з пропусками | [Маскування каталогу](search_system/wdc_missingness.md), [JSON](search_system/wdc_missingness_summary.json) | Модельовані пропуски до індексації. Спільні пули, окремий аналіз втрат retrieval і ranking |
| Історична B10 та контрольні A8/A10 | [Фіксація TRAIN-моделі](search_system/wdc_adaptive_lr.md), [WDC seen-validation](search_system/wdc_search_adaptive_lr.md), [перше зовнішнє оцінювання Abt-Buy](search_system/abt_buy_evaluation.md) | Внесок доступності ознак і аугментації. Abt-Buy згодом використано для діагностики історичної B10 |
| CA-B10 та контроль Medium-B10 | [Протокол](search_system/catalog_adaptive_lr_protocol.md), [WDC unseen-development](search_system/catalog_adaptive_lr_development.md), [JSON і fitted coefficients](search_system/catalog_adaptive_lr_development_summary.json) | Clean і три маски на кластерах, відокремлених від TRAIN і seen-validation |
| Зовнішня перевірка зафіксованих CA-конфігурацій | [Amazon-Google](search_system/catalog_adaptive_lr_external.md), [JSON](search_system/catalog_adaptive_lr_external_summary.json) | Наскрізні метрики й контрасти за підтвердженими відповідностями |
| Oracle та гібриди | [Розвідка WDC development](search_system/hybrid_catalog_adaptive_development.md), [JSON](search_system/hybrid_catalog_adaptive_development_summary.json) | Взаємодоповнюваність порядків, пороги допуску й групована перевірка |
| Зафіксована H-RRF35 та повторне використання зовнішніх даних | [Abt-Buy і Amazon-Google](search_system/hybrid_catalog_adaptive_external.md), [підсумок повної точності](search_system/hybrid_catalog_adaptive_external_summary.json) | Спільні пули, порівняння CA-B10 на Abt-Buy і окремий bootstrap контрасту H-RRF35 − Renormalization |
| Перевірка джерел і розмітки | [Abt-Buy](search_system/abt_buy_dataset.md), [Amazon-Google](search_system/amazon_google_dataset.md), [Walmart-Amazon](search_system/walmart_amazon_dataset.md), [FPV](data_audit.md) | Походження каталогів, qrels та обмеження. На Walmart-Amazon проведено аудит даних. FPV використовувався для функціональної демонстрації |

## Програмна частина й захист

| Матеріал | Джерело |
|---|---|
| Вимоги та їхня перевірка | [Технічне завдання](technical_specification.md), [матриця функціональних вимог](search_system/requirements_matrix.md) |
| Архітектура | [Компоненти](search_system/architecture.md), [SearchEngine](../search_system.py), [CLI](../search_cli.py), [FastAPI](../web_app.py), [знімки каталогів](../web_catalogs.py) |
| Встановлення і демонстрація | [Windows і запуск](../README.md#локальний-вебінтерфейс), [CLI та контракти](search_system/usage.md), [демонстрація CA-B10](search_system/ca_b10_integration.md#демонстрація), [шаблони імпорту](search_system/templates/) |
| Цілісність і числова сумісність | [Прикладний loader CA-B10](../ca_b10_runtime.py), [перевірка паритету](../tests/check_ca_b10_parity.py), [історичний preflight](search_system/frozen_v1_reproducibility.md) |
| Веб та ресурси | [Аудит демонстраційних сценаріїв](search_system/demo_readiness.md), [вимірювання Task 10.3](search_system/system_performance.md), [фінальна перевірка п’яти методів](search_system/ca_b10_integration.md) |

Прикладні режими включають Fixed Weighted, типову Renormalization, Adaptive corrected v1, історичну B10 та основний запропонований навчений метод CA-B10. Дослідницькі Medium-B10, CA-A4/A8/A10 і H-RRF35 потрібні для пояснення експериментальних контролів. Функціональна перевірка точності обчислень і ресурсні вимірювання описують поведінку програми. Якість пошуку встановлюють окремі протоколи з qrels.
