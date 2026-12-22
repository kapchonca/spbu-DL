# ДЗ 2. Агрегация асессорских оценок

Решение — ноутбук [`hw2_crowd_aggregation.ipynb`](hw2_crowd_aggregation.ipynb) (сохранён с результатами выполнения).

## Что внутри

| Файл | Что делает |
|---|---|
| `hw2_crowd_aggregation.ipynb` | данные, статистики, сравнение методов, выводы |
| `crowd_utils/generation.py` | генератор синтетических оценок релевантности |
| `crowd_utils/statistics.py` | статистики датасета (активность, точность, согласие, alpha Криппендорфа) |
| `crowd_utils/aggregation.py` | Majority Vote, Weighted Majority Vote, Dawid–Skene (EM) |
| `crowd_utils/experiments.py` | протокол оценки качества: контроль/тест, перекрытие, seed |
| `crowd_utils/plots.py` | графики |
| `tests/test_aggregation.py` | тесты методов, сверка Dawid–Skene и alpha с crowd-kit |

Реальный датасет — Toloka Relevance 2 (Яндекс, 2016). Он скачивается автоматически через `crowdkit.datasets.load_dataset` в папку `data/` (≈ 2.8 МБ, md5 проверяется). В git он не попадает.

## Как запустить

Нужен Python 3.12 и интернет (для скачивания датасета).

```bash
cd hw2_crowd_aggregation
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest                           # 11 тестов, около 10 секунд
jupyter nbconvert --to notebook --execute --inplace hw2_crowd_aggregation.ipynb
```

Полный прогон ноутбука занял у меня 3–6 минут на 3 ядрах CPU. Дольше всего идут 5 прогонов всех методов на relevance-2.

Проверка стиля:

```bash
flake8 crowd_utils tests
nbqa flake8 hw2_crowd_aggregation.ipynb
```

## Результаты

Accuracy при перекрытии 5 (среднее ± стандартное отклонение: 10 генераций синтетики, 5 разбиений эталона relevance-2 на контроль и тест):

| Метод | Синтетика | relevance-2 |
|---|---|---|
| Majority Vote | 0.792 ± 0.004 | 0.772 ± 0.003 |
| WMV, веса по согласию с другими | 0.804 ± 0.005 | 0.786 ± 0.003 |
| WMV, веса по контрольным заданиям | 0.797 ± 0.005 | 0.790 ± 0.003 |
| Dawid–Skene | 0.825 ± 0.004 | 0.810 ± 0.004 |
| Dawid–Skene + контрольные задания | 0.828 ± 0.004 | 0.818 ± 0.004 |

Главное:
- синтетика повторяет relevance-2 по статистикам, которые не подгонялись (активность, согласие, точность MV), и методы ведут себя на ней так же;
- Dawid–Skene лучше MV на 3.3–3.8 п. п., в основном за счёт нерелевантных документов: толпа слишком часто ставит «релевантно», а DS это учитывает;
- DS + контрольные задания с 3 оценками на задачу не хуже MV с 5;
- потолок качества задают трудные задачи, на которых ошибается большинство: без них DS на синтетике даёт 0.99 вместо 0.82.

Подробности и графики — в ноутбуке.
