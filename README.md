# Глубокое обучение · Домашние задания

В ноутбуках сохранены результаты экспериментов, графики и выводы.

## ДЗ 1. Псевдолейблинг

Найти датасет и согласовать его с преподавателем. Обучить нейросети как минимум двух разных архитектур, применив итеративную аугментацию, постепенную разморозку слоёв с адаптивной скоростью обучения и псевдолейблинг.

[MobileNetV4 и ViT-Tiny на EuroSAT](https://github.com/kapchonca/spbu-DL/blob/hw1_pseudolabeling/hw1_pseudolabeling/hw1_eurosat.ipynb) · [Запуск на CPU и GPU](https://github.com/kapchonca/spbu-DL/blob/hw1_pseudolabeling/hw1_pseudolabeling/README.md)

## ДЗ 2. Агрегация асессорских оценок

Найти или сгенерировать датасет асессорских оценок. Рассчитать статистики и объяснить, чем они похожи на статистики реальных данных. Применить Majority Vote, Weighted Majority Vote и Dawid–Skene, сравнить качество и сделать выводы.

[Сравнение методов на Relevance-2 и синтетических данных](https://github.com/kapchonca/spbu-DL/blob/hw2_crowd_aggregation/hw2_crowd_aggregation/hw2_crowd_aggregation.ipynb) · [Запуск и тесты](https://github.com/kapchonca/spbu-DL/blob/hw2_crowd_aggregation/hw2_crowd_aggregation/README.md)

## ДЗ 3. Квантизация векторов

Применить Product, Additive и Tree Quantization к каждому из трёх наборов данных.

- Случайные векторы.
- Эмбеддинги слов или текстов, которые по построению должны хорошо кластеризоваться.
- Случайно выбранные центры кластеров с добавлением случайного шума.

Для каждого метода на каждом датасете посчитать ошибку представления и сделать выводы.

[Основной эксперимент](https://github.com/kapchonca/spbu-DL/blob/hw3_vector_quantization/hw3_vector_quantization/quantization.ipynb) · [Влияние размера обучающей выборки](https://github.com/kapchonca/spbu-DL/blob/hw3_vector_quantization/hw3_vector_quantization/train_size.ipynb) · [Запуск и тесты](https://github.com/kapchonca/spbu-DL/blob/hw3_vector_quantization/hw3_vector_quantization/README.md)

## ДЗ 4. Оптимизация разметки данных с помощью LLM

Выбрать задачу разметки и проверить, как на качество и расход токенов влияют запрос на английском языке, обвязки вроде Ponytail, использование лимитов в часы низкой нагрузки, выбор модели по соотношению цены и качества и автоматическая настройка промптов с помощью GEPA. Дополнительно можно исследовать другие обвязки и способы оптимизации.

Сравнить варианты на небольшом бенчмарке, размеченном вручную. Для каждого варианта измерить время, качество и расход токенов. Определить, какие изменения дали наибольший эффект.

[Классификация обращений в банк на BANKING77](https://github.com/kapchonca/spbu-DL/blob/hw4_llm_labeling/hw4_llm_labeling/hw4_llm_labeling.ipynb) · [Бенчмарк](https://github.com/kapchonca/spbu-DL/blob/hw4_llm_labeling/hw4_llm_labeling/benchmark.csv) · [Замеры](https://github.com/kapchonca/spbu-DL/blob/hw4_llm_labeling/hw4_llm_labeling/measurements.json)

## Как запустить

Для каждой работы создайте отдельное окружение с Python 3.12 в её каталоге. Ниже приведён пример запуска ДЗ 2 из корня репозитория.

```bash
cd hw2_crowd_aggregation
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
jupyter notebook hw2_crowd_aggregation.ipynb
```

В Jupyter выберите **Run All**. Тесты через `pytest` есть в ДЗ 2 и 3. При первом запуске ДЗ 1–3 потребуется интернет для загрузки данных или весов моделей.

В ДЗ 4 по умолчанию `rerun = False`. Для пересчёта метрик по сохранённым ответам достаточно установить `python -m pip install notebook numpy pandas matplotlib` и открыть ноутбук из папки `hw4_llm_labeling`. Для повторного запуска моделей установите зависимости из [requirements.txt](https://github.com/kapchonca/spbu-DL/blob/hw4_llm_labeling/hw4_llm_labeling/requirements.txt) и включите `rerun = True`. Подробности приведены в первой ячейке.
