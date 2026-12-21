# Поиск изменений на спутниковых снимках (LEVIR-CD)

Лабораторная работа: бинарная сегментация появившихся и исчезнувших зданий
по двум разновременным спутниковым снимкам. Используется **Siamese U-Net**
с общим энкодером для снимков «до» и «после».

## Датасет

Официальная страница: <https://justchenhao.github.io/LEVIR/>

LEVIR-CD содержит 637 пар снимков 1024×1024. Датасет в репозиторий не входит.
Скачайте его и распакуйте в `data/raw/LEVIR-CD` так, чтобы получилась структура:

```text
data/raw/LEVIR-CD/
├── train/{A, B, label}
├── val/{A, B, label}
└── test/{A, B, label}
```

Если Google Drive недоступен, можно использовать зеркало
[Hugging Face](https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD).

## Подготовка данных

Каждый снимок 1024×1024 режется на 16 фрагментов 256×256, из которых
детерминированно выбираются 8. Итог: **5096 пар** — 3560 train, 512 val, 1024 test.

```bash
python src/prepare_data.py --config configs/siamese_unet.yaml
```

## Установка

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Обучение

```bash
python src/train.py --config configs/siamese_unet.yaml
```

Параметры: 30 эпох, batch size 8, AdamW, lr 1e-3, BCE + Dice Loss, AMP.
Лучшая модель сохраняется в `weights/best_model.pth`.

## Оценка

```bash
python src/evaluate.py \
  --config configs/siamese_unet.yaml \
  --checkpoint weights/best_model.pth
```

Метрики на тесте (порог 0.5):

| Precision | Recall | F1 | IoU | Accuracy |
|---:|---:|---:|---:|---:|
| 0.8707 | 0.8741 | 0.8724 | 0.7737 | 0.9859 |

Полная таблица — в `outputs/metrics.csv`.

## Инференс

```bash
python src/predict.py \
  --config configs/siamese_unet.yaml \
  --checkpoint weights/best_model.pth \
  --split test --num 8
```

Примеры сохраняются в `results/predictions/test/`.

![Пример предсказания](results/predictions/test/test_118_tile01.png)

## Веса

Обученные веса включены в репозиторий:
[`weights/best_model.pth`](weights/best_model.pth).

## Структура

- `src/prepare_data.py` — нарезка снимков на фрагменты;
- `src/model.py` — архитектура Siamese U-Net;
- `src/train.py` — обучение;
- `src/evaluate.py` — расчёт метрик;
- `src/predict.py` — инференс и визуализация;
- `configs/siamese_unet.yaml` — конфигурация эксперимента.
