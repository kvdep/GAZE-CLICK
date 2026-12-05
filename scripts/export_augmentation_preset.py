"""Export the reviewed notebook preset as training JSON and reference tables."""
import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
data = json.loads((root / "mvp/gaze_pipeline/augmentation_preset.json").read_text(encoding="utf-8"))
rows = [
    {
        "name": item["name"],
        "enabled": item["enabled"],
        "p": item["p"],
        "params": json.dumps(item["params"], ensure_ascii=False, sort_keys=True),
    }
    for item in data["configs"]
]
csv_path = root / "docs/augmentation/assets/training_augmentation_preset.csv"
csv_path.parent.mkdir(parents=True, exist_ok=True)
with csv_path.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

tick = chr(96)
lines = [
    "# Рекомендуемый стартовый пресет для оценки направления взгляда",
    "",
    "Этот файл и CSV экспортируются из JSON пресета обучения. Параметры сверены с API Albumentations 2.0.8 и документацией преобразований. Значения являются консервативной отправной точкой; эксперимент на отложенных реальных видео не выполнен, поэтому численно оптимальными их считать нельзя.",
    "",
    f"Одновременно выбирается не более **{data['max_transforms']}** операций. Включённые операции проходят независимый отбор с собственным значением p. Затем выбранные операции применяются с p=1.0. Значение p в этом конфиге означает вероятность отбора операции для одного обучающего примера.",
    "",
    "Пресет включает только изменения, которые не требуют менять целевое направление взгляда: умеренные изменения света и цвета, монохромный режим, шум, размытие, уменьшение разрешения и сжатие. Сдвиг и изменение масштаба кропа включены без поворота.",
    "",
    f"Всего операций: **{len(rows)}**; включено: **{sum(row['enabled'] for row in rows)}**. Отключённые операции сохранены для индивидуального просмотра и имеют p=0.",
    "",
    "| Операция | Включена | p отбора | Параметры |",
    "| --- | --- | ---: | --- |",
]
for row in rows:
    enabled = "да" if row["enabled"] else "нет"
    lines.append(
        f"| {tick}{row['name']}{tick} | {enabled} | {row['p']} | "
        f"{tick}{row['params']}{tick} |"
    )
(root / "docs/augmentation/training_preset.md").write_text(
    "\n".join(lines) + "\n", encoding="utf-8"
)
print("preset rows", len(rows), "enabled", sum(row["enabled"] for row in rows))
