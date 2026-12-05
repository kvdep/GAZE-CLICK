"""Document current source ranges directly from the Python syntax trees."""
import ast
from pathlib import Path

root=Path(__file__).resolve().parents[1]
sources=[
 'mvp/gaze_pipeline/eve_video_training.py',
 'mvp/gaze_pipeline/st_gaze_training.py',
 'mvp/gaze_pipeline/train_eve_peft.py',
 'mvp/gaze_pipeline/augmentation_selection.py',
 'mvp/gaze_pipeline/training_logging.py',
 'mvp/experiments/verify_eve_archive.py',
 'mvp/experiments/extract_eve_training.py',
]
descriptions={
 'EyeNet':'Исходная архитектура EyeNet и четыре независимых состояния GRU.',
 'LowRankAdapter':'Замороженный линейный слой и обучаемая низкоранговая поправка.',
 'load_pretrained_with_adapter':'Строго загружает веса EyeNet и устанавливает адаптер.',
 'pitchyaw_to_vector':'Переводит углы EVE в единичный вектор.',
 'gaze_loss':'Рассчитывает потерю только по действительным меткам.',
 'EVESequence':'Читает синхронизированные окна EVE, их разметку и аугментации.',
 'make_eve_dataset':'Выбирает записи отдельного участника или тренировочные/валидационные папки.',
 'STGazeVideo':'Запускает четыре независимых потока ST-Gaze с предобработкой правого глаза.',
 'load_st_gaze_with_adapter':'Загружает оригинальный ST-Gaze, его веса и адаптер.',
 'train_epoch':'Выполняет обучающие шаги и записывает их фактические результаты в CSV.',
 'evaluate':'Сохраняет прогнозы и ошибки по действительным меткам валидации.',
 'restore_checkpoint':'Восстанавливает веса и состояние оптимизатора с проверкой архитектуры.',
 'main':'Разбирает параметры CLI и запускает общую тренировку.',
 'select_augmentations':'Выбирает операции с вероятностями и ограничением числа.',
 'augment_eye_streams':'Применяет выбранные операции ко всем кадрам каждого потока.',
 'save_preset':'Сохраняет настройки лаборатории для обучения.',
 'load_preset':'Читает настройки аугментаций.',
 'log_event':'Сохраняет событие с временем и использованием памяти.',
 'verify':'Проверяет CRC файлов архива и сохраняет результаты в CSV.',
 'extract':'Извлекает только выбранные файлы EVE и сохраняет отчёт.',
}
lines=['# Карта кода обучения и данных EVE','','Строки определены разбором исходного кода; обновление: `python scripts/export_eve_code_map.py`.','','Запрос: «Сделай ноутбук, в котором ты загрузишь веса моделей / сделаешь архитектуру и загрузишь backbone + поставишь адаптер для peft. Делаем ноутбук уже для обучения.»','','Ноутбук: [video_gaze_peft_training.ipynb](../../mvp/notebooks/video_gaze_peft_training.ipynb).']
for path in sources:
    source=(root/path).read_text(encoding='utf8')
    tree=ast.parse(source)
    lines+=['',f'## [{Path(path).name}](../../{path})','','| Строки | Функция или класс | Назначение |','| --- | --- | --- |']
    for node in tree.body:
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
            lines.append(f'| {node.lineno}–{node.end_lineno} | `{node.name}` | {descriptions.get(node.name,"См. описание в исходном коде.")} |')
(root/'docs/suggestions/eve_code_map.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('mapped modules',len(sources))
