# Ежедневный сбор размеченных капч в один датасет (ПК).
# Запуск: powershell -ExecutionPolicy Bypass -File scripts\collect_dataset_pc.ps1
$py = 'C:\hh-captcha-ocr\.venv-ocr\Scripts\python.exe'
$script = 'C:\hh-captcha-ocr\src\collect_dataset.py'
$panel = 'D:\hh-applicant-tool\config\panel-jobs\captcha-dataset'
$out = 'C:\hh-captcha-ocr\data\collected'
& $py $script --from $panel --out $out --strict *> 'C:\hh-captcha-ocr\collect.log'
Get-Content 'C:\hh-captcha-ocr\collect.log' -Tail 5
