# Обучение на hh-pc (Windows, RTX 3060): генерация синтетики + тренировка.
# Запуск:  powershell -ExecutionPolicy Bypass -File scripts\run_pc.ps1
$ErrorActionPreference = 'Stop'
$root = 'C:\hh-captcha-ocr'
$py = "$root\.venv\Scripts\python.exe"

# словарь для генератора (лежит как .gz, чтобы не гонять 27 МБ)
$gz = "$root\data\words_ru.txt.gz"
if ((Test-Path $gz) -and -not (Test-Path "$root\data\words_ru.txt")) {
    $in = [IO.File]::OpenRead($gz)
    $out = [IO.File]::Create("$root\data\words_ru.txt")
    $g = New-Object IO.Compression.GZipStream($in, [IO.Compression.CompressionMode]::Decompress)
    $g.CopyTo($out); $out.Close(); $g.Close(); $in.Close()
}

if (-not (Test-Path "$root\data\syn_train\images.npy")) {
    & $py "$root\src\prep_synthetic.py" --count 60000 --seed 101 --out "$root\data\syn_train" --workers 6
}
if (-not (Test-Path "$root\data\syn_val\images.npy")) {
    & $py "$root\src\prep_synthetic.py" --count 3000 --seed 202 --out "$root\data\syn_val" --workers 6 --holdout "$root\data\syn_train\words.txt"
}

& $py "$root\src\train.py" --train "$root\data\syn_train" --val "$root\data\syn_val" --out "$root\runs\base" --epochs 30 --batch 128 --device cuda --workers 6
