# Проверка сборки расширения

Сборки Windows x64, MSVC 14.52, Almond Build, локальный кеш Conan, флаг --offline. [Хеши 16 исполняемых файлов и диагностика по правилам](spectral-regression.json). Для каждого сочетания profile и target из файла выполнить из корня проекта в PowerShell 7

```powershell
$matrix = Get-Content docs/spectral-regression.json -Raw | ConvertFrom-Json
foreach ($r in $matrix.profiles) {
    almond build project --profile $r.profile --offline --non-interactive --format human --target $r.target -- -j 2
    if ($LASTEXITCODE) {throw $r.target}
    $exe = "./build/almond/xmake/profile-$($r.profile)/artifacts/bin/$($r.target).exe"
    if ($r.mode -eq 'executable') {
        & $exe
        if ($LASTEXITCODE) {throw $exe}
    }
}
```

Сначала подготовить [изолированные зависимости сравнения](spectral-providers.md). Пример внешнего сравнения SH требует локальных исходников только при вызове compare-sh.ps1. В сгенерированных xmake.lua проверенных профилей путей в REFERENCE нет. Оба файла MikkTSpace побайтово совпадают с закреплёнными исходниками. Новые схемы обмена вынесены в отдельные описания. Глобальные настройки расположения данных не менялись. В обоих профилях GPU прошли проверки прежних форматов, в том числе диагонального формата камеры.

| Группа | Проверка | Результат |
|---|---|---|
| debug | Предметные, численные тесты, GA и графический пример | 4 кода 0 |
| debug-tests | GoogleTest, snitch, FakeIt | 3 кода 0 |
| debug-eigen | Eigen и предметные тесты | 2 кода 0 |
| release-spectral-compare | Предметные тесты с pocketfft | Код 0 |
| debug-gpu, release-gpu-compare | Сравнения и адаптеры с ключом --offline после пути пакета | 2 кода 0 |
| release-batch, release-benchmarks | Google Benchmark с фильтрами ^lab/xyz/f32/strict/soa/public/257/real_time$ и ^ad/camera/point/real_time$, Catch2 [benchmark] с 5 повторами | 4 кода 0 |
| debug-gpu, release-gpu | Vulkan с валидацией и слоями SDK на Intel UHD | По 69 238 обычных сравнений, 12 452 результата дифференцирования камеры отдельно |

Во время сборки release-batch был тайм-аут xmake. Повтор с двумя заданиями прошёл. Аппаратные измерения используют отдельные сценарии и команды из [инструкции для устройства](device-fourier.md). Наблюдение strict-fma недоступно и не используется как условие прохождения численных сравнений.

Для статической проверки после подготовки сравнений SH и VkFFT запустить `./tools/spectral/quality.ps1`. Для автономного эталона Sobol нужны заголовки Boost.Random из профиля debug-multiprecision или путь через -BoostInclude. Скрипт берёт собственные изменённые C++ файлы от исходной ревизии, запускает clang-format --dry-run --Werror и clang-tidy в режиме драйвера cl с C++23. В LLVM 23.1.0 прошли форматирование 263 файлов и анализ 131 единицы трансляции без ошибок по текущему .clang-tidy. Используется общий набор путей к заголовкам, это проверка исходников без перебора всех конфигураций препроцессора. Заголовки проверяются через включающие их единицы. В 15 138 уникальных строках предупреждений, включая транзитивные заголовки, самые частые темы — длина имён, фигурные скобки и границы индексирования. Нулевое число предупреждений не достигнуто. Список по правилам приведён в JSON. В ходе проверки исправлены неявное расширение произведений, сужения значений и извлечение представления через бросающий value в noexcept-пути DCT. `git diff --check` прошёл.
