# Исходные проверки динамики

Исходный снимок `dbea57d`, Windows x64, C++23, профиль MSVC 195 update 2, Windows SDK 10.0.26100.0. Almond Build сообщил 1.0.0-rc.6, Xmake 3.1.2+HEAD.5d21e9daf, Conan 2.34.0. Для повторного прогона нужен заполненный кэш Conan. Команды запускаются из корня в PowerShell 7.

```powershell
almond test run --profile release --filter almond-math-domain-tests --offline
almond build project --target almond-math-gpu-tests --profile release-gpu --offline
./tools/gpu/test.ps1 -Profile release-gpu
```

## CPU

Цель `almond-math-domain-tests` завершилась с кодом 0. В этом снимке `tests/domain_tests.cpp` вызывает проверки одной серией.

| Проверка | Зафиксированное поведение | Результат |
|---|---|---|
| graph_scene | Повторное использование координат при смене плоскостей | Прошла |
| graph_lifetime | Время жизни, представления и освобождение результатов | Прошла |
| subspaces | Проекция, восстановление и сечения рёбер тессеракта | Прошла |
| forward_ad | Вещественные вариации, включая ij+ji | Прошла |
| finite_chains | Условный переход двух карт, прогрев и отдельное наблюдение | Прошла |

## Vulkan Compute

Аппаратный запуск доступен. Slang 2026.24.1, Vulkan SDK 1.3.283.0, цель Vulkan 1.2, SPIRV-Tools v2024.2. Устройство Intel(R) UHD Graphics, UUID `8680a3460c0000000002000000000000`, версия драйвера из отчёта 1661876. Статус `hardware`, 69 250 проверок во всей исходной серии. В TSV для `variation` и `variation-value` получено 384 записи без отказов. Это 64 пробы выбора и двух координат для каждого из source и ir. Контроль в `tests/gpu/sampling_cases.cpp` использует младший бит sample_word(17,i,1,2) и независимое вычисление синуса либо инверсии точки (1.25,−0.625).

Локальный отчёт `build/gpu/reports/release-gpu-20261222T1255204148.json`, SHA-256 манифеста `D23DA102F9D762E60FAE843C42FA1376E291BD06A3827AF3C0DF08EE2FD3788D`. Для повтора откройте JSON, который напечатала последняя команда, и подсчитайте записи его TSV.

```powershell
$report = Get-ChildItem build/gpu/reports/release-gpu-*.json | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
$data = Get-Content -Raw -LiteralPath $report.FullName | ConvertFrom-Json
$cases = @(Select-String -LiteralPath $data.log -Pattern '^case\s+variation(-value)?\s')
if ($data.result -ne 'hardware' -or $cases.Count -ne 384 -or ($cases.Line -match '\s+fail$')) { throw 'Baseline mismatch' }
```

Эта серия покрывает исходный одношаговый пример. Расширенные орбиты, редакторы, измерения отклика и новые шейдеры требуют собственных проверок.
