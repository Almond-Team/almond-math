# Исходная проверка алгебраических типов

До расширения на ревизии `eecafde73fdcf04bda9368e57dfb275ed4852cf1` команда
`almond test run --profile debug --offline` завершилась успешно. Для целей
`almond-math-domain-tests`, `almond-math-ga-consumers` и `almond-math-graphics-example`
получен код выхода 0. Исходных отказов в этом профиле не обнаружено.

Windows x64, Almond 1.0.0-rc.3, Xmake, MSVC 19.52.37032, SDK 10.0.26100.0.
Параметры из записи зависимостей `core_types.cpp.obj.d` включают
`-MDd -Zi -FS -Od -std:c++23 /EHsc`. Использован текущий кэш сборки.
Это проверка совместимости, время чистой сборки измеряется отдельно.

Для воспроизведения команд из [руководства](development.md) в отдельном каталоге
собран экспорт той же ревизии без исходного дерева REFERENCE. Использованы
локальный кеш Conan и экспортированные ранее фиксированные заголовки для AD.
В JSON каждого запуска совпали списки заявленных и выполненных целей.

| Профиль | Успех | Сравнение с Eigen | Сравнение AD |
| --- | ---: | --- | --- |
| debug | 3/3 | не запускалось | не запускалось |
| debug-eigen | 4/4 | пройдено | не запускалось |
| debug-ad-compare | 7/7 | пройдено | пройдено |

## Размещение FP32 до изменений

Измерено через `sizeof` и `alignof` в отдельной единице трансляции
с заголовками `tensor.hpp`, `ga/models.hpp` и `linalg.hpp`.
Параметры проверки `cl /std:c++latest /EHsc /MDd /Od /utf-8 /Iinclude`.

| Тип | Размер в байтах | Выравнивание в байтах |
| --- | ---: | ---: |
| `linalg::Vec3<float>` | 12 | 4 |
| `linalg::Mat<2,3,float>` | 24 | 4 |
| `linalg::Quat<float>` | 16 | 4 |
| `Tensor<float,Shape<2,3,4>>` | 96 | 4 |
| `ga::DenseMV<ga::Ega3<>>` | 32 | 4 |
| `ga::DenseMV<ga::Pga3<>>` | 64 | 4 |
| `ga::DenseMV<ga::Cga3<>>` | 128 | 4 |

## Матричное действие до обобщения карт

На Intel Core i5-12450H в `release-benchmarks` оба стенда вызывают одну и ту же
функцию `MatrixAction::evaluate` из отдельной единицы трансляции. Результат
для строк (1,2,3) и (4,5,6) и аргумента (7,8,9) равен (50,122).
Одна операция обрабатывает 48 байт матрицы FP64, 24 байта входа и 16 байт
выхода. Это объём полезных данных без учёта повторных обращений и кеша.
Два накопителя с нуля по три шага дают 6 умножений и 6 сложений.

| Стенд | Наблюдение |
| --- | --- |
| Google Benchmark, 5 повторов по 0,05 с минимум | Медиана 2,61 нс, среднее 3,01 нс, стандартное отклонение 0,94 нс по времени выполнения. Медиана CPU 2,66 нс. |
| Catch2 Benchmark, 20 выборок | Среднее 2,62 нс, 5898 итераций на выборку. |

Для оценки стоимости заголовков трижды скомпилирована только `benchmarks/matrix_action.cpp`
в новый объект без PCH. Время процесса компилятора 464, 449 и 450 мс.
Размер COFF 15580 байт, все секции кода `.text$mn` занимают 294 байта.
Тело `evaluate` занимает 67 байт. В дизассемблере видны циклы 2×3 с
`mulsd` и `addsd` без вызовов и обращения к куче. В самом действии
0 динамических выделений и 0 выделенных байт. Аллокации стендов сюда
не включены. Это статическая проверка кода конкретной сборки.
Из-за разброса времени эти числа служат ориентиром для парного сравнения.

Команды для Developer PowerShell x64 из корня проекта

```powershell
almond perf bench run --profile release-benchmarks --target almond-math-google-benchmarks --offline -- '--benchmark_filter=^algebra/matrix_action$' '--benchmark_min_time=0.05s' --benchmark_repetitions=5 --benchmark_report_aggregates_only=true
almond perf bench run --profile release-benchmarks --target almond-math-catch2-benchmarks --offline -- '[algebra]' --benchmark-samples 20 --benchmark-no-analysis
$dir = New-Item -ItemType Directory -Path "build/cost-$([guid]::NewGuid())"
1..3 | ForEach-Object {
    Measure-Command { cl /nologo /std:c++23 /EHsc /Iinclude /DNDEBUG /MD /O2 /c benchmarks/matrix_action.cpp "/Fo$dir/matrix$_.obj" }
}
dumpbin /nologo /summary "$dir/matrix3.obj"
dumpbin /nologo /disasm "$dir/matrix3.obj"
```
