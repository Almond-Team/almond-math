# Фрактальная динамика и многомерная визуализация

Начните с [четырёх оконных примеров](../../examples/fractals/README.md) для просмотра или с [минимальной программы](../../tests/fractals/headers.cpp) для интеграции C++23. [Матрица проверок](coverage.md) задаёт охват и критерии, [отчёт](qualification.md) содержит результаты CPU, Vulkan, графа и окон с исходными повторами.

## Выбор API

| Задача | Точка входа и руководство |
|---|---|
| Выполнить свой шаг, остановиться по условию, сохранить орбиту | [dynamics.hpp](../../include/almond/math/dynamics.hpp), [остановка и снимки](dynamics.md) |
| Выбрать формулу, ловушку, производную или бассейн | [fractals.hpp](../../include/almond/math/fractals.hpp), [формулы](formulas.md) |
| Связать шаги с графом и проверять версию публикации | [graph.hpp](../../include/almond/math/dynamics/graph.hpp), [publication.hpp](../../include/almond/math/dynamics/publication.hpp), [граф](../computation-graph.md) |
| Задать параметры и композицию | [parameters.hpp](../../include/almond/math/fractals/parameters.hpp), [composition.hpp](../../include/almond/math/fractals/composition.hpp), [проверки порядка](../../tests/fractals/composition.cpp) |
| Построить сечение или проекцию, перейти от Mandelbrot к Julia | [реперы, Julibrot и облака](frames.md), [пример без окна](../../examples/fractals/frames.cpp) |
| Работать с гиперкомплексной орбитой | [алгебры и порядок произведения](algebras.md) |
| Построить пространственное поле, пройти лучом, извлечь сетку | [поля и поверхности](spatial.md) |
| Создать аффинную систему, flame, распределение плотности | [цепи, вариации и палитра](flame.md) |
| Генерировать кривые, L-системы и иерархии ячеек | [рекурсия и сечения](recursive.md) |
| Исследовать дискретную карту или поток, оценить рост возмущений | [анализ траекторий](analysis.md) |
| Уйти за пределы разрешающей способности FP64 | [опоры и уточнение](zoom.md) |

```cpp
#include "almond/math/dynamics.hpp"
#include "almond/math/fractals.hpp"

using namespace almond::math;
using C = numbers::Complex<double>;
static_assert(dynamics::iterate(C{0., 1.}, C{}, 1, fractals::Quadratic{}) == C{-1.});
```

У `iterate` фиксированное число переходов. Для классификации используйте `trace`, причину остановки и сохранённый индекс. Исчерпание бюджета не доказывает принадлежность множеству. Проекция преобразует уже имеющиеся точки, а сечение требует значений поля в новых точках. Для анимации меняйте только затронутые параметры. Выдавайте новую версию заимствованного входа при изменении его содержимого или раскладки. Перед публикацией проверяйте идентификатор запроса.

Граф, адаптеры GPU и повышенная точность подключаются явно. Связанный [потребитель](../../tests/fractals/linked.cpp) использует `almond-math-graph` и `almond-math-batch`. Для выборки по таблицам нужен `almond-math-stochastic`, для извлечения поверхности — `almond-math-discrete`, для высокоточных опор — `almond-math-multiprecision`. Небольшой текстовый интерпретатор находится в примере. Для GPU доступны заранее подготовленные варианты, произвольную строку программа исполняет на CPU.

[Адаптеры C++](../../include/almond/math/gpu/fractals.hpp) описывают данные и проверяют диапазоны. [Модули Slang](../../shaders/slang/almond/math/) реализуют математические операции. [Вычислительные программы](../../shaders/slang/fractals/) показывают привязки и проходы. Устройство, выбор очереди, память, синхронизация, показ и обработка событий принадлежат клиенту. Пример использования нескольких проходов без чтения между ними приведён в [тесте орбит](../../tests/gpu/fractal_resident.hpp).

## Повторение на Windows x64

Запускайте команды из корня проекта в PowerShell 7.2 или новее. Использованы MSVC и CMake с NMake, Almond Build 1.0.0-rc.6, Xmake 3.1.2, Conan 2.34 с заполненным локальным кэшем. Для режима `-CpuOnly` достаточно профилей release и release-fractals. Для полной проверки нужны Boost.Multiprecision, Vulkan SDK в `VULKAN_SDK`, Slang в `SLANG_ROOT` или PATH, физический Vulkan 1.2 с временными метками и оконный сеанс Win32.

```powershell
./tools/fractals/build.ps1 -Jobs 2
./tools/fractals/test-consumer.ps1
```

Первый скрипт генерирует проекты Almond и ограничивает число параллельных задач Xmake. Второй компилирует три потребителя в новом каталоге и запускает базовые тесты с проверкой увеличения. Только для CPU без SDK и многоточности используйте следующую пару команд отдельно.

```powershell
./tools/fractals/build.ps1 -CpuOnly
almond test run --profile release-fractals --filter almond-math-fractal-headers --offline
```

### Поставка и устройство

```powershell
$p = & ./tools/gpu/build.ps1
$dist = & ./tools/gpu/package.ps1 -Package $p.Path
./tools/gpu/test-package.ps1 -Dist $dist -Profile release-gpu
./tools/gpu/test.ps1 -Profile release-gpu
$report = Get-ChildItem build/gpu/reports/release-gpu-*.json | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
./tools/gpu/test-fractal-report.ps1 -Report $report.FullName
vulkaninfo --summary
$gpu = './build/almond/xmake/profile-release-gpu/artifacts/bin/almond-math-gpu-tests.exe'
& $gpu $p.Path --measure-fractals > build/fractal-cost.tsv
if ($LASTEXITCODE) {throw 'GPU measurement failed'}
```

При наличии нескольких физических устройств повторите запуск для каждого уникального UUID. Передайте `-Uuid` скрипту и `--uuid=<32 hex>` исполняемому файлу. Сохраняйте таблицу каждого устройства отдельно. Отсутствие временных меток не даёт результата сравнения.

### Клиенты и измерения

```powershell
$env:ALMOND_SHADERS = Join-Path $p.Path 'precise-column/source'
./examples/fractals/verify.ps1
./tools/fractals/measure.ps1
./tools/fractals/report.ps1
openspec validate --specs --strict
```

Оконные сценарии выполняют проверку, запись и воспроизведение. Они заменяют предыдущие результаты в `build/fractal-clients`. Не запускайте другие измерения одновременно. Скрипт отчёта проверяет идентификаторы случаев, число повторов, объёмы работы и конечные статусы до записи в `build/fractal-results`. При публикации текущего прогона использован параметр `-Out docs/fractals/results`. Сохранены [Google](results/google.csv), [Catch2](results/catch.csv), [память](results/heap.csv), [GPU](results/gpu.csv) и [кадры](results/clients.csv). Подстановка дубликата вместо ожидаемого измерения и удаление строки проверены на отдельных копиях журнала.
