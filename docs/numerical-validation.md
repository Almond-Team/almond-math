# Проверка численных методов

## Результат

На Windows x64 прошли восемь графов зависимостей и соответствующие численные тесты. Базовые Debug и Release не требуют пакетов Conan. Дополнительно проверены Imath, Ceres со smooth, predicates.c, Eigen, тесты домена, потребители GA, графический пример, GoogleTest, snitch и FakeIt. Для SageMath и CGAL использованы воспроизводимые примеры, запуск этих систем не выполнялся.

Прогоны cl 19.52 и clang-cl 23.1.0 в режимах /fp:precise и /fp:strict прошли. В обоих отрицательных прогонах /fp:fast верифицированный интервальный путь вернул отказ. Диагностика Clang о бесконечности при fast относится к этой пробе. Автономно скомпилированы 88 затронутых заголовков, включая тестовые. Проверены pragma once, clang-format и clang-tidy по проектному профилю. Обязательные ошибки устранены. Предупреждения, в том числе о стиле и потенциально непроверенном доступе к optional, остаются.

Для чистой сборки Vulkan с Slang 2026.24.1 и SDK 1.3.283.0 получены 158 компиляций при первом запуске и 158 попаданий при повторном. Все четыре комбинации Debug/Release и холодного/тёплого кеша прошли на Intel UHD Graphics по 31 282 проверки. Из них 17 160 приходятся на локальные численные методы и объёмное поле. В итоговом модуле foundations для precise-column/ir зафиксированы 188 NoContraction и 62 Fma. Вызовы шейдеров используют упакованный uint32 и FP32. Нативный BF16 не квалифицирован.

## Сквозные сценарии

| Задача | Критерий и наблюдение |
|---|---|
| Дисторсия | Два простых корня производной лежат в одной ячейке сетки из 4096 интервалов. Преждевременное округление даёт один двойной корень. Ошибка обратной функции на первой ветви при масштабе 1000 равна 3,21e−15 пикселя при допуске 1e−9. |
| Камера | Для восьми равных интервалов пути с центростремительной параметризацией Catmull–Rom длины перепроверены Кленшоу — Кёртисом с допуском 1e−7. Отдельно проверены неподвижный участок и смена знака кватерниона. |
| Геометрия | Девять окрестностей коллинеарности с масштабами 2⁻⁶⁰⁰, 1 и 2⁵⁰⁰, сверка с точным рациональным определителем. Дополнительный профиль сравнивает 120 перестановок с predicates.c. |
| Приближения | exp на [−0,5,0,5], 256 контрольных аргументов. Для Taylor, Чебышёва и Паде требуются ошибка значения <1e−8 и производной <2e−7. Эталоны используют MPFR 256 бит и отдельно проверенный мультикомплексный шаг. |
| Объёмное поле | FP32, CPU-пакет и физический Vulkan на одной ячейке с перестановкой осей. На 137 пробах ошибки квантования F16 и BF16 равны 7,81e−5 и 7,83e−4, ошибки вычислений по сохранённым данным ниже 6e−8. Ошибки итогового sRGB относительно исходного FP32 равны 7,83e−5 и 6,20e−4. |

В отрицательных контролях отвергнуты неверный бит, знак, кратность, шаг сетки, пропуск первого корня и удаление выходных строк. Удаление сведений об устройстве и запуск без исполняемого профиля отдельно проверены. Итоговый JSON в этих случаях содержит complete=false.

## Измерения

[Сводная таблица](numerical-measurements.csv) содержит 102 варианта Google Benchmark 1.10.0 и контрольный случай Catch2 3.16.1. Имена сопоставлены со списками исполняемых файлов. CPU — Intel Core i5-12450H, MSVC 19.52, C++23, Release. Основной режим MSVC по умолчанию precise, сравнение интервалов и predicates.c изолированы с /fp:strict. Библиотеки Boost 1.89.0, GMP 6.3.0 и MPFR 4.2.2. Время дано в нс на итерацию, CV — доля, пустая ячейка означает отсутствие счётчика. Число вызовов, байты и арифметические операции относятся только к отмеченной части алгоритма. Время включает влияние частот процессора и параллельной нагрузки. Сравнения с близкими медианами при высоком CV не определяют победителя.

Контроль суммы квадратов использует четыре вызова, четыре умножения, четыре сложения и одну подготовительную аллокацию 32 байт с пиком 32 байта. У Google медиана CPU 2,44 нс, CV 34%, у Catch2 среднее 3,37 нс, стандартное отклонение 0,046 нс за 50 проб. Различия статистик и методик исключают прямое сравнение этих двух чисел.

В compact-full последние 0/1 обозначают выключение и включение FTZ/DAZ. Для precision-full отдельно показаны размеры объекта, значащей части либо занятых разрядов. У interval-full есть ширина и доля неопределённых ответов. У orient — доля разложений и точных целых. В poly сравниваются схемы для пяти степеней с явным FMA и без него. В approx2 true означает подготовку, false — применение на 256 аргументах. В exact отдельно измерены изоляция, подсчёт корней и инверсия на готовой ветви. В interp выделены prepare, apply и both. В quad и ode указаны вызовы и ошибки, true обозначает Boost. В tile сравниваются пакетный Горнер, одиночный Горнер и Эстрин под номерами 0, 1 и 2.

Клиент volume на 137 проб передал 4388 байт и вернул 2740. В заключительном Release-прогоне для F16/BF16 в мкс получены upload 0,5/0,7, read 13,9/11,0, exchange 457,8/377,0 для исходников и 0,9/1,2, 7,1/9,0, 372,5/491,0 для модулей. Это отдельные наблюдения с ожиданием GPU, без статистического вывода о скорости импорта. Область применимости измерений и точные входы описаны в [руководстве](numerical-foundations.md) и [контракте GPU](gpu.md).

## Воспроизведение

Из корня в PowerShell 7.2+ после подготовки кеша Conan и Imath по руководству выполните следующие команды. Встроенный клиент conformance требует собранный профиль сравнений и аппаратный отчёт. Для повторного сведения существующих JSON и XML оставьте measure.ps1 без параметра Measure.

```powershell
./tools/numerical/profiles.ps1 -Profiles 'debug','release','debug-numerical-strict','debug-multiprecision','debug-exact','debug-mpfr','debug-numerical-compare','release-numerical-compare'
./tools/numerical/fp.ps1
./tools/gpu/qualify.ps1
$shaders = ./tools/gpu/build.ps1
almond build project --offline --profile release-gpu --target almond-math-gpu-tests
./tools/gpu/test.ps1 -Profile release-gpu -Package $shaders.Path
$gpu = Get-ChildItem build/gpu/reports/release-gpu-*.json | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
./tools/numerical/conformance.ps1 -GpuReport $gpu.FullName
./tools/numerical/measure.ps1 -Measure
openspec validate extend-numerical-foundations --strict
```

## Матрица 25 спецификаций

| Спецификация | Проверяемый контракт | Основные проверки |
|---|---|---|
| `batch-transforms` | Потоковые F16/BF16, производные, каналы AoS/SoA, отказ до записи | [batch_sampling.cpp](../tests/batch_sampling.cpp) |
| `compact-numbers` | Все коды, соседние FP32, аккумулирование и NaN | [compact_numbers.cpp](../tests/compact_numbers.cpp) |
| `differential-geometry` | RK4, Дорман — Принс, граница, сброс стадий и перенос | [transport_paths.cpp](../tests/transport_paths.cpp) |
| `exact-root-isolation` | Покрытие интервала, кратность, сертификат, бюджет | [exact_roots.cpp](../tests/exact_roots.cpp) |
| `fixed-accumulation` | Общий масштаб и независимость от порядка | [fixed_accumulation.cpp](../tests/fixed_accumulation.cpp) |
| `function-approximation` | Чебышёв, Паде, дефект ранга, полюс | [polynomial.cpp](../tests/polynomial.cpp), [cases/approximation.hpp](../tests/cases/approximation.hpp) |
| `geometric-fields` | Сетка, перестановка осей, симплекс и границы | [interpolation.cpp](../tests/interpolation.cpp), [gpu/foundation_cases.cpp](../tests/gpu/foundation_cases.cpp) |
| `geometric-integration` | Ориентация, плотность и общий бюджет на части | [geometric_integrals.cpp](../tests/geometric_integrals.cpp) |
| `geometry-queries` | Ограждение AABB и точный знак в 2D и 3D | [interval_exact.cpp](../tests/interval_exact.cpp), [orientation_reference.cpp](../tests/orientation_reference.cpp), [cpu_graphics.cpp](../tests/cpu_graphics.cpp) |
| `gpu-conformance` | Две поставки, физическое устройство, хвосты, проверки итогового SPIR-V | [gpu/packing_cases.cpp](../tests/gpu/packing_cases.cpp), [gpu/foundation_cases.cpp](../tests/gpu/foundation_cases.cpp) |
| `gpu-data-layout` | Обе позиции компактного слова и признаки профиля | [compact_numbers.cpp](../tests/compact_numbers.cpp), [gpu/packing_cases.cpp](../tests/gpu/packing_cases.cpp) |
| `higher-order-calculus` | Локальный полином, порядок и усечение | [polynomial.cpp](../tests/polynomial.cpp) |
| `interval-arithmetic` | Включение, разрыв частного, сравнения и режимы FP | [intervals.cpp](../tests/intervals.cpp), [interval_exact.cpp](../tests/interval_exact.cpp), [interval_fast.cpp](../tests/interval_fast.cpp) |
| `math-core` | Замена коэффициента, формы, исключения и ABI | [precision_contracts.cpp](../tests/precision_contracts.cpp), [precision_peer.cpp](../tests/precision_peer.cpp) |
| `multiprecision-arithmetic` | Точные дроби, ввод, 53–512 бит, округление и отказы | [multiprecision.cpp](../tests/multiprecision.cpp), [mpfr.cpp](../tests/mpfr.cpp), [precision_ranges.cpp](../tests/precision_ranges.cpp) |
| `number-algebras` | Коммутирующие генераторы, делители нуля и выбор ветви | [multicomplex.cpp](../tests/multicomplex.cpp) |
| `numerical-conformance` | Пять связанных задач и отрицательные контроли | [numerical_conformance.cpp](../tests/numerical_conformance.cpp), [gpu/foundation_cases.cpp](../tests/gpu/foundation_cases.cpp) |
| `numerical-differentiation` | Повторные и смешанные направления и диагностика шага | [multicomplex.cpp](../tests/multicomplex.cpp) |
| `numerical-quadrature` | Таблицы, адаптация, особенности, разрывы и векторные функции | [quadrature.cpp](../tests/quadrature.cpp) |
| `numerical-roots` | Квадратные, локальные и скобочные методы, основания остановки | [roots.cpp](../tests/roots.cpp) |
| `ode-integration` | Порядок, пределы, события, Верле, SO, SE и Spin | [ode.cpp](../tests/ode.cpp) |
| `polynomial-algebra` | Представления, вычисление, смена базиса и несколько переменных | [polynomial.cpp](../tests/polynomial.cpp), [polynomial_ceres.cpp](../tests/polynomial_ceres.cpp), [polynomial_smooth.cpp](../tests/polynomial_smooth.cpp) |
| `semantic-geometry` | Роли, камера, длина дуги и плато | [interpolation.cpp](../tests/interpolation.cpp) |
| `shader-math` | Полиномы, локальные сегменты, сетка и Гаусс | [gpu/foundation_cases.cpp](../tests/gpu/foundation_cases.cpp) |
| `spline-interpolation` | Барицентрическая, кубическая, Bézier, B-сплайн и NURBS | [interpolation.cpp](../tests/interpolation.cpp) |
