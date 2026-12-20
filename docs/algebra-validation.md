# Проверка расширения алгебры и геометрии

Проверено рабочее дерево `extend-algebraic-and-geometric-foundations` поверх
`eecafde73fdcf04bda9368e57dfb275ed4852cf1` на Windows x64, Core i5-12450H,
MSVC 19.52.37032, C++23. [Исходная проверка](algebra-baseline.md) описывает
ревизию, размеры типов, флаги и входы до обобщения линейных карт.

## Совместимость CPU

Команда `almond test run --profile <профиль> --offline`. В таблице считаются
успешные исполняемые цели относительно заявленных, включая общий проект GA.
Внутри одной цели выполняется много проверок.

| Профиль | До изменения | После изменения |
| --- | ---: | ---: |
| debug | 3/3 | 3/3 |
| release | — | 3/3 |
| debug-tests | — | 6/6 |
| debug-eigen | 4/4 | 4/4 |
| debug-ad-compare | 7/7 | 7/7 |

Прочерк означает отсутствие сопоставимого исходного прогона. Обычным CPU-клиентам
доступны операции над статическими типами без SDK, Eigen и библиотеки графа.
Проверены независимая компиляция 91 изменённого публичного заголовка через
`cl /Zs` и линковка двух единиц трансляции со старыми Point, Tensor и Quat.
В 102 изменённых заголовках есть `#pragma once`. Проверку `clang-format --dry-run
-Werror` прошли 157 файлов. При разборе 55 единиц трансляции с проектным
`.clang-tidy` (LLVM 23.1.0, режим clang-cl) ошибок после исправлений нет.
По журналам осталось 6126 уникальных строк предупреждений, включая транзитивные
заголовки. Среди них именование, индексация и доступ к optional. Это суммарное
число без вычитания исходных предупреждений.

## Сопоставимые измерения

Все шесть запусков использовали одну реализацию `MatrixAction::evaluate` в
отдельном файле. Вход FP64, матрица 2×3 со строками (1,2,3) и (4,5,6),
вектор (7,8,9), результат (50,122). На вызов приходится 88 байт полезных данных,
6 умножений и 6 сложений с накоплением от нуля. В теле функции нет выделений.
Время в наносекундах. Для Google приведены медианы пяти повторов по ≥50 мс,
для Catch2 среднее по 20 выборкам.

| Профиль | Google, прошедшее | Google, CPU | Catch2 | Итераций в выборке Catch2 |
| --- | ---: | ---: | ---: | ---: |
| release-benchmarks, до | 2,61 | 2,66 | 2,62 | 5898 |
| release-benchmarks | 2,72 | 2,79 | 2,510 | 5661 |
| release-batch | 2,72 | 2,82 | 2,711 | 5901 |
| release-ad-compare | 2,78 | 2,80 | 2,509 | 5654 |

В `release-benchmarks` медиана Google выросла на 4,2%, среднее Catch2
уменьшилось на 4,2%. Коэффициент вариации прошедшего времени Google составил
28,19%. Устойчивый сдвиг затрат исполнения по этой серии установить нельзя.
В обоих объектных файлах тело `evaluate` занимает 67 байт с `mulsd` и `addsd`
в циклах 2×3.

Для оценки стоимости заголовков повторили команду компиляции из исходного
отчёта с одним и тем же `benchmarks/matrix_action.cpp`. Меняли только
путь `/I` между экспортом исходной ревизии и рабочим деревом, писали
каждый объект в новый файл. В первых трёх парах медиана выросла с 456 до
534 мс. В девяти дополнительных парах с чередованием порядка запуска
медианы составили 445,1 и 453,3 мс (+1,9%). Диапазоны 437–513 и 448–669 мс
перекрываются. Разница размеров воспроизводится во всех парах. COFF вырос
с 15560 до 16088 байт (+528), сумма секций `.text$mn` с 294 до 304 байт
(+10). Это стоимость одной единицы трансляции без PCH.

### Сценарии Google Benchmark

Медианы прошедшего времени за целый вызов в нс. Для FP64 ниже использован
`release-benchmarks`, за исключением явно указанных строк. По каждому сценарию
замерена стоимость конкретного представления и набора данных.

| Вход | Что измерено в порядке чисел справа | нс |
| --- | --- | ---: |
| Свертка 2×3×4 | view / копия 192 Б и свертка / прямой цикл | 51,0 / 98,9 / 43,8 |
| МНК 3×2, две правые части | повтор с факторами 104 Б / повторная факторизация | 28,3 / 104 |
| Кофакторы 3×3 | векторные произведения / Λ² | 15,3 / 21,6 |
| Тессеракт | подготовка сечения / проекция 16 вершин | 1139 / 1783 |
| Spin(4), те же 16 вершин | пара кватернионов / матрица / ротор | 351 / 244 / 2455 |
| Произведение двух бивекторов PGA | разреженное / плотное | 72,5 / 1118 |
| Инверсия окружности через начало в прямую | прямая формула / OPNS с кодированием и декодированием | 130 / 3391 |
| SE(3), ξ=(0,1…0,6) | подготовка J, 288 Б / JVP / VJP | 3381 / 16,1 / 55,3 |
| Локальная потеря камеры | запись и первый проход / повтор / попадание в кеш | 2463 / 235 / 90,0 |
| Та же потеря, release-ad-compare | запись и первый проход / повтор / попадание в кеш | 2600 / 249 / 92,5 |
| Камера, release-ad-compare | регистрация и наблюдение / наблюдение с готовой позой | 1070 / 176 |

[Счётчики графа](differentiation.md) для последующего вызова с тем же входом
снизились с 23 прямых и 18 обратных операций до 0 и 18, с двух выделений до нуля.
Полный цикл записи требует 30 выделений при построении и трёх при первом проходе.
Данные о выделениях получены отдельными инструментами в `tools/algebra`.
Для фиксированных малых МНК проверено отсутствие аллокаций. Различия с отдельными
сериями в тематических руководствах показывают разброс повторных измерений.

В `release-batch` используется сетка [skin_batches](../examples/skin_batches.hpp)
в FP32. Подготовка палитры занимает 386 нс. Столбцы ниже измерены независимо
на уже выделенных буферах. Выборка индексов входит также в полное смешивание.

| Вершины | Преобразование данных | Выборка по индексам | DQS | Одно жёсткое движение |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 33,0 | 2,19 | 477 | 142 |
| 137 | 379 | 263 | 36542 | 2826 |
| 4096 | 10468 | 15193 | 1088958 | 87125 |

За 100 повторов с подготовленными буферами новых выделений не зарегистрировано.
Для проверяемых циклов MSVC сообщил C5002, автоматическая векторизация не
подтверждена. Одно движение и смешивание четырёх влияний решают разные задачи.

### Воспроизведение

В [руководстве по сборке](development.md) описана подготовка профилей.
Для сравнений с [Sophus, smooth и Ceres](lie.md) и [libigl](geometry.md)
запускается `./tools/algebra/compare.ps1`. Проверяются закреплённые версии.
Для Ceres доступен изолированный якобиан QuaternionPlus из исходников.
Полный решатель Ceres и его производительность не проверялись.
Сравнения точности с внешними библиотеками не служат измерениями их скорости.

```powershell
foreach ($p in 'release-benchmarks','release-batch','release-ad-compare') {
    $pattern = switch ($p) {
        'release-benchmarks' { '^algebra/' }
        'release-batch' { '^algebra/(matrix_action|skin/)' }
        'release-ad-compare' { '^algebra/(matrix_action|pose/)' }
    }
    almond perf bench run --profile $p --target almond-math-google-benchmarks --offline -- "--benchmark_filter=$pattern" --benchmark_min_time=0.05s --benchmark_repetitions=5 --benchmark_report_aggregates_only=true
    almond perf bench run --profile $p --target almond-math-catch2-benchmarks --offline -- '[algebra]' --benchmark-samples 20 --benchmark-no-analysis
}
```

## Квалификация Vulkan

Команда `./tools/gpu/qualify.ps1 -Validation -SdkLayersOnly`. Первая сборка
остановилась на ошибке MSVC C1090 при работе с отладочными символами.
Новый запуск без параллельной сборки CPU в `build/gpu/clean-ebae8187`
скомпилировал 143 артефакта при пустом кеше. Второй проход взял все 143
из кеша. Debug и Release выполнили тесты на устройстве на обоих проходах.

Диагностический запуск из повышенного сеанса завершился с `failed`
на этапе создания instance из-за отсутствующих манифестов SteamOverlay и
SteamFossilize. Оба профиля с `-Validation -SdkLayersOnly` повторены отдельным
шагом в обычном PowerShell по [инструкции](gpu.md) с тем же пакетом.
В обоих новых отчётах `hardware` нет сообщений loader и validation.
Реестр и политика диагностики не менялись.

После добавления `spin/` в списки заголовков CPU повторили всю процедуру
в `build/gpu/clean-974bf2d0`. Команда `./tools/gpu/qualify.ps1` прошла
с теми же числами сборок и попаданий в кеш. Для полученного пакета
отдельно выполнены обе проверки слоёв, XYZ и проверки искажённых отчётов.
Далее приведены данные этой последней серии.

| Данные | Результат |
| --- | --- |
| Физическое устройство | Intel UHD Graphics, UUID `8680a3460c0000000002000000000000`, драйвер 1661876 |
| Манифест API 1.1 | `BBCDAC023C2A376B10962B3E931C645A014448B3A36B4092FB21E328AB6BF6D3` |
| Каждый из шести успешных прогонов | 102 запроса, 92 отправки, 10 пустых входов, 14 116 записей `case` |
| Алгебра, дополнительно | 1320 входов, 17 160 пар блоков, 211 200 компонент, максимум ошибки в долях допуска 0,04802 |
| AD камеры, дополнительно | 11 896 пар записей, максимум ошибки в долях допуска 0,01154 |
| XYZ, отдельный запуск Release | `-MeasureXYZ -NoTimestamps -Validation -SdkLayersOnly`, 56 строк, `test-xyz-report.ps1` пройден |

Числа для алгебры и AD совпали в шести отчётах. Ошибки нормированы на
разрешённое отклонение, граница равна единице. Целочисленные поля и статусы
сверены точно. Проверки `test-algebra-report.ps1` и `test-camera-diff-report.ps1`
отклонили изменённые компоненты и артефакты, пропуски, дубли и потерю
подтверждения аппаратного выполнения. Отдельно прошли `test-negative.ps1`
и `test-package.ps1` для поставки исходников и IR. Версии для других GPU
не измерялись. На устройстве исполнялись вычислительные шейдеры.

## Связь со спецификациями

Сверены 122 сценария из 27 спецификаций. Имена сценариев сохранены
для поиска в OpenSpec. В таблице приведены основные файлы и функции.
Короткие пути заголовков отсчитываются от `include/almond/math`,
тестов от `tests`. Часть требований проверяется при компиляции через
`static_assert`. Для проверки внешних сравнений отдельно нужны
исходники указанных версий. При их отсутствии доступен базовый профиль,
а `tools/algebra/compare.ps1` завершится с ошибкой.

| Спецификация и число сценариев | Реализация и вспомогательные файлы | Сценарии и проверки |
| --- | --- | --- |
| `affine-spaces` (4) | [`geometry/affine_frame.hpp`](../include/almond/math/geometry/affine_frame.hpp), [`geometry/simplex.hpp`](../include/almond/math/geometry/simplex.hpp) | Frame change, Extrapolation → [`subspaces.cpp`](../tests/subspaces.cpp) · `frames`<br>Projection outside affine hull, Collapsed simplex → [`subspaces.cpp`](../tests/subspaces.cpp) · `simplices` |
| `algebra-conformance` (3) | [`cases/algebra.hpp`](../tests/cases/algebra.hpp), [`tools/algebra/compare.ps1`](../tools/algebra/compare.ps1), [`benchmarks/projection_google.cpp`](../benchmarks/projection_google.cpp), [`benchmarks/skin_stages.cpp`](../benchmarks/skin_stages.cpp), [`algebra_cases.cpp`](../tests/algebra_cases.cpp), [`tools/algebra/skin_allocations.cpp`](../tools/algebra/skin_allocations.cpp) | Differential comparison → [`tools/algebra/lie_references.cpp`](../tools/algebra/lie_references.cpp)<br>Unavailable comparison → [`docs/development.md`](../docs/development.md)<br>Repeated evaluations → [`benchmarks/skin_stages.cpp`](../benchmarks/skin_stages.cpp) |
| `automatic-differentiation` (4) | [`calculus/tensor.hpp`](../include/almond/math/calculus/tensor.hpp), [`lie/differential.hpp`](../include/almond/math/lie/differential.hpp), [`forms_ad.cpp`](../tests/forms_ad.cpp) | Bilinear pairing → [`tensor_ad.cpp`](../tests/tensor_ad.cpp) · `pairing`<br>Transpose regression → [`tensor_ad.cpp`](../tests/tensor_ad.cpp) · `transpose_ad`<br>Intrinsic coordinates, Boundary status → [`lie_ad.cpp`](../tests/lie_ad.cpp) · `rotations` |
| `batch-transforms` (2) | [`batch/prepared.hpp`](../include/almond/math/batch/prepared.hpp), [`batch/skinning.hpp`](../include/almond/math/batch/skinning.hpp), [`src/batch_actions.cpp`](../src/batch_actions.cpp), [`src/batch_skinning.cpp`](../src/batch_skinning.cpp) | Odd length and padding → [`prepared_batch.cpp`](../tests/prepared_batch.cpp) · `actions`<br>Invalid influence and overlap → [`prepared_batch.cpp`](../tests/prepared_batch.cpp) · `skin_batches`, `aliasing` |
| `differential-camera` (4) | [`geometry/pose_camera.hpp`](../include/almond/math/geometry/pose_camera.hpp), [`geometry/registration.hpp`](../include/almond/math/geometry/registration.hpp) | Calibrated pose residual, Central projection → [`pose_camera.cpp`](../tests/pose_camera.cpp) · `pose_derivatives`<br>Change of side → [`pose_camera.cpp`](../tests/pose_camera.cpp) · `differences`<br>Known correspondences → [`pose_camera.cpp`](../tests/pose_camera.cpp) · `registration` |
| `exterior-algebra` (7) | [`exterior/power.hpp`](../include/almond/math/exterior/power.hpp), [`exterior/blade.hpp`](../include/almond/math/exterior/blade.hpp), [`exterior/duality.hpp`](../include/almond/math/exterior/duality.hpp), [`exterior/map.hpp`](../include/almond/math/exterior/map.hpp), [`exterior/contraction.hpp`](../include/almond/math/exterior/contraction.hpp) | Orientation and top degree → [`exterior_algebra.cpp`](../tests/exterior_algebra.cpp) · `products`<br>Non simple bivector, Odd degree obstruction → [`exterior_algebra.cpp`](../tests/exterior_algebra.cpp) · `simple_blades`<br>Euclidean signs → [`exterior_algebra.cpp`](../tests/exterior_algebra.cpp) · `stars`, `contractions`<br>Degenerate complement → [`exterior_algebra.cpp`](../tests/exterior_algebra.cpp) · `stars`<br>Rank loss, Rectangular pullback → [`exterior_algebra.cpp`](../tests/exterior_algebra.cpp) · `induced_maps` |
| `geometric-algebra` (12) | [`ga/clifford_space.hpp`](../include/almond/math/ga/clifford_space.hpp), [`ga/homogeneous.hpp`](../include/almond/math/ga/homogeneous.hpp), [`ga/sparse.hpp`](../include/almond/math/ga/sparse.hpp), [`ga/models.hpp`](../include/almond/math/ga/models.hpp), [`ga/cga3/embedding.hpp`](../include/almond/math/ga/cga3/embedding.hpp), [`ga/cga3/objects.hpp`](../include/almond/math/ga/cga3/objects.hpp), [`ga/cga3/construction.hpp`](../include/almond/math/ga/cga3/construction.hpp), [`ga/cga3/intersections.hpp`](../include/almond/math/ga/cga3/intersections.hpp), [`ga/cga3/action.hpp`](../include/almond/math/ga/cga3/action.hpp), [`geometry/plucker.hpp`](../include/almond/math/geometry/plucker.hpp), [`ga/pga3/primitives.hpp`](../include/almond/math/ga/pga3/primitives.hpp) | Zero square in arbitrary position → [`ga_products.cpp`](../tests/ga_products.cpp) · `reference_term`<br>Checked basis → [`geometric_algebra.cpp`](../tests/geometric_algebra.cpp) · `IsMetric`<br>Commuting rotors → [`spin_consumer.cpp`](../tests/spin_consumer.cpp) · `double_rotation`<br>Motor action on line, Non simple projective value → [`projective_consumer.cpp`](../tests/projective_consumer.cpp) · `lines`<br>Metric recovery → [`conformal_consumer.cpp`](../tests/conformal_consumer.cpp) · `lifts`<br>Two different bridges → [`conformal_consumer.cpp`](../tests/conformal_consumer.cpp) · `bridges`<br>Round trip grades → [`conformal_consumer.cpp`](../tests/conformal_consumer.cpp) · `round_trip`, `objects`<br>Contact and degeneracy → [`conformal_consumer.cpp`](../tests/conformal_consumer.cpp) · `intersections`, `constructions`<br>Sphere from points → [`conformal_consumer.cpp`](../tests/conformal_consumer.cpp) · `constructions`<br>Involution across classes, Improper action → [`conformal_consumer.cpp`](../tests/conformal_consumer.cpp) · `actions` |
| `geometry-queries` (3) | [`geometry/section.hpp`](../include/almond/math/geometry/section.hpp), [`cases/tesseract.hpp`](../tests/cases/tesseract.hpp) | Tesseract section, Coplanar boundary, Distinct source identities → [`subspaces.cpp`](../tests/subspaces.cpp) · `slices` |
| `gpu-conformance` (2) | [`tools/gpu/check-algebra.ps1`](../tools/gpu/check-algebra.ps1), [`tools/gpu/test.ps1`](../tools/gpu/test.ps1), [`tools/gpu/qualify.ps1`](../tools/gpu/qualify.ps1) | Partial blocks → [`gpu/algebra_cases.cpp`](../tests/gpu/algebra_cases.cpp)<br>False success detection → [`tools/gpu/test-algebra-report.ps1`](../tools/gpu/test-algebra-report.ps1) |
| `gpu-data-layout` (2) | [`gpu/algebra.hpp`](../include/almond/math/gpu/algebra.hpp), [`src/interop/spirv/inspect.cpp`](../src/interop/spirv/inspect.cpp), [`shaders/slang/almond/math/algebra_types.slang`](../shaders/slang/almond/math/algebra_types.slang), [`gpu/algebra_cases.cpp`](../tests/gpu/algebra_cases.cpp), [`gpu/spirv_cases.cpp`](../tests/gpu/spirv_cases.cpp) | Signed pairs → [`algebra_layout.cpp`](../tests/algebra_layout.cpp) · `pairs`<br>Padded storage → [`algebra_layout.cpp`](../tests/algebra_layout.cpp) · `algebra_layout` |
| `lie-algebras` (6) | [`lie/algebra.hpp`](../include/almond/math/lie/algebra.hpp), [`lie/adjoint.hpp`](../include/almond/math/lie/adjoint.hpp) | Motion dimensions → [`lie_algebras.cpp`](../tests/lie_algebras.cpp) · `coordinates`<br>Matrix tangent constraints → [`lie_algebras.cpp`](../tests/lie_algebras.cpp) · `generators`<br>Independent halves, Positive plane convention → [`lie_algebras.cpp`](../tests/lie_algebras.cpp) · `spin_algebra`<br>Twist transport → [`lie_algebras.cpp`](../tests/lie_algebras.cpp) · `transport`<br>Bracket consistency → [`lie_algebras.cpp`](../tests/lie_algebras.cpp) · `laws` |
| `lie-differentiation` (6) | [`lie/update.hpp`](../include/almond/math/lie/update.hpp), [`lie/jacobian.hpp`](../include/almond/math/lie/jacobian.hpp), [`lie/small_jacobian.hpp`](../include/almond/math/lie/small_jacobian.hpp), [`lie/sim_exp.hpp`](../include/almond/math/lie/sim_exp.hpp), [`lie/uncertainty.hpp`](../include/almond/math/lie/uncertainty.hpp), [`lie/path.hpp`](../include/almond/math/lie/path.hpp) | Equivalent corrections → [`lie_calculus.cpp`](../tests/lie_calculus.cpp) · `updates`<br>Branch boundaries → [`lie_calculus.cpp`](../tests/lie_calculus.cpp) · `rotations`<br>Mixed translation block → [`lie_calculus.cpp`](../tests/lie_calculus.cpp) · `jacobians`, `full_jacobians`<br>Similarity limits → [`lie_calculus.cpp`](../tests/lie_calculus.cpp) · `similarities`<br>Dual consistency → [`lie_calculus.cpp`](../tests/lie_calculus.cpp) · `uncertainty`<br>Commuting path → [`lie_calculus.cpp`](../tests/lie_calculus.cpp) · `paths` |
| `lie-groups` (9) | [`lie/group.hpp`](../include/almond/math/lie/group.hpp), [`lie/motion.hpp`](../include/almond/math/lie/motion.hpp), [`lie/similarity.hpp`](../include/almond/math/lie/similarity.hpp), [`lie/linear.hpp`](../include/almond/math/lie/linear.hpp), [`lie/orthogonal.hpp`](../include/almond/math/lie/orthogonal.hpp), [`lie/spin.hpp`](../include/almond/math/lie/spin.hpp), [`lie/exp.hpp`](../include/almond/math/lie/exp.hpp), [`lie/matrix_functions.hpp`](../include/almond/math/lie/matrix_functions.hpp), [`exterior_algebra.cpp`](../tests/exterior_algebra.cpp) | Composition direction, Strict membership → [`lie_groups.cpp`](../tests/lie_groups.cpp) · `frames`<br>Double rotation → [`spin_consumer.cpp`](../tests/spin_consumer.cpp) · `double_rotation`<br>Rigid action → [`lie_groups.cpp`](../tests/lie_groups.cpp) · `motion`<br>Scale acts on translation → [`lie_groups.cpp`](../tests/lie_groups.cpp) · `similarity`<br>Volume and reflection → [`lie_groups.cpp`](../tests/lie_groups.cpp) · `general_linear`, `signatures`<br>Disconnected special group → [`lie_groups.cpp`](../tests/lie_groups.cpp) · `signatures`<br>Local inverse → [`lie_calculus.cpp`](../tests/lie_calculus.cpp) · `small`<br>No real logarithm → [`lie_calculus.cpp`](../tests/lie_calculus.cpp) · `matrix_functions`, `paths` |
| `linear-algebra` (5) | [`linalg/givens.hpp`](../include/almond/math/linalg/givens.hpp), [`linalg/linear_map.hpp`](../include/almond/math/linalg/linear_map.hpp), [`tensor/map.hpp`](../include/almond/math/tensor/map.hpp) | Plane order, Noncommuting rotations → [`exterior_algebra.cpp`](../tests/exterior_algebra.cpp) · `planes`<br>Tensor argument → [`tensor_maps.cpp`](../tests/tensor_maps.cpp) · `maps`<br>Different transformations → [`tensor_maps.cpp`](../tests/tensor_maps.cpp) · `covariances`<br>Conjugation → [`tensor_maps.cpp`](../tests/tensor_maps.cpp) · `conjugation` |
| `linear-subspaces` (5) | [`geometry/subspace.hpp`](../include/almond/math/geometry/subspace.hpp), [`geometry/projection.hpp`](../include/almond/math/geometry/projection.hpp), [`geometry/subspace_relations.hpp`](../include/almond/math/geometry/subspace_relations.hpp), [`eigen_spectral.cpp`](../tests/eigen_spectral.cpp) | Orientation change, Kernel and image → [`subspaces.cpp`](../tests/subspaces.cpp) · `dimensions`<br>Oblique basis, Extreme dimensions → [`subspaces.cpp`](../tests/subspaces.cpp) · `projection`<br>Intersecting planes → [`subspaces.cpp`](../tests/subspaces.cpp) · `relations` |
| `math-core` (3) | [`core/coordinates.hpp`](../include/almond/math/core/coordinates.hpp), [`spaces/dual.hpp`](../include/almond/math/spaces/dual.hpp), [`spaces/tensor_product.hpp`](../include/almond/math/spaces/tensor_product.hpp), [`core/coefficient_traits.hpp`](../include/almond/math/core/coefficient_traits.hpp) | Independent coordinates → [`exterior_algebra.cpp`](../tests/exterior_algebra.cpp)<br>Legacy layout → [`foundations_layout.cpp`](../tests/foundations_layout.cpp)<br>Constrained operations → [`coefficient_capabilities.cpp`](../tests/coefficient_capabilities.cpp) · `ordered_actions` |
| `math-views` (2) | [`tensor/view.hpp`](../include/almond/math/tensor/view.hpp), [`storage/tensor_view.hpp`](../include/almond/math/storage/tensor_view.hpp), [`foundations_layout.cpp`](../tests/foundations_layout.cpp) | Shared storage → [`math_views.cpp`](../tests/math_views.cpp) · `typed_views`<br>Lexical and packed indexing → [`tensor_contraction.cpp`](../tests/tensor_contraction.cpp) · `rectangular` |
| `matrix-decompositions` (5) | [`linalg/qr.hpp`](../include/almond/math/linalg/qr.hpp), [`linalg/least_squares.hpp`](../include/almond/math/linalg/least_squares.hpp), [`linalg/cholesky.hpp`](../include/almond/math/linalg/cholesky.hpp), [`linalg/symmetric_eigen.hpp`](../include/almond/math/linalg/symmetric_eigen.hpp), [`linalg/spectral.hpp`](../include/almond/math/linalg/spectral.hpp), [`interop/eigen_spectral.hpp`](../include/almond/math/interop/eigen_spectral.hpp), [`src/interop/eigen_spectral.cpp`](../src/interop/eigen_spectral.cpp) | Pivoted fit → [`factorizations.cpp`](../tests/factorizations.cpp) · `qr_cases`, `rank_cases`<br>Failed domain → [`factorizations.cpp`](../tests/factorizations.cpp) · `rank_cases`, `spd_cases`<br>Scale sensitivity → [`factorizations.cpp`](../tests/factorizations.cpp) · `rank_cases`<br>Rank deficient spectrum → [`eigen_spectral.cpp`](../tests/eigen_spectral.cpp) · `check_svd`, `spectral_cases`<br>Reflection preserved → [`eigen_spectral.cpp`](../tests/eigen_spectral.cpp) · `spectral_cases` |
| `metric-spaces` (4) | [`linalg/metric.hpp`](../include/almond/math/linalg/metric.hpp) | Nonorthogonal frame, Singular lowering, Null direction, Weighted adjoint → [`factorizations.cpp`](../tests/factorizations.cpp) · `metric_cases` |
| `number-algebras` (2) | [`numbers/extension.hpp`](../include/almond/math/numbers/extension.hpp), [`numbers/split_matrix.hpp`](../include/almond/math/numbers/split_matrix.hpp), [`spin/module.hpp`](../include/almond/math/spin/module.hpp) | Signed representation → [`spin_consumer.cpp`](../tests/spin_consumer.cpp) · `pauli`<br>Unit split norm → [`spin_consumer.cpp`](../tests/spin_consumer.cpp) · `split` |
| `projective-geometry` (5) | [`geometry/projective.hpp`](../include/almond/math/geometry/projective.hpp), [`geometry/collineation.hpp`](../include/almond/math/geometry/collineation.hpp), [`geometry/plucker.hpp`](../include/almond/math/geometry/plucker.hpp) | Scale and infinity → [`projective_consumer.cpp`](../tests/projective_consumer.cpp) · `classes`<br>Dual action, Undefined image → [`projective_consumer.cpp`](../tests/projective_consumer.cpp) · `maps`<br>Parallel or skew, Line at infinity → [`projective_consumer.cpp`](../tests/projective_consumer.cpp) · `lines` |
| `semantic-geometry` (6) | [`geometry/roles.hpp`](../include/almond/math/geometry/roles.hpp), [`geometry/area.hpp`](../include/almond/math/geometry/area.hpp), [`geometry/affine.hpp`](../include/almond/math/geometry/affine.hpp), [`geometry/skin_palette.hpp`](../include/almond/math/geometry/skin_palette.hpp), [`geometry/skinning.hpp`](../include/almond/math/geometry/skinning.hpp), [`ga/pga3/skin_palette.hpp`](../include/almond/math/ga/pga3/skin_palette.hpp) | Singular area action, Four dimensional translation → [`subspaces.cpp`](../tests/subspaces.cpp) · `roles`<br>Sign and weight invariance → [`skinning.cpp`](../tests/skinning.cpp) · `signs`<br>Rigid only → [`skinning.cpp`](../tests/skinning.cpp) · `palette`<br>Twist radius → [`skinning.cpp`](../tests/skinning.cpp) · `cylinder`<br>Single influence → [`skinning.cpp`](../tests/skinning.cpp) · `signs`, `cylinder` |
| `shader-math` (3) | [`shaders/slang/almond/math/algebra_tensor.slang`](../shaders/slang/almond/math/algebra_tensor.slang), [`shaders/slang/almond/math/algebra_groups.slang`](../shaders/slang/almond/math/algebra_groups.slang), [`shaders/slang/almond/math/pose.slang`](../shaders/slang/almond/math/pose.slang), [`shaders/slang/almond/math/skinning.slang`](../shaders/slang/almond/math/skinning.slang) | Same arithmetic across layouts, Projection and correction, Palette sign tie → [`gpu/algebra_cases.cpp`](../tests/gpu/algebra_cases.cpp) |
| `spinor-representations` (6) | [`spin/module.hpp`](../include/almond/math/spin/module.hpp), [`spin/spin2.hpp`](../include/almond/math/spin/spin2.hpp), [`spin/spin3.hpp`](../include/almond/math/spin/spin3.hpp), [`spin/spin4.hpp`](../include/almond/math/spin/spin4.hpp), [`spin/lift.hpp`](../include/almond/math/spin/lift.hpp), [`lie_calculus.cpp`](../tests/lie_calculus.cpp) | Half angle → [`spin_consumer.cpp`](../tests/spin_consumer.cpp) · `phase`<br>Representation homomorphism, Distinct actions → [`spin_consumer.cpp`](../tests/spin_consumer.cpp) · `pauli`<br>Coupled signs → [`spin_consumer.cpp`](../tests/spin_consumer.cpp) · `double_rotation`<br>Full turns, Pair interpolation → [`spin_consumer.cpp`](../tests/spin_consumer.cpp) · `lifting` |
| `tensor-algebra` (5) | [`spaces/tensor_product.hpp`](../include/almond/math/spaces/tensor_product.hpp), [`tensor/product.hpp`](../include/almond/math/tensor/product.hpp), [`tensor/power.hpp`](../include/almond/math/tensor/power.hpp), [`tensor/graded.hpp`](../include/almond/math/tensor/graded.hpp) | Variance despite equal shape → [`tensor_algebra.cpp`](../tests/tensor_algebra.cpp) · `Addable`<br>Unit and ordered dimensions → [`tensor_algebra.cpp`](../tests/tensor_algebra.cpp) · `bind_shape`<br>Repeated generators, Homogeneous unit → [`tensor_algebra.cpp`](../tests/tensor_algebra.cpp) · `words`<br>Distinct full and truncated products → [`tensor_algebra.cpp`](../tests/tensor_algebra.cpp) · `series` |
| `tensor-operations` (5) | [`tensor/contraction.hpp`](../include/almond/math/tensor/contraction.hpp), [`tensor/product.hpp`](../include/almond/math/tensor/product.hpp), [`tensor/map.hpp`](../include/almond/math/tensor/map.hpp), [`tensor/symmetry.hpp`](../include/almond/math/tensor/symmetry.hpp), [`exterior_algebra.cpp`](../tests/exterior_algebra.cpp) | Rectangular contraction → [`tensor_contraction.cpp`](../tests/tensor_contraction.cpp) · `rectangular`<br>Double pairing → [`tensor_contraction.cpp`](../tests/tensor_contraction.cpp) · `double_pairing`<br>Functorial action → [`tensor_maps.cpp`](../tests/tensor_maps.cpp) · `tensor_maps`<br>Ordered coefficients → [`tensor_contraction.cpp`](../tests/tensor_contraction.cpp) · `ordered`<br>Different normalizations → [`tensor_maps.cpp`](../tests/tensor_maps.cpp) · `projections` |
| `vector-calculus` (2) | [`calculus/nabla.hpp`](../include/almond/math/calculus/nabla.hpp), [`calculus/exterior.hpp`](../include/almond/math/calculus/exterior.hpp) | Exact forms → [`forms_ad.cpp`](../tests/forms_ad.cpp) · `forms`<br>Non diagonal Laplacian → [`forms_ad.cpp`](../tests/forms_ad.cpp) · `metric_ad` |

### Состав поставки

В [almond.lua](../almond.lua) сверены пути всех 91 нового или изменённого
публичного заголовка. В сгенерированных проектах Xmake пяти CPU-профилей
`spin/` входит в наборы `almond-math-core` и `almond-math`.
Реализация пакетных операций остаётся в `almond-math-batch`.
Спектральный адаптер вынесен в статическую цель `almond-math-spectral`,
доступную при `eigen = true`. Список внешних требований и `conan.lock`
не изменились. Sophus, smooth, Ceres и libigl используются локальными
инструментами сравнения. Они не требуются для сборки потребителя.
Пакет модулей Slang проверен отдельно от CPU-заголовков.
