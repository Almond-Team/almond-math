# Проверка геометрического исчисления и дискретной геометрии

Проверен CPU-срез `extend-geometric-calculus-and-discrete-geometry` относительно [исходного состояния](geometry-baseline.md). Рабочая машина с Windows x64, Intel Core i5-12450H, 12 логическими процессорами. Основная сборка C++23 с MSVC 19.52. Скрипты прямых сравнений и измерения памяти используют Clang 23.1.0 и lld. Входные соглашения, ориентации и границы допусков заданы в исходной проверке и в каждом тесте.

## Как повторить

Из корня проекта в PowerShell с локально разрешёнными зависимостями выполните

```powershell
foreach ($p in 'debug','release','debug-tests','debug-eigen','debug-ad-compare') {
    almond test run --profile $p --offline
    if ($LASTEXITCODE) { throw $p }
}
./tools/geometry/memory.ps1 convergence
./tools/geometry/memory.ps1
```

| Профиль | Успех | Состав |
|---|---:|---|
| debug | 3/3 | domain-tests, ga-consumers, graphics-example |
| release | 3/3 | те же три цели с оптимизацией |
| debug-tests | 6/6 | общие три, FakeIt, snitch и GoogleTest с GoogleMock |
| debug-eigen | 4/4 | общие три и eigen-tests |
| debug-ad-compare | 7/7 | общие три, тестовые фреймворки и eigen-tests |

Числа относятся к запускам целей в каждом профиле. Доменный исполняемый файл регистрирует 55 дополнительных проверок. [Опциональная проверка](../tests/eigen_sparse.cpp) сверяет успешные решения Cholesky и LU с Eigen при абсолютном допуске 10⁻¹² и коды отказов на неопределённой и сингулярной матрицах. Динамические алгоритмы общей цели `almond-math-discrete` обходятся без Eigen. Обязательной зависимости от шейдерного SDK у этих профилей нет.

При наличии локальных исходников в REFERENCE и манифеста профиля debug-eigen отдельно выполнены

```powershell
./tools/geometry/compare.ps1 harmonic
./tools/geometry/compare.ps1 heat
./tools/geometry/compare.ps1 signed
```

[Сравнения с libigl и Geometry Central](discrete-geometry.md) разделяют массовую матрицу, знак, край и регуляризацию. [Знаковая задача](surface-spin.md) проверена отдельной плотной сборкой в Eigen. CGAL и SageMath как исполняемые библиотеки в эти запуски не входили. Контрольные значения и формулы из их примеров перечислены [в описании карт и форм](geometric-calculus.md). Отдельно шейдеры, GPU, сторонние реализации обратного AD и проверки на других архитектурах здесь не запускались.

## Заголовки и диагностика

Сравнили с исходным деревом efd0633, извлечённым отдельно через `git archive`. Семь существующих публичных заголовков компилировались по одному до изменений. В рабочем дереве проверен каждый из 51 затронутого публичного заголовка (44 новых) в отдельном файле с единственным include, `clang++ -Iinclude -std=c++23 -fsyntax-only`. Все начинаются с `#pragma once`. Проверка `clang-format --dry-run -Werror` прошла для 155 файлов C++ и для десяти затронутых файлов исходного дерева.

Проектный `clang-tidy` проверил 96 единиц трансляции в режиме `--driver-mode=cl /std:c++latest /EHsc` с каталогами include, tests и зависимостей сравнения. Ошибок по правилам проекта нет. Диагностика предупреждений остаётся значительной. После исключения повторов одинаковых строк с путём и номером получилось 10 307 предупреждений вместе с транзитивными заголовками. Частые категории — длина имён, скобки в коротких ветвях и доступ к контейнерам по индексу. Для двух существующих точек входа число видимых предупреждений выросло с 54 до 109 и с 4 до 5 вслед за числом записей в списках тестов. Исходная проверка не содержит остальных новых единиц трансляции, поэтому общий счётчик нельзя интерпретировать как число новых дефектов.

## Непрерывная и дискретная задача

[Проверка Стокса](../tests/stokes_solution.cpp) переводит единичный квадрат картой (u,v) ↦ (2u+v,v) в параллелограмм площади 2. Смена карты даёт мировые узлы. На сетках 2×2, 4×4, 8×8 линейная задача Дирихле с граничным значением x воспроизводит градиент (1,0,0) и энергию 2 с допуском 10⁻¹⁰. Ребро хранит среднее двух значений потенциала, умноженное на приращение y. Внешняя производная этой коцепи на каждой грани даёт площадь P1. Спаривание с цепью и с её границей даёт +2 или −2 при смене ориентации с допуском 10⁻¹¹.

[Общие сетки трёх потребителей](../tests/surface_consumers.cpp) включают квадрат с внутренним узлом, две компоненты и кольцо. Для независимых переносов сравниваются гармоническое продолжение, редактирование с ρ=0 и восстановление с начальным погружением. На всех трёх путях проверены положения, относительное искажение и длины. Для обоих спинорных путей проверены интегрируемость и периоды, для восстановления ещё и совпадение класса. Независимый вход без позиций проверяют [метрические примеры](../tests/metric_recovery.cpp).

### Разделение погрешностей

[Серия](../tools/geometry/convergence.cpp) задаёт u=x⁴+y⁴, −Δu=−12(x²+y²), точную границу Дирихле, барицентрическую массу и котангенсную жёсткость на единичном квадрате. Погрешность сетки измерена по максимуму разности прямого решения с узловыми значениями u. Погрешность PCG измерена относительно прямого решения на той же сетке. Предел 1000 итераций.

| N | Допуск PCG | Шаги | Сетка | PCG | Относительная невязка |
|---:|---:|---:|---:|---:|---:|
| 4 | 1e−12 | 5 | 0.017578 | 1.11e−16 | 5.18e−17 |
| 8 | 1e−12 | 21 | 0.004549 | 5.00e−16 | 2.47e−17 |
| 16 | 1e−12 | 50 | 0.001148 | 1.33e−11 | 3.84e−13 |
| 16 | 1e−8 | 38 | 0.001148 | 3.36e−7 | 6.84e−9 |
| 16 | 1e−4 | 22 | 0.001148 | 0.006578 | 7.67e−5 |

При N=16 и допуске 10⁻¹² ограничение одним шагом дало `iteration_limit`. Уменьшение допуска с 10⁻⁸ до 10⁻¹² почти не меняет суммарную ошибку, поскольку при таком шаге сетки уже преобладает ошибка дискретизации.

## Подготовка, повторное применение и изменение метрики

Для измерения использованы существующие цели профиля `release-benchmarks`. Запускайте по очереди после завершения сборок.

```powershell
foreach ($type in 'google','catch2') {
    almond build project --profile release-benchmarks --offline --target "almond-math-$type-benchmarks"
    if ($LASTEXITCODE) { throw $type }
}
$bin='build/almond/xmake/profile-release-benchmarks/artifacts/bin'
& "$bin/almond-math-google-benchmarks.exe" '--benchmark_filter=geometry/' --benchmark_min_time=0.1s --benchmark_repetitions=3 --benchmark_report_aggregates_only=true
if ($LASTEXITCODE) { throw 'Google Benchmark' }
& "$bin/almond-math-catch2-benchmarks.exe" '[geometry]' --benchmark-samples 20 --benchmark-no-analysis
```

В таблице приведены прошедшее время Google Benchmark (медиана трёх повторов) и среднее Catch2 (20 выборок). Время в микросекундах, пик в байтах. Обе цели используют один и тот же набор входов и предварительные проверки. Счётчики C++ `operator new` получены отдельным запуском Clang -O2 без измерения времени. Пик относится к новым одновременно живым запрошенным байтам внутри вызова, исключает стек, накладные расходы и ранее подготовленную память.

| Операция | Google | Catch2 | Выделения | Пик |
|---|---:|---:|---:|---:|
| Создание входной плоскости 32×32 | 12.60 | 18.13 | — | — |
| Подготовка тепла и первый запрос | 1504 | 1564 | 13295 | 538320 |
| Тот же оператор, новый источник | 90.52 | 87.57 | 41 | 18467 |
| Удвоены длины, новая подготовка и запрос | 1512 | 1493 | 13295 | 538320 |
| Подготовка Shape from Metric | 66.72 | 105.17 | 1257 | 4004 |
| Энергия, градиент и матрица L | 26.30 | 45.84 | 62 | 94534 |
| Восстановление без коррекции | 18549 | 24243 | 96169 | 119940 |
| Восстановление с a=0.1 | 1393 | 1514 | 6491 | 108374 |

Для [тепла](../benchmarks/discrete_cases.hpp) 169 вершин, 288 граней, 1081 структурная запись жёсткости. Снимок связности одинаков. Проверены все 169 источников, относительная невязка каждой системы не выше 10⁻¹² и максимальное отклонение от расстояния в плоскости меньше 0.22. При удвоении длин для источника 0 расстояния удвоились с абсолютным допуском 10⁻¹⁰. Смена источника сохраняет обе факторизации и требует двух решений и обработки направления на каждой грани. Смена метрики повторяет обе факторизации. В этом опыте повторный запрос занял около 6% времени первого вызова.

Для [правильного тетраэдра](surface-spin.md) одинаковы связность, длины, зерно 42 и допуски. Повторно используется факторизация проекции. Измерены 239 систем оптимизатора и 1 проекция без обратной связи, 12 систем и 13 проекций с ней. В обеих сериях максимум относительной ошибки длин ниже 3·10⁻⁹. Замеры малого контрольного примера не предсказывают выигрыш на произвольной сетке.

### Дополнительные измерения Google Benchmark

Следующая таблица относится к общему запуску, поэтому отдельные ранние замеры в тематических документах могут отличаться. Время в микросекундах. Сборка, анализ структуры и факторизация приведены отдельно от применения.

| Операция | Время | Выделения | Пик, байт | Работа |
|---|---:|---:|---:|---|
| Сборка трёхдиагональной системы | 16.78 | 40 | 43340 | 256 строк, 766 записей |
| Анализ | 3.14 | 21 | 22710 | 1 структура |
| Смена коэффициента и факторизация | 58.15 | 811 | 62197 | 511 элементов фактора |
| Применение | 1.69 | 1 | 2048 | 1 умножение |
| Решение | 26.55 | 3 | 6144 | 1 правая часть, контроль невязки |
| Снимок связности | 355.36 | 4403 | 220644 | 288 треугольников |
| Сборка DEC | 206.89 | 65 | 144299 | 1081 запись |
| Применение DEC | 2.45 | 1 | 1352 | 1 умножение |
| Четыре младшие моды | 6868 | 4911 | 286688 | 12 итераций, 144 решения |
| Сборка спинорного пучка | 597.25 | 3463 | 408765 | 1224 записи в H |
| Минимум энергии | 13378 | 6311 | 215552 | 18 итераций |
| Знаковая задача | 7114 | 8019 | 278680 | по 4 моды каждого знака |
| Интегрирование поля | 6.62 | 11 | 2520 | 48 рёбер |
| Повторная проекция | 12.96 | 58 | 4312 | 3 правые части |

Нормированная невязка трёхдиагонального решения составила 6.56·10⁻¹⁸. Линейное поле даёт энергию DEC 1 с допуском 10⁻¹⁰. У спинорной проверки 18 вершин, 32 грани, ρ=0, проверены точность проекции и исходный спектральный остаток. Подготовка полярного репера заняла 239 нс, 32 применения его якобиана 182 нс. Для барицентрик с подготовкой и с готовой факторизацией получили 711 и 75.4 нс. Выделения этих коротких вызовов и генерации плоскости отдельно не измерялись.

## Соответствие сценариев проверкам

В таблице сохранены заголовки всех 139 сценариев из 23 разделов спецификации. Одна строка объединяет сценарии с общими проверками. Кроме перечисленных проверок [набор исходных поверхностей](../tests/surface_cases.cpp) фиксирует контрольные сетки. Точки входа общего и дополнительного наборов тестов заданы в [domain_tests](../tests/domain_tests.cpp) и [eigen_tests](../tests/eigen_tests.cpp). Инструменты прямого сравнения и измерений запускаются отдельно приведёнными выше командами.

| Спецификация | Сценарии | Проверки |
|---|---|---|
| `coordinate-charts` | Angular seam, Different axes | [coordinate_axes](../tests/coordinate_axes.cpp) |
|  | Spherical convention | [coordinate_maps](../tests/coordinate_maps.cpp) |
|  | Higher dimension | [chart_atlas](../tests/chart_atlas.cpp) |
|  | Round trip, Coordinate singularity | [coordinate_maps](../tests/coordinate_maps.cpp), [chart_atlas](../tests/chart_atlas.cpp), [chart_derivatives](../tests/chart_derivatives.cpp) |
|  | Orthogonal cases, Oblique patch | [coordinate_frames](../tests/coordinate_frames.cpp) |
| `geometric-fields` | Identical component counts | [geometric_fields](../tests/geometric_fields.cpp) |
|  | Different fibers | [geometric_fields](../tests/geometric_fields.cpp), [transport_paths](../tests/transport_paths.cpp) |
|  | Unit angular vector | [coordinate_frames](../tests/coordinate_frames.cpp) |
|  | Seam and sampling | [indexed_views](../tests/indexed_views.cpp), [geometric_fields](../tests/geometric_fields.cpp) |
|  | Linear scalar | [stokes_solution](../tests/stokes_solution.cpp), [geometric_fields](../tests/geometric_fields.cpp), [simplex_elements](../tests/simplex_elements.cpp) |
| `differential-geometry` | Flat polar connection, Dual factors | [levi_civita](../tests/levi_civita.cpp) |
|  | Great circle, No continuation | [transport_paths](../tests/transport_paths.cpp) |
|  | Change of chart | [transport_paths](../tests/transport_paths.cpp), [surface_curvature](../tests/surface_curvature.cpp) |
|  | Reversed normal | [surface_curvature](../tests/surface_curvature.cpp) |
| `form-calculus` | Polar coframe, Graded product, Dilation | [moving_forms](../tests/moving_forms.cpp) |
|  | Scalar sign | [hodge_dirac](../tests/hodge_dirac.cpp) |
|  | Nonunit covector, Anticommutator | [dirac_symbols](../tests/dirac_symbols.cpp) |
| `geometric-integration` | Reverse traversal, Surface area and failure, Split square, Polar point mass, Unsupported evaluation | [geometric_integrals](../tests/geometric_integrals.cpp) |
|  | Shared diagonal | [surface_loads](../tests/surface_loads.cpp), [geometric_integrals](../tests/geometric_integrals.cpp) |
| `generalized-coordinates` | Boundary limits, Concavity, Tetrahedral cage | [cage_weights](../tests/cage_weights.cpp) |
|  | Additional boundary node, Negative interior weight, Two poses | [cage_deformation](../tests/cage_deformation.cpp) |
| `simplicial-topology` | Coincident positions | [indexed_views](../tests/indexed_views.cpp), [surface_connectivity](../tests/surface_connectivity.cpp) |
|  | Tetrahedral pair, Separate defects, Recoverable orientation | [surface_connectivity](../tests/surface_connectivity.cpp) |
|  | Boundary of boundary, Relative disk, Closed orientable surfaces, Coefficient field | [chain_complexes](../tests/chain_complexes.cpp) |
| `sparse-linear-systems` | Duplicate entries, Invalid buffers | [sparse_storage](../tests/sparse_storage.cpp) |
|  | Indefinite constraint, Rectangular fit, Pinned edge, Changing inputs | [sparse_systems](../tests/sparse_systems.cpp) |
|  | Backend selection | [sparse_systems](../tests/sparse_systems.cpp), [eigen_sparse](../tests/eigen_sparse.cpp) |
| `discrete-exterior-calculus` | Different complexes, Discrete Stokes | [cochain_stokes](../tests/cochain_stokes.cpp), [stokes_solution](../tests/stokes_solution.cpp) |
|  | Two triangles, Signed star, Dual orientation | [triangle_masses](../tests/triangle_masses.cpp) |
|  | Constant vector, Volume element | [whitney_elements](../tests/whitney_elements.cpp) |
|  | Linear energy | [triangle_masses](../tests/triangle_masses.cpp) |
|  | Adjoint test, Closed nonexact form | [hodge_projection](../tests/hodge_projection.cpp) |
| `discrete-differential-geometry` | Hinge motion, Impossible face, Gauss Bonnet | [intrinsic_surfaces](../tests/intrinsic_surfaces.cpp) |
|  | Round surface | [round_surface](../tests/round_surface.cpp) |
|  | Interior loop, Changed mesh | [intrinsic_surfaces](../tests/intrinsic_surfaces.cpp) |
| `surface-analysis` | Global cancellation, Affine extension | [surface_loads](../tests/surface_loads.cpp), [stokes_solution](../tests/stokes_solution.cpp) |
|  | Interior source | [surface_loads](../tests/surface_loads.cpp), [heat_distance](../tests/heat_distance.cpp) |
|  | Multiple sources, Refinement | [heat_distance](../tests/heat_distance.cpp), [heat](../tools/geometry/heat.cpp) |
|  | Two components, Repeated modes | [surface_modes](../tests/surface_modes.cpp) |
| `surface-spin-structures` | Frame signs | [frame_projection](../tests/frame_projection.cpp), [surface_spin](../tests/surface_spin.cpp), [shape_variation](../tests/shape_variation.cpp) |
|  | Invalid domain, Flat vertex, Boundary, Surface families, Gauge versus generator | [rim_diagnostics](../tests/rim_diagnostics.cpp), [surface_spin](../tests/surface_spin.cpp), [surface_connectivity](../tests/surface_connectivity.cpp) |
| `spin-transformations` | Oriented face, Right linearity | [dirac_blocks](../tests/dirac_blocks.cpp) |
|  | Free similarity | [spin_eigenfields](../tests/spin_eigenfields.cpp) |
|  | Spectral branches | [spin_eigenfields](../tests/spin_eigenfields.cpp), [signed](../tools/geometry/signed.cpp) |
|  | Curvature handles | [spin_examples](../tests/spin_examples.cpp) |
|  | Parallel and reversed tangent | [dirac_blocks](../tests/dirac_blocks.cpp) |
|  | Similarity example | [spin_examples](../tests/spin_examples.cpp) |
|  | Scale and handedness, Varying scale | [edge_polynomials](../tests/edge_polynomials.cpp) |
|  | Identity and anchors, Cycle obstruction | [edge_projection](../tests/edge_projection.cpp), [surface_consumers](../tests/surface_consumers.cpp) |
| `shape-from-metric` | No positions, Closed test | [metric_recovery](../tests/metric_recovery.cpp), [shape_inputs](../tests/shape_inputs.cpp) |
|  | Sign and gradient | [shape_variation](../tests/shape_variation.cpp) |
|  | Antipodal and zero weights | [shape_pairs](../tests/shape_pairs.cpp) |
|  | Continuation, Stopped solve | [shape_optimizer](../tests/shape_optimizer.cpp), [metric_recovery](../tests/metric_recovery.cpp) |
|  | Feedback on annulus, Degenerate feedback | [shape_feedback](../tests/shape_feedback.cpp), [frame_projection](../tests/frame_projection.cpp) |
|  | Two triangle hinge, Impossible anchors | [shape_hinge](../tests/shape_hinge.cpp) |
|  | Rim bits | [rim_diagnostics](../tests/rim_diagnostics.cpp) |
|  | Local solution | [metric_recovery](../tests/metric_recovery.cpp), [convergence](../tools/geometry/convergence.cpp) |
| `geometry-conformance` | Sign conversion | [geometry_report](../tests/geometry_report.cpp), [heat](../tools/geometry/heat.cpp) |
|  | Convergence series | [convergence](../tools/geometry/convergence.cpp), [heat_distance](../tests/heat_distance.cpp) |
|  | Independent geometry | [surface_consumers](../tests/surface_consumers.cpp), [metric_recovery](../tests/metric_recovery.cpp), [convergence](../tools/geometry/convergence.cpp) |
|  | Refined spin edit | [spin_conformal](../tests/spin_conformal.cpp) |
|  | Cold and warm runs | [geometry_catch2](../benchmarks/geometry_catch2.cpp), [discrete_google](../benchmarks/discrete_google.cpp), [memory](../tools/geometry/memory.cpp) |
| `tensor-operations` | Identity in oblique coordinates, Invalid identity, Parity and repetition, Contraction identity | [index_symbols](../tests/index_symbols.cpp) |
| `exterior-algebra` | Polar density, Orientation reversing pullback | [volume_form](../tests/volume_form.cpp) |
| `vector-calculus` | Radial field, Surface eigenfunction, Difference across domain, Cylindrical rotation, Composed identities | [curvilinear](../tests/curvilinear.cpp) |
| `geometric-algebra` | Left and right, Ordered factors, Polar unit vector, Embedded tangent | [ordered_derivatives](../tests/ordered_derivatives.cpp) |
| `spinor-representations` | Pauli module, Equivariance, Metric scaling | [dirac_symbols](../tests/dirac_symbols.cpp) |
| `affine-spaces` | Tangent identity, Ray and extrapolation, Reference triangle, Reference tetrahedron | [simplex_elements](../tests/simplex_elements.cpp) |
| `math-views` | Unused vertices and live edits, Corner permutation, Strided positions | [indexed_views](../tests/indexed_views.cpp) |
| `automatic-differentiation` | Polar variations, Cut | [chart_derivatives](../tests/chart_derivatives.cpp) |
|  | Unsymmetric system, Pinned variation | [implicit_solution](../tests/implicit_solution.cpp) |
|  | Two frame variation | [shape_variation](../tests/shape_variation.cpp) |

## Итог

Сверка размеров и выравниваний между двумя единицами трансляции дала те же пары в байтах, что и на исходной ревизии. Для Point, Quat, Element, вектора EGA, бивектора и чётного элемента это соответственно 12/4, 16/4, 12/4, 12/4, 12/4 и 16/4. Проверены контрольные компоненты при передаче по значению. Примеры карт, локальной правки по ρ, переноса с образца и восстановления тетраэдра из документации скомпилированы и выполнены отдельно.

Ограничения интерпретации результатов остаются существенными. Малые эталоны не определяют практический предел размера разреженной задачи. Критерий стационарности не устанавливает изометрию. В [примере кольца](surface-spin.md) выбор класса меняет исход при неизменных длинах. Для открытой поверхности без самосопряжённых граничных условий доступны минимум энергии и реконструкция, а вызов знакового решателя с неэрмитовым пучком отклоняется.

Для завершения проверки выполните `openspec validate extend-geometric-calculus-and-discrete-geometry --strict`. Строгая проверка изменения прошла.
