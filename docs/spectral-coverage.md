# Спектральные и стохастические методы

Срез `extend-spectral-and-stochastic-math` охватывает 23 спецификации, 80 требований и 113 сценариев. В столбце batch указано, какую работу можно сгруппировать или подготовить заранее. Само наличие пакетного интерфейса не гарантирует ускорения. Прочерк означает отсутствие отдельной реализации в Slang в этом срезе.

| Спецификация и руководство | CPU | Batch | Slang |
|---|---|---|---|
| [batch-conformance](field-batch.md) | Эталоны без SIMD | C++23, SSE2 и AVX2 в измерениях | Отдельные прогоны устройства |
| [batch-transforms](fft-batch.md) | Проверки формы, шага и пересечений | Раздельные каналы FFT, Philox, PSH | Обработка хвостов 32 и 64 |
| [clifford-fourier](clifford-fourier.md) | Эксперимент Cl(3,0), FP64 | Четыре комплексных канала | — |
| [fourier-transforms](fourier.md) | DFT, FFT, DCT I–III, свёртка, корреляция | Планы по осям и рабочая память | C2C, R2C, C2R |
| [gaussian-processes](gaussian-processes.md) | Фактор, прогноз, производные, синтез | predict_mean_into и batch::synthesize | Прогноз и синтез по подготовленным данным |
| [geometry-queries](tangents.md) | MikkTSpace, швы, отражения | Углы граней и явная индексация | — |
| [gpu-conformance](device-fourier.md) | Эталон pocketfft и проверка отчёта | Одинаковые входы и условия | Обе поставки Slang, сравнение с VkFFT |
| [gpu-data-layout](camera-covariance.md) | Явный формат слов, лимиты и версии | Проверка шага и диапазона | SPIR-V и чтение маркеров |
| [gpu-fourier-transforms](device-fourier.md) | План, слоты, зависимости | Пакеты 1D, 2D и 3D | Многопроходная FFT и Блюстейн |
| [markov-chains](markov.md) | Классы, MH, ESS, MCSE, R-hat | Траектории, лаги через FFT | Двоичные переходы и счётчики |
| [matrix-decompositions](gaussian-processes.md) | Строгий Холецкий и фактор PSD | Несколько правых частей | Принимает готовые параметры |
| [monte-carlo-integration](monte-carlo.md) | MC, MIS, QMC, RQMC, бюджет | Оценки по независимым повторам | Локальные веса MIS |
| [polarized-light](polarized-light.md) | Стокс, Мюллер, PSH | Оценка, поворот, фильтрация | Реперы и PSH до L=3 |
| [probability-distributions](probability-laws.md) | Непрерывные, дискретные и составные законы | Таблицы CDF и alias | Узкий набор законов и целые пороги |
| [probability-measures](probability-measures.md) | Типизированные массы, плотности и перенос | Контракты сэмплеров | Локальные веса и PDF |
| [sampling](sampling-streams.md) | Philox, Sobol, стратификация, геометрия | Идентификаторы, маски, выборка поверхности | Потоки и геометрические выборки |
| [shader-math](camera-covariance.md) | Эталоны FP64 и конечные разности | Записи по точкам | SH, PSH, выборка, полная ковариация и AD |
| [spectral-stochastic-conformance](spectral-regression.md) | Аналитика, независимые эталоны | Серии, бюджеты, разложение ошибки | Общие случаи и аппаратные замеры |
| [spherical-harmonics](spherical-harmonics.md) | Вещественные SH, вращение, производные | Несколько каналов | До L=3, включая JVP и VJP |
| [statistical-estimation](probability-laws.md) | Моменты, ковариации, веса и гистограммы | Слияние блоков | Локальная статистика |
| [stochastic-geometry](point-processes.md) | Выборки, спектр, стохастический переход | Массив точек | — |
| [surface-analysis](surface-spectrum.md) | Обобщённый спектр, кластеры, тепловой фильтр | Повторное применение к полям | — |
| [wavelet-transforms](wavelets.md) | Haar, CDF 5/3 и 9/7, меши и сфера | Строки, плитки, объёмы | — |

## Как интерпретировать результаты

- [Сборка и статический анализ](spectral-regression.md), [манифест проверок](../tools/spectral/qualification.json) и [результаты с хешами](spectral-qualification.json). Две поставки Slang, источник и IR, прошли на Intel UHD, UUID 8680a3460c0000000002000000000000. Отсутствие наблюдения strict-fma не влияет на обязательные случаи.
- [Большая FFT](device-fourier.md) охватывает 1D до 2²⁰, 2D до 2048², включая 1920×1080 и 1009×769, 3D до 128³. Общие 100 входов проверены по FP64 pocketfft. В 386 сериях дополнительно различаются схемы выполнения и поставки. На Intel UHD медиана снизилась для всех 100 входов относительно [bf35838](fft-comparison.csv) и для 99 относительно [предыдущей реализации](fft-incremental.csv). VkFFT быстрее на 97 входах. [Сравнение на Tesla T4](fft-portable.md) включает четыре прогона с чередованием порядка и отдельную проверку вещественных FFT на обеих картах. За управление Vulkan отвечает приложение. Адаптированный фрагмент планировщика описан в [уведомлении](../third_party/vkfft-scheduler/NOTICE.md).
- [Касательные](tangents.md) проверены против исходного MikkTSpace. Для треугольников без неоднозначной смежности доступно ядро C++ с прямым чтением атрибутов. [Пять парных замеров](tangent-kernels.csv) включают швы и связные сетки.
- [FFT на CPU](fft-batch.md), [случайные потоки](stream-benchmarks.md) и [поля](field-batch.md) разделяют уже подготовленные плоскости и полный обмен AoS → SoA → AoS. В измерениях нет универсальной границы для переключения на SIMD. Специализированные C++ ядра в benchmarks не выбираются публичным диспетчером. Результаты отдельных запусков в тематических руководствах привязаны к указанным там таблицам. Финальная проверка повторно выполнила измерения DCT, регрессии поля, SH, PSH, полной ковариации и GPU FFT. Часть замеров шла одновременно с CPU-проверками. Для настройки порогов повторите замеры без фоновой нагрузки.
- [Площадь и атрибуты](surface-sampling.md) проверены на двух треугольниках с разрывом UV и сменой знака касательного репера. После интерполяции сверяются угловые атрибуты и моменты P1 по 8192 выборкам.
- В [сквозном тесте](../tests/spectral_consumers.cpp) интенсивность 1+z/2 проектируется независимо на SH и скалярную часть PSH. Сумма показаний взаимно перпендикулярных анализаторов даёт I, разность даёт Q. Абсолютный допуск 10⁻¹².
- Для [карты глубины](spherical-wavelets.md) гибрид с 256 числами даёт RMS 0,08089 при перепроекции, 0,13888 при усечении относительно перенесённых данных и 0,16828 в целом. Эти ошибки не складываются линейно. В отдельном опыте GP для 32 наблюдений и 16 мод получено RMS 0,03073 на 16 отложенных точках. При полном сохранении деталей восстановление меняет прогноз не более чем на 10⁻¹². При четырёх модах интервалы покрыли лишь 6 точек из 16. Эта проверка одного поля не устанавливает калибровку неопределённости.
- В [диагностике цепей](../tests/chain_statistics.cpp) на одной траектории после прогрева сравниваются 1024 лага прямой и линейной FFT-корреляции с допуском 10⁻¹². Погрешность алгоритма отделена от статистического отклонения ESS/число наблюдений от 3/17 на восьми цепях.

## Соглашения обмена

Проверьте `gpu::SpectralLayout{record,modes,observations}.accepts(version,stride_bytes,count,available_bytes)` из [spectral_records.hpp](../include/almond/math/gpu/spectral_records.hpp) перед записью команд. Версия 1 и шаг задаются вне полезных данных. Число мод и наблюдений задаётся только для field. При нулевом размере пакета допустим пустой диапазон с корректным форматом. При смене таблицы или модели отдельно проверяют её ревизию. В таблице индексы начинаются с нуля, смещение в байтах равно индексу слова × 4. F означает FP32, U означает uint32. Отражение проверяет привязки и физический шаг слова. Смысл полей внутри строк проверяется вычислениями с различными входами на устройстве.

| Запись | Слова в порядке хранения | Шаг в словах |
|---|---|---:|
| sh3 | F по индексу l(l+1)+m, нули для неиспользуемых полос | 16 |
| psh3 | F по смещениям 0 I, 16 V, 32 Re, 44 Im. Для двух последних нулевая позиция соответствует l=2, m=−2 | 56 |
| wave_frame, stokes | F тройки a,b,d. Для Стокса дополнительно I,Q,U,V | 9, 13 |
| covariance3, covariance2 | F xx,xy,xz,yy,yz,zz или xx,xy,yy | 6, 3 |
| philox | U четыре слова счётчика, seed, replicate. В проверочном шейдере ещё dimension, контрольное слово, bound, budget | 6 |
| category | U пороги CDF и alias, индекс alias, старшие биты порогов | 4 |
| surface | F граница CDF, U исходная грань, F плотность и три тройки позиций | 12 |
| binary_chain | U идентификатор, шаг, состояние | 3 |
| field | U ревизия, ожидаемая ревизия, M, N. F среднее, дисперсия, шум. M пар (базис,z) и N троек (кросс-ковариация,α,результат прямой подстановки) | 7+2M+3N |

## Воспроизведение

Из корня в PowerShell 7 подготовьте [поставщиков](spectral-providers.md), затем выполните [сборку и регрессии](spectral-regression.md). Сценарий сравнения SH с локальными DirectXMath и LichtFeld нужен для независимой проверки. Эти исходники отсутствуют в графе обычной сборки. Скрипты пакетных измерений требуют MSVC, clang-cl и llvm-objdump. Для прямого сравнения с AVX2 нужен поддерживающий его процессор.

```powershell
./tools/spectral/test-controls.ps1
./tools/spectral/compare-sh.ps1
./tools/spectral/benchmark-controls.ps1
foreach ($s in 'laws','surface','sh','psh') { ./tools/spectral/benchmark-phases.ps1 -Suite $s }
./tools/spectral/tangents.ps1
./tools/spectral/lighting.ps1
./tools/spectral/fft-phases.ps1
foreach ($s in 'wavelets','sphere','markov','points','modes','fields','clifford') {
    ./tools/spectral/series.ps1 -Suite $s
}
./tools/batch/spectral.ps1
./tools/batch/spectral-decisions.ps1 -Test
./tools/batch/spectral-decisions.ps1
./tools/batch/streams.ps1
./tools/spectral/fft-batch.ps1
./tools/spectral/field-batch.ps1
./tools/spectral/qualify.ps1 -CpuOnly
```

Сборка для Vulkan использует VULKAN_SDK и SLANG_ROOT. Для измерений нужны аппаратные временные метки. Выполняйте тесты в окружении, в котором доступен нужный Vulkan-драйвер. Сценарий проверки отчётов требует исходные журналы из build, одних сводных файлов документации недостаточно.

```powershell
almond build project --profile release-gpu --offline --target almond-math-gpu-tests -- -j 2
$package = (./tools/gpu/build.ps1).Path
$reports = @{}
foreach ($p in 'debug-gpu','release-gpu') {
    ./tools/gpu/test.ps1 -Profile $p -Package $package -Validation -SdkLayersOnly
    $reports[$p] = (Get-ChildItem build/gpu/reports -Filter "$p-*.json" |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
}
./tools/gpu/test-camera-diff-report.ps1 -Report $reports['release-gpu']
./tools/spectral/measure-sh.ps1 -Package $package
./tools/spectral/measure-covariance.ps1 -Package $package
./tools/spectral/measure-fft.ps1 -Package $package -Test
./tools/spectral/qualify.ps1 -DebugReport $reports['debug-gpu'] -ReleaseReport $reports['release-gpu']
openspec validate extend-spectral-and-stochastic-math --strict
```

## Сценарии и проверки

Имена соответствуют спецификациям изменения. В группе перечислены входные файлы проверок. Вспомогательные фикстуры и вызываемые функции находятся рядом с ними.

| Спецификация | Сценарии | Код проверки |
|---|---|---|
| batch-conformance | Scalarized hot loop · Packing dominates · Mixed compiler results | [field_kernels.cpp](../benchmarks/batch/field_kernels.cpp), [fft_intrinsics.cpp](../benchmarks/batch/fft_intrinsics.cpp), [spectral-decisions.ps1](../tools/batch/spectral-decisions.ps1) |
| batch-transforms | Channel layout equivalence · Alias preflight · Diverging retries · Zero allocation steady state | [operation_buffers.cpp](../tests/operation_buffers.cpp), [split_fft.cpp](../tests/split_fft.cpp), [stream_ids.cpp](../tests/stream_ids.cpp), [psh_batch.cpp](../tests/psh_batch.cpp), [philox_cases.hpp](../tests/gpu/philox_cases.hpp) |
| clifford-fourier | Signed bivector · Mixed grades · Vector field | [clifford_fourier.cpp](../tests/clifford_fourier.cpp) |
| fourier-transforms | Impulse and energy · Permuted tensor · Preflight failure · Odd and even · Boundary plane · Chebyshev recovery · Finite support | [direct_fourier.cpp](../tests/direct_fourier.cpp), [tensor_fft.cpp](../tests/tensor_fft.cpp), [real_fft.cpp](../tests/real_fft.cpp), [cosine_fft.cpp](../tests/cosine_fft.cpp), [fft_chebyshev.cpp](../tests/fft_chebyshev.cpp), [fft_products.cpp](../tests/fft_products.cpp) |
| gaussian-processes | Invalid geodesic substitution · One noisy observation · Repeated coordinates · Reused covariance · Truncated field | [random_fields.cpp](../tests/random_fields.cpp), [spectral_consumers.cpp](../tests/spectral_consumers.cpp), [fields_cases.hpp](../tests/gpu/fields_cases.hpp) |
| geometry-queries | Mirrored seam · Reflected model · Invalid inputs · Explicit reindexing | [tangent_generation.cpp](../tests/tangent_generation.cpp), [tangent_input.cpp](../tests/tangent_input.cpp), [tangent_indexing.cpp](../tests/tangent_indexing.cpp), [surface_attributes.cpp](../tests/surface_attributes.cpp) |
| gpu-conformance | Missing execution · Dispatch invariants · Wrong permutation · Incomparable execution · Adapters · Resident repetitions | [fft_matrix.cpp](../tests/gpu/fft_matrix.cpp), [vkfft.cpp](../tests/comparison/vkfft.cpp), [qualify.ps1](../tools/spectral/qualify.ps1), [measure-fft.ps1](../tools/spectral/measure-fft.ps1) |
| gpu-data-layout | Padded real rows · Swapped strides · Sentinel records | [spectral_layout.cpp](../tests/spectral_layout.cpp), [host.cpp](../tests/gpu/host.cpp), [camera_full_cases.hpp](../tests/gpu/camera_full_cases.hpp), [psh_cases.hpp](../tests/gpu/psh_cases.hpp), [fourier_cases.cpp](../tests/gpu/fourier_cases.cpp) |
| gpu-fourier-transforms | Multiple passes · Prime dimension · Embedded dispatch · Excessive workspace · Parallel replay · Invalid self conjugate mode | [device_factors.cpp](../tests/device_factors.cpp), [fft_schedule.cpp](../tests/fft_schedule.cpp), [fourier_cases.cpp](../tests/gpu/fourier_cases.cpp), [fft_matrix.cpp](../tests/gpu/fft_matrix.cpp), [fft_chain.hpp](../examples/fft_chain.hpp) |
| markov-chains | Reducible or periodic · Weighted row · Flame transition · Asymmetric proposal · Known stationary correlation · Linear lags | [finite_chains.cpp](../tests/finite_chains.cpp), [chain_statistics.cpp](../tests/chain_statistics.cpp), [markov_cases.hpp](../tests/gpu/markov_cases.hpp) |
| matrix-decompositions | Batched solves · Rank one · Rejected input | [dense_cholesky.cpp](../tests/dense_cholesky.cpp), [eigen_cholesky.cpp](../tests/eigen_cholesky.cpp), [multivariate_normal.cpp](../tests/multivariate_normal.cpp), [random_fields.cpp](../tests/random_fields.cpp) |
| monte-carlo-integration | Analytic integrals · Lost support · Duplicated strategy · Delta path · Linear integrand · No independent repeats · Budget limit | [importance.cpp](../tests/importance.cpp), [mis.cpp](../tests/mis.cpp), [variance_reduction.cpp](../tests/variance_reduction.cpp), [sampling_budget.cpp](../tests/sampling_budget.cpp), [sampling_estimates.cpp](../tests/sampling_estimates.cpp), [mis_cases.hpp](../tests/gpu/mis_cases.hpp) |
| polarized-light | Quarter turn of linear components · Undefined observables · Crossed polarizers · Mode count · Independent angular integration | [stokes.cpp](../tests/stokes.cpp), [mueller.cpp](../tests/mueller.cpp), [psh_projection.cpp](../tests/psh_projection.cpp), [psh_filter.cpp](../tests/psh_filter.cpp), [psh_batch.cpp](../tests/psh_batch.cpp), [spectral_consumers.cpp](../tests/spectral_consumers.cpp), [psh_cases.hpp](../tests/gpu/psh_cases.hpp) |
| probability-distributions | Endpoint behavior · Parameter domain · Directional limit · Empty bins · Singular law · Conditioned interval · Mixture overlap | [univariate.cpp](../tests/univariate.cpp), [continuous_law.cpp](../tests/continuous_law.cpp), [count_law.cpp](../tests/count_law.cpp), [gamma_laws.cpp](../tests/gamma_laws.cpp), [categorical.cpp](../tests/categorical.cpp), [multivariate_normal.cpp](../tests/multivariate_normal.cpp), [von_mises_fisher.cpp](../tests/von_mises_fisher.cpp), [law_composition.cpp](../tests/law_composition.cpp) |
| probability-measures | Incompatible weights · Atomic event · Two intersections · Singular mapping | [probability_measures.cpp](../tests/probability_measures.cpp), [mis.cpp](../tests/mis.cpp), [mis_cases.hpp](../tests/gpu/mis_cases.hpp) |
| sampling | Known answer · Retry isolation · Extreme words · Random access and strata · Triangle weights · Haar action · Holes in face order · Mass moments | [philox.cpp](../tests/philox.cpp), [stratified.cpp](../tests/stratified.cpp), [geometric_draws.cpp](../tests/geometric_draws.cpp), [simplex_draws.cpp](../tests/simplex_draws.cpp), [surface_draws.cpp](../tests/surface_draws.cpp), [surface_attributes.cpp](../tests/surface_attributes.cpp), [sobol_cases.hpp](../tests/gpu/sobol_cases.hpp) |
| shader-math | Frame aware lighting · Parallel observations · Correlated rank one · Symmetric variation · Invalid projection | [harmonic_cases.cpp](../tests/gpu/harmonic_cases.cpp), [fields_cases.hpp](../tests/gpu/fields_cases.hpp), [camera_diff_cases.cpp](../tests/gpu/camera_diff_cases.cpp), [camera_full_cases.hpp](../tests/gpu/camera_full_cases.hpp) |
| spectral-stochastic-conformance | Cancelled sign error · Large comparison · Repeated trials · Separate error sources · Budget comparison | [spectral_consumers.cpp](../tests/spectral_consumers.cpp), [complex_fft.cpp](../tests/complex_fft.cpp), [pocketfft.cpp](../tests/comparison/pocketfft.cpp), [qualify.ps1](../tools/spectral/qualify.ps1), [lighting.ps1](../tools/spectral/lighting.ps1) |
| spherical-harmonics | Canonical axes · Gram matrix · Constant map · Independent action · Constant illumination | [sh_basis.cpp](../tests/sh_basis.cpp), [sh_gram.cpp](../tests/sh_gram.cpp), [sh_projection.cpp](../tests/sh_projection.cpp), [sh_rotation.cpp](../tests/sh_rotation.cpp), [sh_filter.cpp](../tests/sh_filter.cpp), [sh_diff.cpp](../tests/sh_diff.cpp), [harmonics.cpp](../tests/comparison/harmonics.cpp) |
| statistical-estimation | Merged blocks · Cancellation · Weight semantics · Mass versus density | [streaming_moments.cpp](../tests/streaming_moments.cpp), [histogram.cpp](../tests/histogram.cpp), [statistics_cases.hpp](../tests/gpu/statistics_cases.hpp) |
| stochastic-geometry | Subregion counts · Periodic seam · Reference sets · Single triangle | [point_processes.cpp](../tests/point_processes.cpp) |
| surface-analysis | Cut eigenspace · Component constants · Rotated modes | [surface_modes.cpp](../tests/surface_modes.cpp), [modes_google.cpp](../benchmarks/spectral/modes_google.cpp) |
| wavelet-transforms | Odd extent · Negative values · Loss budget · Shared midpoint · Unequal areas · Occlusion boundary | [wavelet_grid.cpp](../tests/wavelet_grid.cpp), [wavelet_mesh.cpp](../tests/wavelet_mesh.cpp), [spherical_details.cpp](../tests/spherical_details.cpp), [spectral_consumers.cpp](../tests/spectral_consumers.cpp), [spherical_field.hpp](../examples/spherical_field.hpp) |
