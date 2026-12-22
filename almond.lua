-- stylua: ignore start
workspace "almond-math"
    backend "xmake"
    cppstd(23)
    defaultprofile "debug"
    options {
        gs_examples = false,
        ffi = false, tests = false, benchmarks = false, eigen = false, fractal_consumers = false, fractal_examples = false,
        spirv = false, vulkan = false, gpu_tests = false, spectral_compare = false, vkfft_compare = false,
        batch_lab = false, batch_highway = false, batch_xsimd = false, ad_compare = false,
        multiprecision = false, exact = false, mpfr = false, numerical_compare = false,
        compact_compare = false, predicate_compare = false, ceres_compare = false, smooth_compare = false,
    }
    qualitysettings { clang_format_config = ".clang-format", clang_tidy_config = ".clang-tidy" }
    package {
        version = "0.1.0",
        main_target = "almond-math",
        components = {
            "almond-math-core", "almond-math", "almond-math-ffi", "almond-math-batch", "almond-math-graph",
            "almond-math-gpu", "almond-math-spirv", "almond-math-vulkan",
            "almond-math-spectral", "almond-math-discrete", "almond-math-transforms", "almond-math-stochastic",
            "almond-math-tangents",
        },
    }

    solutiondir "./"

profile "debug"
profile "release"
profile "release-debug-info"

profile "release-fractals"
    mode "release"
    profilesettings { options = { fractal_consumers = true } }

profile "release-fractal-examples"
    mode "release"
    profilesettings { options = { fractal_examples = true, vulkan = true, multiprecision = true } }

profile "release-gs-examples"
    mode "release"
    profilesettings { options = { gs_examples = true, vulkan = true } }

profile "debug-gpu"
    mode "debug"
    profilesettings { options = { spirv = true, vulkan = true, gpu_tests = true } }

profile "release-gpu"
    mode "release"
    profilesettings { options = { spirv = true, vulkan = true, gpu_tests = true } }

profile "release-spectral-compare"
    mode "release"
    profilesettings { options = { spectral_compare = true } }

profile "release-gpu-compare"
    mode "release"
    profilesettings { options = { spirv = true, vulkan = true, gpu_tests = true, vkfft_compare = true } }

profile "debug-tests"
    mode "debug"
    profilesettings { options = { tests = true } }

profile "release-benchmarks"
    mode "release"
    profilesettings { options = { benchmarks = true } }

profile "release-batch"
    mode "release"
    profilesettings { options = { benchmarks = true, batch_lab = true } }

profile "release-batch-highway"
    mode "release"
    profilesettings { options = { benchmarks = true, batch_lab = true, batch_highway = true } }

profile "release-batch-xsimd"
    mode "release"
    profilesettings { options = { benchmarks = true, batch_lab = true, batch_xsimd = true } }

profile "release-batch-compare"
    mode "release"
    profilesettings { options = { benchmarks = true, batch_lab = true, batch_xsimd = true, batch_highway = true } }

profile "debug-ad-compare"
    mode "debug"
    profilesettings { options = { tests = true, eigen = true, ad_compare = true } }

profile "release-ad-compare"
    mode "release"
    profilesettings { options = { benchmarks = true, eigen = true, ad_compare = true } }

profile "debug-eigen"
    mode "debug"
    profilesettings { options = { eigen = true } }

profile "debug-multiprecision"
    mode "debug"
    profilesettings { options = { multiprecision = true } }

profile "debug-numerical-strict"
    mode "debug"

profile "debug-exact"
    mode "debug"
    profilesettings { options = { multiprecision = true, exact = true } }

profile "debug-mpfr"
    mode "debug"
    profilesettings { options = { mpfr = true } }

profile "debug-numerical-compare"
    mode "debug"
    profilesettings { options = { multiprecision = true, exact = true, mpfr = true, numerical_compare = true } }

profile "release-numerical-compare"
    mode "release"
    profilesettings { options = { multiprecision = true, exact = true, mpfr = true, numerical_compare = true, benchmarks = true } }

profile "debug-shared"
    mode "debug"
    profilesettings { options = { ffi = true } }

profile "release-shared"
    mode "release"
    profilesettings { options = { ffi = true } }

-- Keep SDK-specific and exchange headers in their own components.
local function cpu_headers()
    headers {
        "include/almond/math/batch.hpp", "include/almond/math/graphics.hpp",
        "include/almond/math/linalg.hpp", "include/almond/math/numeric.hpp",
        "include/almond/math/sampling.hpp", "include/almond/math/sum.hpp", "include/almond/math/tensor.hpp",
        "include/almond/math/batch/**/*.hpp", "include/almond/math/core/**/*.hpp",
        "include/almond/math/spaces/**/*.hpp", "include/almond/math/tensor/**/*.hpp",
        "include/almond/math/exterior/**/*.hpp", "include/almond/math/lie/**/*.hpp",
        "include/almond/math/ga/**/*.hpp", "include/almond/math/geometry/**/*.hpp",
        "include/almond/math/graphics/**/*.hpp", "include/almond/math/interop/coefficients.hpp",
        "include/almond/math/linalg/**/*.hpp", "include/almond/math/numeric/**/*.hpp",
        "include/almond/math/numbers.hpp", "include/almond/math/numbers/**/*.hpp",
        "include/almond/math/dynamics.hpp", "include/almond/math/dynamics/**/*.hpp",
        "include/almond/math/fractals.hpp", "include/almond/math/fractals/**/*.hpp",
        "include/almond/math/gs.hpp", "include/almond/math/gs/**/*.hpp",
        "include/almond/math/calculus.hpp", "include/almond/math/calculus/**/*.hpp",
        "include/almond/math/polynomial.hpp", "include/almond/math/polynomial/**/*.hpp",
        "include/almond/math/roots.hpp", "include/almond/math/roots/**/*.hpp",
        "include/almond/math/interpolation.hpp", "include/almond/math/interpolation/**/*.hpp",
        "include/almond/math/coordinates/**/*.hpp", "include/almond/math/fields/**/*.hpp",
        "include/almond/math/topology/**/*.hpp", "include/almond/math/discrete/**/*.hpp",
        "include/almond/math/spin/**/*.hpp", "include/almond/math/storage/**/*.hpp",
    }
end

project "almond-math-core"
    kind "header-only"
    cpu_headers()
    publicincludedirs { "include" }

project "almond-math-multiprecision"
    targetsettings {
        kind = "header-only", when = { options = { multiprecision = true } },
        public_deps = { "almond-math-core" },
    }
    headers { "include/almond/math/interop/multiprecision.hpp", "include/almond/math/interop/zoom*.hpp" }

project "almond-math-exact"
    targetsettings {
        kind = "static", when = { options = { exact = true } },
        public_deps = { "almond-math-multiprecision" },
    }
    headers { "include/almond/math/interop/exact.hpp" }
    files { "src/interop/exact.cpp", "src/interop/isolation.cpp" }

project "almond-math-mpfr"
    targetsettings {
        kind = "header-only", when = { options = { mpfr = true } },
        public_deps = { "almond-math-core" },
    }
    headers { "include/almond/math/interop/mpfr.hpp" }

project "almond-math-predicate-reference"
    targetsettings {
        kind = "static", when = { options = { predicate_compare = true } },
        sources = { "REFERENCE/predicates/predicates.c" }, cflags = { "/fp:strict" },
    }
    publicincludedirs { "REFERENCE/predicates" }

project "almond-math-interval-comparison"
    targetsettings {
        kind = "static", when = { options = { numerical_compare = true } },
        sources = { "tests/cases/interval_reference.cpp" }, cxxflags = { "/fp:strict" },
    }
    targetdeps { "almond-math-multiprecision" }

project "almond-math-numerical-tests"
    kind "test"
    files { "tests/ode.cpp", "tests/quadrature.cpp", "tests/interpolation.cpp", "tests/roots.cpp",
            "tests/polynomial.cpp", "tests/multicomplex.cpp" }
    targetvariant {
        when = { options = { compact_compare = true } },
        private_includes = { "REFERENCE/Imath/src/Imath", "build/numerical/imath/config" },
        private_defines = { "ALMOND_TEST_IMATH" },
    }
    targetvariant {
        when = { options = { smooth_compare = true } },
        private_includes = { "tests/smooth-config", "REFERENCE/smooth/include" },
        sources = { "tests/polynomial_smooth.cpp" }, private_defines = { "ALMOND_TEST_SMOOTH" },
    }
    targetvariant {
        when = { options = { ceres_compare = true, eigen = true } },
        deps = { "almond-math-eigen" }, sources = { "tests/polynomial_ceres.cpp" },
        private_includes = { "tests/ceres-config", "REFERENCE/ceres-solver/include", "REFERENCE/ceres-solver/internal" },
        private_defines = { "ALMOND_TEST_CERES" }, cxxflags = { "/fp:strict" },
    }

    files { "tests/numerical_profiles.cpp", "tests/precision_contracts.cpp", "tests/precision_peer.cpp",
            "tests/numerical_cost.cpp", "tests/compact_numbers.cpp", "tests/fixed_accumulation.cpp", "tests/intervals.cpp" }
    targetdeps { "almond-math-core" }
    targetvariant { when = { profiles = { "debug-numerical-strict" } }, cxxflags = { "/fp:strict" } }
    targetvariant { when = { profiles = { "debug", "release" } }, cxxflags = { "/fp:precise" } }
    targetvariant {
        when = { options = { multiprecision = true } }, deps = { "almond-math-multiprecision" },
        sources = { "tests/multiprecision.cpp", "tests/precision_ranges.cpp", "tests/interval_exact.cpp", "tests/expansion_exact.cpp" },
        private_defines = { "ALMOND_TEST_MULTIPRECISION" },
    }
    targetvariant {
        when = { options = { exact = true } }, deps = { "almond-math-exact" },
        private_defines = { "ALMOND_TEST_EXACT" }, sources = { "tests/exact_roots.cpp" },
    }
    targetvariant {
        when = { options = { mpfr = true } }, deps = { "almond-math-mpfr" },
        sources = { "tests/mpfr.cpp" },
        private_defines = { "ALMOND_TEST_MPFR" },
    }
    targetvariant {
        when = { options = { numerical_compare = true } },
        deps = { "almond-math-interval-comparison" },
        sources = { "tests/numerical_compare.cpp", "tests/numerical_conformance.cpp" }, private_defines = { "ALMOND_TEST_NUMERICAL_COMPARE" },
    }
    targetvariant {
        when = { options = { multiprecision = true, predicate_compare = true } },
        deps = { "almond-math-predicate-reference" }, sources = { "tests/orientation_reference.cpp" },
        private_defines = { "ALMOND_TEST_PREDICATES" },
    }

project "almond-math"
    kind "static"
    files { "src/library.cpp", "src/sum.cpp" }
    cpu_headers()
    publicincludedirs { "include" }
    targetdeps { "almond-math-core" }

project "almond-math-graph"
    targetsettings {
        kind = "static",
        public_deps = { "almond-math-core" },
    }
    files { "src/graph/*.cpp" }
    headers { "include/almond/math/graph.hpp", "include/almond/math/graph/**/*.hpp" }
    publicincludedirs { "include" }

project "almond-math-discrete"
    targetsettings {
        kind = "static",
        public_deps = { "almond-math-core" },
    }
    files { "src/discrete/*.cpp" }
    headers { "include/almond/math/topology/**/*.hpp", "include/almond/math/discrete/**/*.hpp",
              "include/almond/math/linalg/sparse/**/*.hpp" }
    publicincludedirs { "include" }

project "almond-math-tangents"
    targetsettings {
        kind = "static",
        public_deps = { "almond-math-core" },
        private_includes = { "third_party/mikktspace" },
        sources = { "third_party/mikktspace/mikktspace.c", "src/geometry/tangents.cpp",
                    "src/geometry/mikk_triangles.cpp" },
        cflags = { "/fp:precise" },
        cxxflags = { "/fp:precise" },
    }

project "almond-math-transforms"
    targetsettings {
        kind = "static",
        public_deps = { "almond-math-core" },
    }
    files { "src/spectral/*.cpp" }
    headers { "include/almond/math/spectral/**/*.hpp", "include/almond/math/polarization/**/*.hpp" }
    publicincludedirs { "include" }

project "almond-math-stochastic"
    targetsettings {
        kind = "static",
        public_deps = { "almond-math-core" },
    }
    files { "src/probability/*.cpp" }
    headers { "include/almond/math/probability/**/*.hpp", "include/almond/math/sampling/**/*.hpp",
              "include/almond/math/statistics/**/*.hpp", "include/almond/math/monte_carlo/**/*.hpp" }
    publicincludedirs { "include" }

project "almond-math-batch"
    targetsettings {
        kind = "static",
        public_deps = { "almond-math-core" },
    }
    files { "src/batch.cpp", "src/batch_actions.cpp", "src/batch_sampling.cpp", "src/batch_skinning.cpp", "src/batch_rsqrt.cpp", "src/batch_rsqrt_avx.cpp" }
    files { "src/batch_philox.cpp" }
    files { "src/batch_splats.cpp" }
    headers { "include/almond/math/batch.hpp", "include/almond/math/batch/**/*.hpp" }
    publicincludedirs { "include" }

-- Manifest evaluation also runs for SDK-free CPU profiles.
local sdk = env("VULKAN_SDK")
local function sdk_paths(link)
    if sdk and sdk ~= "" then
        externalincludedirs { pathjoin(sdk, "Include") }
        if link then
            externallibdirs { pathjoin(sdk, "Lib") }
        end
    end
end

project "almond-math-gpu"
    targetsettings { kind = "header-only", public_deps = { "almond-math-core" } }
    headers { "include/almond/math/gpu.hpp", "include/almond/math/gpu/**/*.hpp" }

project "almond-math-spirv"
    targetsettings {
        kind = "static",
        when = { options = { spirv = true } },
        public_deps = { "almond-math-gpu" },
    }
    headers { "include/almond/math/interop/spirv/*.hpp" }
    files { "src/interop/spirv/*.cpp" }
    sdk_paths(true)

project "almond-math-vulkan"
    targetsettings {
        kind = "header-only",
        when = { options = { vulkan = true } },
        public_deps = { "almond-math-gpu" },
    }
    headers { "include/almond/math/interop/vulkan/*.hpp" }
    sdk_paths(false)

project "almond-math-gpu-tests"
    kind "test"
    targetwhen { options = { gpu_tests = true } }
    targetdeps { "almond-math-spirv", "almond-math-vulkan", "almond-math-batch", "almond-math-stochastic",
                 "almond-math-discrete", "almond-math-transforms" }
    files { "tests/gpu/**/*.cpp" }
    sdk_paths(true)
    syslinks { "vulkan-1" }
    targetvariant { when = { profiles = { "debug-gpu" } }, syslinks = { "SPIRV-Toolsd", "spirv-cross-cored" } }
    targetvariant { when = { profiles = { "release-gpu", "release-gpu-compare" } }, syslinks = { "SPIRV-Tools", "spirv-cross-core" } }
    targetvariant {
        when = { options = { vkfft_compare = true } },
        private_defines = { "ALMOND_TEST_VKFFT" },
        private_includes = {
            "build/spectral/providers/VkFFT/vkFFT", "build/spectral/providers/pocketfft",
        },
        sources = { "tests/comparison/vkfft.cpp", "tests/comparison/pocketfft.cpp" },
        syslinks = { "glslang", "MachineIndependent", "GenericCodeGen", "OSDependent", "SPIRV", "SPIRV-Tools-opt" },
    }
    if sdk and sdk ~= "" then
        targetvariant {
            when = { options = { vkfft_compare = true } },
            external_includes = { pathjoin(sdk, "Include/glslang/Include") },
        }
    end

local function gs_example(name)
    project("almond-math-gs-" .. name)
    kind "executable"
    targetwhen { options = { gs_examples = true } }
    files { "examples/gs/window.cpp", "examples/gs/" .. name .. ".cpp" }
    targetdeps { "almond-math-batch" }
    syslinks { "user32", "gdi32" }
    if name == "viewer" or name == "dynamic" then
        files { "examples/gs/gpu.cpp" }
        targetdeps { "almond-math-vulkan" }
        sdk_paths(true)
        syslinks { "vulkan-1" }
    end
end
gs_example("procedural")
gs_example("viewer")
gs_example("editor")
gs_example("directional")
gs_example("dynamic")

local function fractal_example(name)
    project(name)
    kind "executable"
    targetwhen { options = { fractal_examples = true } }
    files { "examples/fractals/window.cpp", "examples/fractals/" .. name .. ".cpp" }
    targetdeps { "almond-math-vulkan", "almond-math-graph", "almond-math-batch" }
    if name == "explorer" then targetdeps { "almond-math-multiprecision" } end
    if name == "flame_studio" or name == "formula_playground" then targetdeps { "almond-math-stochastic" } end
    sdk_paths(true)
    syslinks { "vulkan-1", "user32", "gdi32" }
end
fractal_example("explorer")
fractal_example("formula_playground")
fractal_example("flame_studio")
fractal_example("multidimensional")

project "almond-math-graphics-example"
    kind "test"
    files { "examples/graphics_pipeline.cpp" }
    targetdeps { "almond-math-core" }

project "almond-math-fractal-zoom"
    kind "test"
    targetwhen { options = { multiprecision = true } }
    files { "tests/fractals/zoom.cpp" }
    targetdeps { "almond-math-graph", "almond-math-multiprecision" }

project "almond-math-fractal-headers"
    kind "test"
    targetwhen { options = { fractal_consumers = true } }
    files { "tests/fractals/headers.cpp" }
    targetdeps { "almond-math-core" }

project "almond-math-fractal-frames"
    kind "test"
    targetwhen { options = { fractal_consumers = true } }
    files { "examples/fractals/frames.cpp" }
    targetdeps { "almond-math-graph" }

project "almond-math-fractal-linked"
    kind "test"
    targetwhen { options = { fractal_consumers = true } }
    files { "tests/fractals/linked.cpp" }
    targetdeps { "almond-math-graph", "almond-math-batch" }

project "almond-math-ga-consumers"
    kind "test"
    files {
        "tests/ga_consumers.cpp",
        "tests/ga_differential.cpp",
        "tests/spin_consumer.cpp",
        "tests/conformal_consumer.cpp",
        "tests/projective_consumer.cpp",
        "tests/ega3_consumer.cpp",
        "tests/pga3_consumer.cpp",
        "tests/cga3_consumer.cpp",
    }
    targetdeps { "almond-math-core" }

project "almond-math-ffi"
    targetsettings {
        kind = "shared",
        when = { options = { ffi = true } },
        private_defines = { "ALMOND_MATH_FFI_BUILD" },
    }
    files { "bindings/c/src/ffi.cpp" }
    headers { "bindings/c/include/almond/math/ffi.h" }
    publicincludedirs { "bindings/c/include" }
    targetdeps { "almond-math-core" }

project "almond-math-domain-tests"
    kind "test"
    targetvariant {
        when = { options = { spectral_compare = true } },
        private_defines = { "ALMOND_TEST_POCKETFFT" },
        private_includes = { "build/spectral/providers/pocketfft" },
        sources = { "tests/comparison/pocketfft.cpp" },
    }
    files {
        "tests/spectral_layout.cpp",
        "tests/probability_measures.cpp",
        "tests/univariate.cpp",
        "tests/count_law.cpp",
        "tests/continuous_law.cpp",
        "tests/gamma_laws.cpp",
        "tests/von_mises_fisher.cpp",
        "tests/law_composition.cpp",
        "tests/dense_cholesky.cpp",
        "tests/multivariate_normal.cpp",
        "tests/streaming_moments.cpp",
        "tests/histogram.cpp",
        "tests/categorical.cpp",
        "tests/geometric_draws.cpp",
        "tests/spectral_consumers.cpp",
        "tests/clifford_fourier.cpp",
        "tests/random_fields.cpp",
        "tests/point_processes.cpp",
        "tests/chain_statistics.cpp",
        "tests/finite_chains.cpp",
        "tests/spherical_details.cpp",
        "tests/wavelet_mesh.cpp",
        "tests/wavelet_grid.cpp",
        "tests/fft_schedule.cpp",
        "tests/device_factors.cpp",
        "tests/fft_products.cpp",
        "tests/fft_chebyshev.cpp",
        "tests/cosine_fft.cpp",
        "tests/split_fft.cpp",
        "tests/tensor_fft.cpp",
        "tests/real_fft.cpp",
        "tests/complex_fft.cpp",
        "tests/direct_fourier.cpp",
        "tests/fourier_layout.cpp",
        "tests/psh_batch.cpp",
        "tests/psh_filter.cpp",
        "tests/psh_projection.cpp",
        "tests/mueller.cpp",
        "tests/stokes.cpp",
        "tests/sh_filter.cpp",
        "tests/sh_diff.cpp",
        "tests/sh_rotation.cpp",
        "tests/sh_gram.cpp",
        "tests/sh_projection.cpp",
        "tests/sh_basis.cpp",
        "tests/sampling_budget.cpp",
        "tests/sampling_estimates.cpp",
        "tests/variance_reduction.cpp",
        "tests/mis.cpp",
        "tests/importance.cpp",
        "tests/surface_attributes.cpp",
        "tests/surface_draws.cpp",
        "tests/simplex_draws.cpp",
        "tests/sampling_v1.cpp",
        "tests/philox.cpp",
        "tests/stratified.cpp",
        "tests/stream_ids.cpp",
        "tests/tangent_input.cpp",
        "tests/tangent_generation.cpp",
        "tests/tangent_indexing.cpp",
        "tests/operation_buffers.cpp",
        "tests/spectral_peer.cpp",
        "tests/foundations_layout.cpp",
        "tests/surface_consumers.cpp",
        "tests/stokes_solution.cpp",
        "tests/rim_diagnostics.cpp",
        "tests/metric_recovery.cpp",
        "tests/shape_hinge.cpp",
        "tests/shape_feedback.cpp",
        "tests/frame_projection.cpp",
        "tests/shape_optimizer.cpp",
        "tests/shape_variation.cpp",
        "tests/shape_pairs.cpp",
        "tests/shape_inputs.cpp",
        "tests/spin_conformal.cpp",
        "tests/edge_projection.cpp",
        "tests/edge_polynomials.cpp",
        "tests/spin_examples.cpp",
        "tests/spin_eigenfields.cpp",
        "tests/dirac_blocks.cpp",
        "tests/surface_spin.cpp",
        "tests/surface_modes.cpp",
        "tests/heat_distance.cpp",
        "tests/surface_loads.cpp",
        "tests/cage_deformation.cpp",
        "tests/round_surface.cpp",
        "tests/intrinsic_surfaces.cpp",
        "tests/hodge_projection.cpp",
        "tests/whitney_elements.cpp",
        "tests/triangle_masses.cpp",
        "tests/cochain_stokes.cpp",
        "tests/implicit_solution.cpp",
        "tests/sparse_systems.cpp",
        "tests/sparse_storage.cpp",
        "tests/chain_complexes.cpp",
        "tests/surface_connectivity.cpp",
        "tests/indexed_views.cpp",
        "tests/cage_weights.cpp",
        "tests/simplex_elements.cpp",
        "tests/geometric_integrals.cpp",
        "tests/ordered_derivatives.cpp",
        "tests/surface_curvature.cpp",
        "tests/transport_paths.cpp",
        "tests/levi_civita.cpp",
        "tests/dirac_symbols.cpp",
        "tests/hodge_dirac.cpp",
        "tests/moving_forms.cpp",
        "tests/curvilinear.cpp",
        "tests/volume_form.cpp",
        "tests/chart_derivatives.cpp",
        "tests/coordinate_frames.cpp",
        "tests/geometric_fields.cpp",
        "tests/chart_atlas.cpp",
        "tests/coordinate_maps.cpp",
        "tests/coordinate_axes.cpp",
        "tests/index_symbols.cpp",
        "tests/geometry_report.cpp",
        "tests/surface_cases.cpp",
        "tests/algebra_layout.cpp",
        "tests/prepared_batch.cpp",
        "tests/skinning.cpp",
        "tests/pose_camera.cpp",
        "tests/lie_ad.cpp",
        "tests/forms_ad.cpp",
        "tests/tensor_ad.cpp",
        "tests/lie_calculus.cpp",
        "tests/lie_algebras.cpp",
        "tests/lie_groups.cpp",
        "tests/subspaces.cpp",
        "tests/exterior_algebra.cpp",
        "tests/factorizations.cpp",
        "tests/tensor_algebra.cpp",
        "tests/tensor_contraction.cpp",
        "tests/tensor_maps.cpp",
        "tests/algebra_cases.cpp",
        "tests/differentiation_cases.cpp",
        "tests/algebra_traits.cpp",
        "tests/coefficient_capabilities.cpp",

        "tests/planar_numbers.cpp",
        "tests/quaternion_numbers.cpp",
        "tests/dual_motion.cpp",
        "tests/graph_contracts.cpp",
        "tests/graph_lifetime.cpp",
        "tests/graph_scene.cpp",
        "tests/fractals/counters.cpp",
        "tests/fractals/expression.cpp",
        "tests/fractals/composition.cpp",
        "tests/fractals/parameters.cpp",
        "tests/fractals/dimension.cpp",
        "tests/fractals/tangent.cpp",
        "tests/fractals/returns.cpp",
        "tests/fractals/flows.cpp",
        "tests/fractals/maps.cpp",
        "tests/fractals/sections.cpp",
        "tests/fractals/instances.cpp",
        "tests/fractals/lsystem.cpp",
        "tests/fractals/cells.cpp",
        "tests/fractals/curves.cpp",
        "tests/fractals/traversal.cpp",
        "tests/fractals/accumulate.cpp",
        "tests/fractals/streams.cpp",
        "tests/fractals/catalogue.cpp",
        "tests/fractals/flame.cpp",
        "tests/fractals/choices.cpp",
        "tests/fractals/branch.cpp",
        "tests/fractals/grid.cpp",
        "tests/fractals/isosurface.cpp",
        "tests/fractals/march.cpp",
        "tests/fractals/distance.cpp",
        "tests/fractals/spatial.cpp",
        "tests/fractals/fold.cpp",
        "tests/fractals/extensions.cpp",
        "tests/fractals/algebraic.cpp",
        "tests/fractals/sage.cpp",
        "tests/fractals/octonion.cpp",
        "tests/fractals/julibrot.cpp",
        "tests/fractals/slice.cpp",
        "tests/fractals/rotation.cpp",
        "tests/fractals/projection.cpp",
        "tests/fractals/rectangular.cpp",
        "tests/fractals/frame.cpp",
        "tests/fractals/schedule.cpp",
        "tests/fractals/density.cpp",
        "tests/fractals/variation.cpp",
        "tests/fractals/basins.cpp",
        "tests/fractals/critical.cpp",
        "tests/fractals/complex.cpp",
        "tests/fractals/powers.cpp",
        "tests/fractals/publication.cpp",
        "tests/fractals/versions.cpp",
        "tests/fractals/selection.cpp",
        "tests/fractals/graph.cpp",
        "tests/fractals/batch.cpp",
        "tests/fractals/checkpoint.cpp",
        "tests/fractals/observations.cpp",
        "tests/fractals/stopping.cpp",
        "tests/differences.cpp",
        "tests/forward_ad.cpp",
        "tests/reverse_ad.cpp",
        "tests/higher_ad.cpp",
        "tests/vector_calculus.cpp",
        "tests/camera_ad.cpp",
        "tests/shared_loss.cpp",
        "tests/core_types.cpp",
        "tests/linear_algebra.cpp",
        "tests/linalg_facade.cpp",
        "tests/linalg_numeric.cpp",
        "tests/numerical.cpp",
        "tests/semantic_geometry.cpp",
        "tests/camera.cpp",
        "tests/cpu_graphics.cpp",
        "tests/math_views.cpp",
        "tests/geometric_algebra.cpp",
        "tests/ga_products.cpp",
        "tests/ga_applications.cpp",
        "tests/cga.cpp",
        "tests/batch_transforms.cpp",
        "tests/batch_boundaries.cpp",
        "tests/batch_reference.cpp",
        "tests/batch_numeric.cpp",
        "tests/batch_sampling.cpp",
        "tests/domain_tests.cpp",
        "tests/gs/baseline.cpp",
        "tests/gs/motion_ad.cpp",
        "tests/gs/appearance_ad.cpp",
        "tests/gs/batch.cpp",
        "tests/gs/projection_ad.cpp",
        "tests/gs/graph.cpp",
        "tests/gs/temporal.cpp",
        "tests/gs/processing.cpp",
        "tests/gs/conditional_ad.cpp",
        "tests/gs/motion.cpp",
        "tests/gs/appearance.cpp",
        "tests/gs/conditional.cpp",
        "tests/gs/editing.cpp",
        "tests/gs/projection.cpp",
        "tests/gpu_layout.cpp",
    }
    targetdeps {
        "almond-math-batch", "almond-math-gpu", "almond-math-graph", "almond-math-discrete",
        "almond-math-transforms", "almond-math-stochastic", "almond-math-tangents",
    }

-- tools/calculus/providers.ps1 exports these two immutable Git trees.
local function ad_providers(source)
    targetvariant {
        when = { options = { ad_compare = true } },
        sources = { source, "tests/cases/reverse_provider.cpp" },
        private_includes = {
            "build/ad/autodiff-b0a4feff5b2a61262e94305452ac53369fe35e75",
            "build/ad/ceres-b9ed99694a5604fe36ce501950ddf113f81913a8/include",
        },
        deps = { "almond-math-eigen", "almond-math-graph" },
    }
end

project "almond-math-tests"
    kind "test"
    targetwhen { options = { tests = true } }
    files { "tests/core_gtest.cpp" }
    ad_providers("tests/ad_providers.cpp")
    targetdeps { "almond-math-core" }

project "almond-math-snitch-tests"
    kind "test"
    targetwhen { options = { tests = true } }
    files { "tests/core_snitch.cpp" }
    targetdeps { "almond-math-core" }

project "almond-math-fakeit-tests"
    kind "test"
    targetwhen { options = { tests = true } }
    files { "tests/core_fakeit.cpp" }
    targetdeps { "almond-math-core" }

project "almond-batch-lab-avx2"
    targetsettings {
        kind = "static",
        when = { options = { batch_lab = true } },
        sources = { "benchmarks/batch/avx2.cpp" },
        cxxflags = { "/arch:AVX2", "/fp:precise" },
    }
    targetvariant { when = { options = { batch_highway = true } }, sources = { "benchmarks/batch/highway_avx.cpp" } }
    targetvariant { when = { options = { batch_xsimd = true } }, sources = { "benchmarks/batch/xsimd_avx.cpp" } }

project "almond-math-google-benchmarks"
    targetvariant {
        when = { options = { exact = true } },
        deps = { "almond-math-exact" }, sources = { "benchmarks/roots_google.cpp" },
    }
    kind "benchmark"
    targetvariant {
        when = { options = { predicate_compare = true } },
        deps = { "almond-math-predicate-reference" },
        sources = { "benchmarks/orientation_google.cpp" },
    }
    ad_providers("benchmarks/ad_providers.cpp")
    targetwhen { options = { benchmarks = true } }
    targetvariant {
        when = { options = { numerical_compare = true } },
        deps = { "almond-math-multiprecision", "almond-math-mpfr", "almond-math-interval-comparison" },
        sources = { "benchmarks/precision_google.cpp", "benchmarks/interval_google.cpp", "benchmarks/approximation_google.cpp", "benchmarks/quadrature_google.cpp", "benchmarks/ode_google.cpp" },
    }
    targetvariant {
        when = { options = { compact_compare = true } },
        private_includes = { "REFERENCE/Imath/src/Imath", "build/numerical/imath/config" },
        sources = { "benchmarks/compact_google.cpp" },
    }
    targetvariant {
        when = { options = { batch_lab = true } },
        private_defines = { "ALMOND_BATCH_LAB" },
        sources = {
            "tests/batch_reference.cpp", "benchmarks/batch_stages.cpp", "benchmarks/skin_stages.cpp",
            "benchmarks/batch/cpp.cpp", "benchmarks/batch/suite.cpp", "benchmarks/batch/sse2.cpp",
            "benchmarks/batch/distributions.cpp",
            "benchmarks/batch/layouts.cpp",
            "benchmarks/batch/stream_soa.cpp", "benchmarks/batch/stream_scalar.cpp", "benchmarks/batch/stream_google.cpp",
            "benchmarks/batch/fft_scalar.cpp", "benchmarks/batch/fft_independent.cpp",
            "benchmarks/batch/fft_adjacent.cpp", "benchmarks/batch/fft_google.cpp",
        },
        cxxflags = { "/fp:precise", "/arch:SSE2" },
        deps = { "almond-batch-lab-avx2" },
    }
    targetvariant {
        when = { options = { batch_highway = true } },
        private_defines = { "ALMOND_BATCH_HIGHWAY" }, sources = { "benchmarks/batch/highway.cpp" },
    }
    targetvariant {
        when = { options = { batch_xsimd = true } },
        private_defines = { "ALMOND_BATCH_XSIMD" }, sources = { "benchmarks/batch/xsimd.cpp" },
    }
    files {
        "benchmarks/google_main.cpp",
        "benchmarks/graph_scene.cpp",
        "benchmarks/fractals/orbit_google.cpp",
        "benchmarks/gs/activation_google.cpp",
        "benchmarks/fractals/graph.cpp",
        "benchmarks/fractals/batch.cpp",
        "benchmarks/fractals/algebra.cpp",
        "benchmarks/fractals/formula.cpp",
        "benchmarks/fractals/paired.cpp",
        "benchmarks/fractals/flow.cpp",
        "benchmarks/fractals/recursive.cpp",
        "benchmarks/fractals/flame.cpp",
        "benchmarks/graph_operations.cpp",
        "benchmarks/graph_lifecycle.cpp",
        "benchmarks/graph_reference.cpp",
        "benchmarks/forward_ad.cpp",
        "benchmarks/reverse_ad.cpp",
        "benchmarks/higher_ad.cpp",
        "benchmarks/camera_ad.cpp",
        "benchmarks/core_google.cpp",
        "benchmarks/matrix_action.cpp",
        "benchmarks/algebra_google.cpp",
        "benchmarks/tensor_google.cpp",
        "benchmarks/factorization_google.cpp",
        "benchmarks/exterior_google.cpp",
        "benchmarks/pose_google.cpp",
        "benchmarks/lie_google.cpp",
        "benchmarks/spin_google.cpp",
        "benchmarks/conformal_google.cpp",
        "benchmarks/projective_google.cpp",
        "benchmarks/projection_google.cpp",
        "benchmarks/geometry_google.cpp",
        "benchmarks/discrete_google.cpp",
        "benchmarks/surface_spin_google.cpp",
        "benchmarks/tangent_stages_google.cpp",
        "benchmarks/numeric_google.cpp",
        "benchmarks/numerical_cost_google.cpp",
        "benchmarks/spectral/fourier_google.cpp", "benchmarks/spectral/sampling_google.cpp",
        "benchmarks/spectral/probability_google.cpp",
        "benchmarks/spectral/surface_google.cpp",
        "benchmarks/spectral/lighting_google.cpp",
        "benchmarks/spectral/sh_google.cpp",
        "benchmarks/spectral/psh_google.cpp",
        "benchmarks/spectral/fft_phases_google.cpp",
        "benchmarks/spectral/clifford_google.cpp",
        "benchmarks/spectral/fields_google.cpp",
        "benchmarks/spectral/modes_google.cpp",
        "benchmarks/spectral/points_google.cpp",
        "benchmarks/spectral/markov_google.cpp",
        "benchmarks/spectral/sphere_google.cpp",
        "benchmarks/spectral/wavelets_google.cpp",
        "benchmarks/polynomial_google.cpp",
        "benchmarks/interpolation_google.cpp", "benchmarks/batch_sampling_google.cpp",
        "benchmarks/batch_google.cpp",
        "benchmarks/cpu_coverage_google.cpp",
    }
    targetdeps { "almond-math-batch", "almond-math-graph", "almond-math-discrete", "almond-math-stochastic",
                 "almond-math-tangents", "almond-math-transforms" }

project "almond-math-catch2-benchmarks"
    kind "benchmark"
    targetwhen { options = { benchmarks = true } }
    files { "benchmarks/core_catch2.cpp", "benchmarks/matrix_action.cpp", "benchmarks/algebra_catch2.cpp" }
    files { "benchmarks/fractals/orbit_catch2.cpp" }
    files { "benchmarks/gs/activation_catch2.cpp" }
    files { "benchmarks/geometry_catch2.cpp" }
    files { "benchmarks/numerical_cost_catch2.cpp" }
    files { "benchmarks/spectral/fourier_catch2.cpp", "benchmarks/spectral/sampling_catch2.cpp" }
    files { "benchmarks/spectral/fft_catch2.cpp" }
    targetdeps { "almond-math-graph", "almond-math-discrete", "almond-math-stochastic", "almond-math-transforms" }

project "almond-math-eigen"
    targetsettings {
        kind = "header-only",
        when = { options = { eigen = true } },
        public_deps = { "almond-math-core" },
    }
    headers { "include/almond/math/interop/eigen.hpp" }

project "almond-math-spectral"
    targetsettings {
        kind = "static",
        when = { options = { eigen = true } },
        public_deps = { "almond-math-core" },
    }
    headers { "include/almond/math/interop/eigen_spectral.hpp", "include/almond/math/interop/eigen_sparse.hpp" }
    files { "src/interop/eigen_spectral.cpp", "src/interop/eigen_sparse.cpp" }
    targetdeps { "almond-math-eigen", "almond-math-discrete" }

project "almond-math-eigen-tests"
    kind "test"
    targetwhen { options = { eigen = true } }
    files {
        "tests/eigen_tests.cpp",
        "tests/eigen_cholesky.cpp",
        "tests/eigen_smoke.cpp",
        "tests/eigen_numerical.cpp",
        "tests/eigen_spectral.cpp",
        "tests/eigen_sparse.cpp",
    }
    targetdeps { "almond-math-eigen", "almond-math-spectral", "almond-math-discrete" }

requirementsettings("host", "boost/1.89.0", {
    options = { header_only = "True" },
    when = { options = { multiprecision = true } },
})
    component("almond-math-multiprecision", "headers", "public")

requirementsettings("host", "mpfr/4.2.2", {
    when = { options = { mpfr = true } },
})
    component("almond-math-mpfr", "root", "public")

requirementsettings("host", "gmp/6.3.0", {
    when = { options = { mpfr = true } },
})
    component("almond-math-mpfr", "libgmp", "public")

requirementsettings("host", "gtest/1.17.0", {
    when = { options = { tests = true } },
})
    component("almond-math-tests", "gmock")

requirementsettings("host", "snitch/1.2.3", {
    options = { header_only = "True" },
    when = { options = { tests = true } },
})
    component("almond-math-snitch-tests", "_snitch")

requirementsettings("host", "fakeit/2.5.0", {
    when = { options = { tests = true } },
})
    component("almond-math-fakeit-tests", "root")

requirementsettings("host", "highway/1.4.0", {
    when = { options = { batch_lab = true, batch_highway = true } },
})
    component("almond-batch-lab-avx2", "hwy")
    component("almond-math-google-benchmarks", "hwy")

requirementsettings("host", "xsimd/14.2.0", {
    when = { options = { batch_lab = true, batch_xsimd = true } },
})
    component("almond-batch-lab-avx2", "root")
    component("almond-math-google-benchmarks", "root")

requirementsettings("host", "benchmark/1.10.0", {
    when = { options = { benchmarks = true } },
})
    component("almond-math-google-benchmarks", "_benchmark")

requirementsettings("host", "catch2/3.16.1", {
    when = { options = { benchmarks = true } },
})
    component("almond-math-catch2-benchmarks", "_catch2")

requirementsettings("host", "eigen/5.0.1", {
    when = { options = { eigen = true } },
})
    component("almond-math-eigen", "eigen3", "public")
-- stylua: ignore end
