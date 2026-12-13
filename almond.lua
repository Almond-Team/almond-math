-- stylua: ignore start
workspace "almond-math"
    backend "xmake"
    cppstd(23)
    defaultprofile "debug"
    options { ffi = false, tests = false, benchmarks = false, eigen = false }
    qualitysettings { clang_format_config = ".clang-format", clang_tidy_config = ".clang-tidy" }
    package {
        version = "0.1.0",
        main_target = "almond-math",
        components = { "almond-math-core", "almond-math", "almond-math-ffi", "almond-math-batch" },
    }

    solutiondir "./"

profile "debug"
profile "release"
profile "release-debug-info"

profile "debug-tests"
    mode "debug"
    profilesettings { options = { tests = true } }

profile "release-benchmarks"
    mode "release"
    profilesettings { options = { benchmarks = true } }

profile "debug-eigen"
    mode "debug"
    profilesettings { options = { eigen = true } }

profile "debug-shared"
    mode "debug"
    profilesettings { options = { ffi = true } }

profile "release-shared"
    mode "release"
    profilesettings { options = { ffi = true } }

project "almond-math-core"
    kind "header-only"
    headers {
        "include/almond/math/**/*.hpp",
    }
    publicincludedirs { "include" }

project "almond-math"
    kind "static"
    files { "src/library.cpp", "src/sum.cpp" }
    headers { "include/**/*.hpp" }
    publicincludedirs { "include" }
    targetdeps { "almond-math-core" }

project "almond-math-batch"
    targetsettings {
        kind = "static",
        public_deps = { "almond-math-core" },
    }
    files { "src/batch.cpp" }
    headers { "include/almond/math/batch.hpp", "include/almond/math/batch/**/*.hpp" }
    publicincludedirs { "include" }

project "almond-math-batch-tests"
    kind "test"
    files { "tests/batch_transforms.cpp" }
    targetdeps { "almond-math-batch" }

project "almond-math-graphics-example"
    kind "test"
    files { "examples/graphics_pipeline.cpp" }
    targetdeps { "almond-math-core" }

project "almond-math-ega3-consumer"
    kind "test"
    files { "tests/ega3_consumer.cpp" }
    targetdeps { "almond-math-core" }

project "almond-math-pga3-consumer"
    kind "test"
    files { "tests/pga3_consumer.cpp" }
    targetdeps { "almond-math-core" }

project "almond-math-cga3-consumer"
    kind "test"
    files { "tests/cga3_consumer.cpp" }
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
    files {
        "tests/core_types.cpp",
        "tests/linear_algebra.cpp",
        "tests/linalg_facade.cpp",
        "tests/linalg_numeric.cpp",
        "tests/semantic_geometry.cpp",
        "tests/camera.cpp",
        "tests/math_views.cpp",
        "tests/geometric_algebra.cpp",
        "tests/ga_products.cpp",
        "tests/ga_applications.cpp",
        "tests/cga.cpp",
        "tests/domain_tests.cpp",
    }
    targetdeps { "almond-math-core" }

project "almond-math-tests"
    kind "test"
    targetwhen { options = { tests = true } }
    files { "tests/core_gtest.cpp" }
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

project "almond-math-google-benchmarks"
    kind "benchmark"
    targetwhen { options = { benchmarks = true } }
    files { "benchmarks/core_google.cpp" }
    targetdeps { "almond-math-core" }

project "almond-math-batch-benchmarks"
    kind "benchmark"
    targetwhen { options = { benchmarks = true } }
    files { "benchmarks/batch_google.cpp" }
    targetdeps { "almond-math-batch" }

project "almond-math-catch2-benchmarks"
    kind "benchmark"
    targetwhen { options = { benchmarks = true } }
    files { "benchmarks/core_catch2.cpp" }
    targetdeps { "almond-math-core" }

project "almond-math-eigen"
    targetsettings {
        kind = "header-only",
        when = { options = { eigen = true } },
        public_deps = { "almond-math-core" },
    }
    headers { "include/almond/math/interop/eigen.hpp" }

project "almond-math-eigen-smoke"
    kind "test"
    targetwhen { options = { eigen = true } }
    files { "tests/eigen_smoke.cpp" }
    targetdeps { "almond-math-eigen" }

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

requirementsettings("host", "benchmark/1.10.0", {
    when = { options = { benchmarks = true } },
})
    component("almond-math-google-benchmarks", "_benchmark")
    component("almond-math-batch-benchmarks", "_benchmark")

requirementsettings("host", "catch2/3.16.1", {
    when = { options = { benchmarks = true } },
})
    component("almond-math-catch2-benchmarks", "_catch2")

requirementsettings("host", "eigen/5.0.1", {
    when = { options = { eigen = true } },
})
    component("almond-math-eigen", "eigen3", "public")
-- stylua: ignore end
