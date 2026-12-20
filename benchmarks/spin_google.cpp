#include <benchmark/benchmark.h>

#include "../tests/cases/tesseract.hpp"
#include "almond/math/linalg/givens.hpp"
#include "almond/math/spin/spin4.hpp"
namespace
{
	using namespace almond::math;
	template <int Path>
	void apply_spin(benchmark::State& state)
	{
		tests::Tesseract<double> cube;
		auto m = linalg::Givens<VectorSpace<4>, double>::make(0, 3, 0.3)->matrix();
		auto pair = *spin::Spin4<double>::lift(m, spin::canonical_lift);
		auto rotor = pair.rotor();
		std::array<linalg::Vec4<double>, 16> output;
		for (auto _ : state)
		{
			benchmark::DoNotOptimize(cube.vertices);
			for (std::size_t i = 0; i < 16; ++i)
			{
				const auto& v = cube.vertices[i].coordinates();
				if constexpr (Path == 0)
					output[i] = pair.apply(v);
				if constexpr (Path == 1)
					output[i] = linalg::apply(m, v);
				if constexpr (Path == 2)
				{
					ga::Homogeneous<ga::Ega4<>, 1, double> x{{v[0], v[1], v[2], v[3]}};
					auto r = ga::geometric_product(ga::geometric_product(rotor, x), ga::reverse(rotor));
					for (std::size_t j = 0; j < 4; ++j)
						output[i][j] = r.coefficient(std::size_t{1} << j);
				}
			}
			benchmark::DoNotOptimize(output);
		}
		state.SetItemsProcessed(16 * state.iterations());
	}
} // namespace
BENCHMARK_TEMPLATE(apply_spin, 0)->Name("algebra/spin4/pair");
BENCHMARK_TEMPLATE(apply_spin, 1)->Name("algebra/spin4/matrix");
BENCHMARK_TEMPLATE(apply_spin, 2)->Name("algebra/spin4/rotor");
