#include <benchmark/benchmark.h>

#include "../tests/cases/surfaces.hpp"
#include "almond/math/coordinates/frame.hpp"

namespace
{
	void prepare_plane(benchmark::State& state)
	{
		for (auto _ : state)
		{
			auto m = almond::math::tests::cases::plane(32);
			benchmark::DoNotOptimize(m);
		}
	}
} // namespace
BENCHMARK(prepare_plane)->Name("geometry/inputs/plane32");

namespace
{
	using namespace almond::math;
	void frame_prepare(benchmark::State& state)
	{
		auto map = coordinates::polar<>();
		auto p = *decltype(map)::Arguments::make({2}, {0});
		for (auto _ : state)
		{
			benchmark::DoNotOptimize(p);
			auto f = coordinates::prepare_frame(map, p);
			benchmark::DoNotOptimize(f);
		}
	}
	void frame_reuse(benchmark::State& state)
	{
		auto map = coordinates::polar<>();
		auto p = *decltype(map)::Arguments::make({2}, {0});
		auto frame = coordinates::prepare_frame(map, p).value();
		std::array<decltype(map)::Arguments::Parameters, 32> data{};
		for (std::size_t k = 0; k < data.size(); ++k)
		{
			data[k][0] = static_cast<double>(k);
			data[k][1] = 1;
			const auto v = linalg::apply(frame.jacobian, data[k]);
			if (v[0] != data[k][0] || v[1] != 2)
			{
				state.SkipWithError("Wrong polar derivative");
				return;
			}
		}
		for (auto _ : state)
		{
			benchmark::DoNotOptimize(data);
			for (const auto& v : data)
			{
				auto result = linalg::apply(frame.jacobian, v);
				benchmark::DoNotOptimize(result);
			}
		}
		state.SetItemsProcessed(32 * state.iterations());
	}
} // namespace
BENCHMARK(frame_prepare)->Name("geometry/frame/prepare");
BENCHMARK(frame_reuse)->Name("geometry/frame/reuse32");

#include "almond/math/geometry/simplex.hpp"
namespace
{
	template <bool Reuse>
	void barycentric_queries(benchmark::State& state)
	{
		using S = geometry::Simplex<2, double>;
		using P = S::Position;
		S::Vertices vertices{P{}, P{linalg::make_vec(2., 0., 0.)}, P{linalg::make_vec(1., 1., 0.)}};
		auto simplex = S::make(vertices).value();
		P x{linalg::make_vec(1., .25, 0.)};
		auto query = [&]()
		{
			if constexpr (Reuse)
				return simplex.barycentric(x);
			else
				return S::make(vertices)->barycentric(x);
		};
		auto w = query();
		if (!w || w.value() != std::array{.375, .375, .25} ||
		    linalg::length(simplex.reconstruct(*w)->coordinates() - x.coordinates()) > 1e-12)
		{
			state.SkipWithError("Wrong reconstruction");
			return;
		}
		for (auto _ : state)
		{
			benchmark::DoNotOptimize(x);
			benchmark::DoNotOptimize(vertices);
			auto result = query();
			benchmark::DoNotOptimize(result);
		}
	}
} // namespace
BENCHMARK(barycentric_queries<false>)->Name("geometry/barycentric/single");
BENCHMARK(barycentric_queries<true>)->Name("geometry/barycentric/reuse");
