#include <benchmark/benchmark.h>

#include "almond/math/ga/cga3/action.hpp"
namespace
{
	using namespace almond::math;
	namespace cg = ga::cga3;
	template <bool Exterior>
	void inversion(benchmark::State& state)
	{
		auto o = *cg::Point<double>::make({});
		auto map = *cg::ConformalMap<double>::inversion(o, 1.);
		const auto p = cg::Point<double>::make(geometry::Point<double>{linalg::make_vec(1., 0., 0.)});
		auto circle = *cg::Circle<double>::make(*p, geometry::Normal<double>{linalg::make_vec(0., 0., 1.)}, 1.);
		auto action = [&]
		{
			return cg::encode_opns(circle)
			    .and_then(
					[&](auto x)
					{
						return cg::transform_blade(map, x);
					})
			    .and_then(
					[](auto y)
					{
						return cg::decode_opns(y);
					});
		};
		const auto reference = cg::apply(map, circle);
		auto test = action();
		using Line = geometry::Line<double>;
		if (!test || !reference || !std::holds_alternative<Line>(*reference) || !std::holds_alternative<Line>(*test) ||
		    std::abs(std::get<Line>(*test).origin().coordinates()[0] - 0.5) > 1.e-12)
		{
			state.SkipWithError("Wrong inversion");
			return;
		}
		for (auto _ : state)
		{
			benchmark::DoNotOptimize(circle);
			benchmark::DoNotOptimize(map);
			if constexpr (Exterior)
			{
				auto value = action();
				benchmark::DoNotOptimize(value);
			}
			else
			{
				auto value = cg::apply(map, circle);
				benchmark::DoNotOptimize(value);
			}
		}
	}
} // namespace
BENCHMARK_TEMPLATE(inversion, false)->Name("algebra/cga/direct");
BENCHMARK_TEMPLATE(inversion, true)->Name("algebra/cga/exterior");
