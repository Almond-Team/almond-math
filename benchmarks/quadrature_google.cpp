#include <benchmark/benchmark.h>
#include <boost/math/quadrature/gauss_kronrod.hpp>

#include "almond/math/calculus/quadrature.hpp"
namespace
{
	namespace q = almond::math::calculus::quadrature;
	using q::Rule;
	template <Rule R, bool Reference = false>
	void quadrature_cost(benchmark::State& s)
	{
		std::size_t n{};
		auto f = [&](double x)
		{
			++n;
			return 1 / (1 + 100 * x * x);
		};
		double value{}, err{};
		for (auto _ : s)
		{
			n = 0;
			if constexpr (Reference)
				value = boost::math::quadrature::gauss_kronrod<double, 15>::integrate(f, 0., 1., 16, 1e-10, &err);
			else
			{
				auto r = q::integrate(0., 1., f, {R, 0., 1e-10});
				if (!r || n != r.evaluations)
				{
					s.SkipWithError("invalid integral");
					return;
				}
				value = r.value;
				err = r.error.value();
			}
			benchmark::DoNotOptimize(value);
			benchmark::DoNotOptimize(err);
		}
		double delta = std::abs(value - std::atan(10.) / 10);
		if (!(delta <= 1.5e-11))
			s.SkipWithError("wrong integral");
		s.counters["abs_error"] = delta;
		s.counters["calls"] = double(n);
		s.counters["estimate"] = err;
	}
	BENCHMARK_TEMPLATE(quadrature_cost, Rule::gauss35);
	BENCHMARK_TEMPLATE(quadrature_cost, Rule::kronrod15);
	BENCHMARK_TEMPLATE(quadrature_cost, Rule::clenshaw_curtis);
	BENCHMARK_TEMPLATE(quadrature_cost, Rule::tanh_sinh);
	BENCHMARK_TEMPLATE(quadrature_cost, Rule::kronrod15, true);
} // namespace
