#include <benchmark/benchmark.h>
#include <boost/numeric/odeint/stepper/runge_kutta_dopri5.hpp>

#include "almond/math/calculus/ode.hpp"
namespace
{
	namespace od = almond::math::calculus::ode;
	template <bool Reference>
	void ode_cost(benchmark::State& s)
	{
		constexpr od::Options<double> o{od::Method::dopri5, 1., 1.e-10, 1.e-10};
		std::size_t n{}, accepted{}, rejected{};
		double y{}, error{};
		for (auto _ : s)
		{
			n = 0;
			if constexpr (Reference)
			{
				using State = std::array<double, 1>;
				boost::numeric::odeint::runge_kutta_dopri5<State> step;
				State x{1.}, dx{1.}, out{}, next{}, err{};
				auto f = [&](const State& a, State& b, double)
				{
					++n;
					b = a;
				};
				double t = 0, h = 1;
				accepted = rejected = 0;
				f(x, dx, 0);
				while (t < 2 && n < 10000)
				{
					h = std::min(h, 2 - t);
					step.do_step(f, std::as_const(x), std::as_const(dx), t, out, next, h, err);
					error = std::abs(err[0]);
					auto ratio = error / (o.atol + o.rtol * std::max(x[0], out[0]));
					if (ratio <= 1)
					{
						x = out;
						dx = next;
						t += h;
						++accepted;
					}
					else
						++rejected;
					h *= od::Controller{}(ratio);
				}
				y = x[0];
			}
			else
			{
				auto r = od::integrate(
					0., 2., 1.,
					[&](double, double v)
					{
						++n;
						return v;
					},
					o);
				if (r.status != od::Status::complete || n != r.evaluations)
				{
					s.SkipWithError("invalid step");
					return;
				}
				y = r.value;
				error = *r.error;
				accepted = r.accepted;
				rejected = r.rejected;
			}
			benchmark::DoNotOptimize(y);
		}
		double delta = std::abs(y - std::exp(2.));
		if (!(delta <= 1.e-9))
			s.SkipWithError("ODE error");
		s.counters["abs_error"] = delta;
		s.counters["local"] = error;
		s.counters["calls"] = double(n);
		s.counters["accepted"] = double(accepted);
		s.counters["rejected"] = double(rejected);
	}
	BENCHMARK_TEMPLATE(ode_cost, false);
	BENCHMARK_TEMPLATE(ode_cost, true);
} // namespace
