#include "almond/math/fractals/basins.hpp"
#include "cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		template <class T>
		auto basins() -> bool
		{
			using namespace fractals;
			using dynamics::Stop;
			using C = numbers::Complex<T>;
			using V = polynomial::PolynomialView<C>;
			const std::array quadratic{C{-1}, C{}, C{1}};
			const auto p = V::make(quadratic, 3).value();
			const std::array roots{C{-1}, C{1}};
			for (auto method : {Method::newton, Method::halley, Method::nova})
			{
				BasinOptions<T> options{method};
				for (std::size_t i = 0; i < 2; ++i)
				{
					auto r = classify_basin<T>(p, roots[i], 0, options, roots);
					if (r.stop != Stop::converged || r.basin != i || r.index || r.residual != T{} || r.ratio)
						return false;
				}
				auto r = classify_basin<T>(p, C{2}, 16, options, roots);
				if (r.stop != Stop::converged || r.basin != 1 || r.residual > options.residual_tolerance || !r.ratio ||
				    *r.ratio >= 1)
					return false;
				if (classify_basin<T>(p, C{2}, 1, options, roots).stop != Stop::budget)
					return false;
			}
			const auto singular = classify_basin<T>(p, C{}, 3);
			const auto halley = classify_basin<T>(p, C{0, T{1} / std::sqrt(T{3})}, 3, {Method::halley});
			if (singular.division != Division::small_derivative || halley.division != Division::small_denominator ||
			    halley.index != 1)
				return false;
			const std::array cycle{C{2}, C{-2}, C{}, C{1}};
			auto r = classify_basin<T>(V::make(cycle, 4).value(), C{}, 4);
			if (r.stop != Stop::periodic || !r.repeat || r.repeat->period != 2)
				return false;
			BasinOptions<T> nova{Method::nova};
			nova.shift = C{T{.75}};
			auto shifted = classify_basin<T>(p, C{2}, 1, nova);
			auto step = classify_basin<T>(p, C{2}, 1);
			return shifted.stop == Stop::converged && shifted.index == 0 && step.last == C{T{1.25}} &&
			       step.ratio == T{.1875};
		}
	} // namespace
	auto fractal_basins() -> bool
	{
		return basins<float>() && basins<double>();
	}
} // namespace almond::math::tests
