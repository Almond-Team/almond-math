

#include "almond/math/calculus.hpp"
#include "almond/math/linalg/vector.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		using namespace calculus;
		template <typename T>
		auto stencils() -> bool
		{
			auto cube = [](T x)
			{
				return x * x * x;
			};
			auto abs = [](T x)
			{
				return std::abs(x);
			};
			constexpr auto h = T{0.5};
			return difference(cube, T{2}, h, Stencil::forward) == T{15.25} &&
			       difference(cube, T{2}, h, Stencil::backward) == T{9.25} &&
			       difference(cube, T{2}, h, Stencil::central) == T{12.25} &&
			       difference(cube, T{2}, h / 2) == T{12.0625} &&
			       difference(cube, T{2}, h, Stencil::five_point) == T{12} &&
			       directional_difference(cube, T{2}, T{3}, h, Stencil::five_point) == T{36} &&
			       difference(abs, T{}, h, Stencil::forward) == T{1} &&
			       difference(abs, T{}, h, Stencil::backward) == T{-1} && difference(abs, T{}, h) == T{};
		}
		template <typename T>
		auto second_order() -> bool
		{
			const auto p = linalg::make_vec(T{1}, T{2}), x = linalg::make_vec(T{1}, T{}),
					   y = linalg::make_vec(T{}, T{1});
			auto fn = [](auto a)
			{
				return linalg::make_vec(a[0] * a[0] + 3 * a[0] * a[1], a[1] * a[1]);
			};
			constexpr T h = T{0.5}, k = T{0.25};
			auto xx = directional_difference(fn, p, x, h, Stencil::second),
				 yy = directional_difference(fn, p, y, k, Stencil::second);
			auto xy = mixed_difference(fn, p, x, y, h, k), yx = mixed_difference(fn, p, y, x, k, h);
			return xx && yy && xy && yx && (*xx)[0] == 2 && (*xx)[1] == 0 && (*yy)[0] == 0 && (*yy)[1] == 2 &&
			       (*xy)[0] == 3 && (*xy)[1] == 0 && (*yx)[0] == 3 && (*yx)[1] == 0;
		}
		auto refinement() -> bool
		{
			const auto cube = [](auto x)
			{
				return x * x * x;
			};
			const auto one = refine(cube, 2.0, 0.5, 4);
			const auto full = refine(cube, 2.0, 0.5, 8);
			if (one.stop != Stop::budget || one.estimate != 12 || one.evaluations != 4 || !one.error ||
			    one.steps.size() != 2 || full.stop != Stop::converged || full.estimate != 12 || full.evaluations != 6)
				return false;
			const auto invalid = refine(cube, 16777216.f, 1.f, 4);
			const auto outside = refine(cube, 1., 2., 8, Stencil::central, 1.e-9,
			                            [](double, double b)
			                            {
											return b > 0;
										});
			if (invalid.stop != Stop::rejected || invalid.failure != ProbeError{DifferenceError::collapsed, 1} ||
			    invalid.evaluations != 0 || outside.failure != ProbeError{DifferenceError::domain, -1} ||
			    outside.evaluations != 0)
				return false;
			return !difference(cube, 1., 0.) && !difference(cube, 1., std::numeric_limits<double>::infinity()) &&
			       !difference(
					   [](double)
					   {
						   return std::numeric_limits<double>::infinity();
					   },
					   1., 1.) &&
			       step_size(2.0) == 2 * step_size(0.0) && step_size(1.f) > step_size(1.) &&
			       step_size(1., Stencil::five_point) > step_size(1., Stencil::central);
		}
		auto complex_probe() -> bool
		{
			auto exp = [](auto z)
			{
				return numbers::try_exp(z);
			};
			auto square = [](auto z)
			{
				return z * z;
			};
			auto abs = [](double x)
			{
				return std::abs(x);
			};
			auto result = complex_step(exp, 0.0, 1e-20);
			return result && std::abs(*result - 1) < 1e-14 && !complex_step(exp, 0., 0.) &&
			       complex_step(square, 3., 1e-20) == 6. && difference(abs, -1., 0.5) == -1.;
		}
		auto samples() -> bool
		{
			std::array<double, 20> data{};
			data.fill(-777);
			for (std::size_t j = 0; j < 4; ++j)
				for (std::size_t i = 0; i < 3; ++i)
				{
					auto x = static_cast<double>(i) * 0.5;
					data.at(j * 5 + i) = x * x + 6 * static_cast<double>(j);
				}
			const auto original = data;
			auto xy = *TensorView<const double, 2>::make(std::span<const double>{data}, {3, 4}, {1, 5});
			auto yx = *TensorView<const double, 2>::make(std::span<const double>{data}, {4, 3}, {5, 1});
			auto row = *StridedSpan<const double>::make(std::span<const double>{data}, 4, 5);
			auto small = *StridedSpan<const double>::make(std::span<const double>{data}, 2);
			return sample_difference(xy, {1, 2}, 0, 0.5) == 1.0 && sample_difference(xy, {1, 2}, 1, 2.0) == 3.0 &&
			       sample_difference(yx, {2, 1}, 1, 0.5) == 1.0 && sample_difference(yx, {2, 1}, 0, 2.0) == 3.0 &&
			       sample_difference(xy, {0, 2}, 0, 0.5, Boundary::one_sided) == 0.0 &&
			       sample_difference(xy, {2, 2}, 0, 0.5, Boundary::one_sided) == 2.0 &&
			       sample_difference(row, {0}, 0, 2., Boundary::periodic) == -3.0 &&
			       !sample_difference(row, {0}, 0, 2.) && !sample_difference(small, {0}, 0, 1., Boundary::one_sided) &&
			       !sample_difference(xy, {1, 2}, 2, 1.) && data == original;
		}
	} // namespace
	auto differences() -> bool
	{
		return samples() && complex_probe() && refinement() && stencils<float>() && stencils<double>() &&
		       second_order<float>() && second_order<double>();
	}
} // namespace almond::math::tests
