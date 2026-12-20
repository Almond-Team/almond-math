#pragma once

#if !__has_include(<autodiff/forward/dual.hpp>) || !__has_include(<ceres/jet.h>)
#error "AD comparison requires pinned autodiff and Ceres headers. Run tools/calculus/providers.ps1."
#else
#include <array>
#include <autodiff/forward/dual.hpp>
#include <autodiff/forward/real.hpp>
#include <ceres/jet.h>

namespace almond::math::tests::providers
{
	template <typename T>
	auto square(T x) -> T
	{
		return x * x;
	}

	template <typename T>
	auto forward(double value) -> double
	{
		T x = value;
		return autodiff::derivative(square<T>, autodiff::wrt(x), autodiff::at(x));
	}
	auto reverse(double value) -> double;
	auto shared(double x, double y) -> std::array<double, 2>;
	inline auto jet(double value) -> double
	{
		return square(ceres::Jet<double, 1>(value, 0)).v[0];
	}
} // namespace almond::math::tests::providers
#endif
