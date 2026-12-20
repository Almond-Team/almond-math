#pragma once

#include "almond/math/calculus/reverse.hpp"
#include "almond/math/linalg/quaternion.hpp"
namespace almond::math::calculus::reverse
{
	/// Record the ordered real-component product using the canonical Hamilton basis.
	template <typename T>
	auto hamilton_product(const std::array<Variable<T>, 4>& a, const std::array<Variable<T>, 4>& b)
	{
		auto result = a;
		auto zero = a.front().tape->constant(T{});
		result.fill(zero);
		for (std::size_t i = 0; i < 4; ++i)
		{
			linalg::Vec4<T> x{};
			x[i] = T{1};
			for (std::size_t j = 0; j < 4; ++j)
			{
				linalg::Vec4<T> y{};
				y[j] = T{1};
				auto coefficients = (linalg::Quat<T>{x} * linalg::Quat<T>{y}).coefficients();
				for (std::size_t k = 0; k < 4; ++k)
				{
					if (coefficients[k] > 0)
						result[k] = result[k] + a[i] * b[j];
					if (coefficients[k] < 0)
						result[k] = result[k] - a[i] * b[j];
				}
			}
		}
		return result;
	}
} // namespace almond::math::calculus::reverse
