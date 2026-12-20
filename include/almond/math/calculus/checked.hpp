#pragma once

#include <algorithm>
#include <cmath>
#include <optional>

#include "almond/math/calculus/forward.hpp"
#include "almond/math/calculus/smooth.hpp"

namespace almond::math::calculus
{
	enum class DerivativeError
	{
		invalid_value,
		nonsmooth,
		missing_rule,
		non_finite
	};
	enum class Primitive
	{
		absolute,
		minimum,
		maximum,
		clamp,
		square_root,
		log,
		select,
		active_select,
		approximate_rsqrt
	};
	template <typename T>
	struct CheckedDerivative
	{
		std::optional<T> value, derivative;
		std::optional<DerivativeError> error;
		std::size_t index{};
	};

	/// Checked first-order rules. Inputs are active, clamp bounds and the select mask are fixed.
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto checked(Primitive op, numbers::Dual<T> x, numbers::Dual<T> y = {}, T lower = T{}, T upper = T{1},
	                           bool mask = true) -> CheckedDerivative<T>
	{
		using enum DerivativeError;
		if (!std::isfinite(x.real))
			return {{}, {}, invalid_value};
		if ((op == Primitive::minimum || op == Primitive::maximum || op == Primitive::select ||
		     op == Primitive::active_select) &&
		    !std::isfinite(y.real))
			return {{}, {}, invalid_value};
		auto result = x;
		switch (op)
		{
			case Primitive::absolute:
				if (x.real == 0)
					return {T{}, {}, nonsmooth};
				if (x.real < 0)
					result = -x;
				break;
			case Primitive::minimum:
			case Primitive::maximum:
				if (x.real == y.real)
					return {x.real, {}, nonsmooth};
				if ((x.real > y.real) == (op == Primitive::minimum))
					result = y;
				break;
			case Primitive::clamp:
				if (!std::isfinite(lower) || !std::isfinite(upper) || lower > upper)
					return {{}, {}, invalid_value};
				if (x.real == lower || x.real == upper)
					return {x.real, {}, nonsmooth};
				if (x.real < lower || x.real > upper)
					result = numbers::Dual<T>{std::clamp(x.real, lower, upper)};
				break;
			case Primitive::square_root:
				if (x.real < 0)
					return {{}, {}, invalid_value};
				if (x.real == 0)
					return {T{}, {}, nonsmooth};
				result = numbers::sqrt(x);
				break;
			case Primitive::log:
				if (x.real <= 0)
					return {{}, {}, invalid_value};
				result = numbers::log(x);
				break;
			case Primitive::select:
				result = mask ? x : y;
				break;
			case Primitive::active_select:
				return {mask ? x.real : y.real, {}, missing_rule};
			case Primitive::approximate_rsqrt:
				if constexpr (std::same_as<T, float>)
					return {numeric::rsqrt(x.real, numeric::RsqrtPolicy::portable_estimate), {}, missing_rule};
				else
					return {{}, {}, missing_rule};
		}
		if (!std::isfinite(result.real))
			return {{}, {}, invalid_value};
		if (!std::isfinite(result.imaginary))
			return {result.real, {}, non_finite};
		return {result.real, result.imaginary, {}};
	}
	template <typename Space, detail::SupportedCoefficient T>
	[[nodiscard]] auto checked(Primitive op, const Element<Space, numbers::Dual<T>>& x,
	                           const Element<Space, numbers::Dual<T>>& y = {}, T lower = T{}, T upper = T{1},
	                           bool mask = true) -> CheckedDerivative<Element<Space, T>>
	{
		using V = Element<Space, T>;
		CheckedDerivative<V> result{V{}, V{}, {}};
		std::size_t logical = 0;
		detail::visit_indices(V::shape_type::extents,
		                      [&](auto index)
		                      {
								  const auto item = checked<T>(op, x.at(index), y.at(index), lower, upper, mask);
								  if (item.error && !result.error)
								  {
									  result.error = item.error;
									  result.index = logical;
								  }
								  if (!item.value)
									  result.value.reset();
								  if (!item.derivative)
									  result.derivative.reset();
								  if (result.value)
									  result.value->at(index) = *item.value;
								  if (result.derivative)
									  result.derivative->at(index) = *item.derivative;
								  ++logical;
								  return true;
							  });
		return result;
	}
} // namespace almond::math::calculus
