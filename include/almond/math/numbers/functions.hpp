#pragma once

#include <cmath>
#include <complex>
#include <expected>
#include <numeric>

#include "almond/math/numbers/arithmetic.hpp"

namespace almond::math::numbers
{
	namespace planar_detail
	{
		enum class Domain
		{
			entire,
			positive,
			nonnegative
		};

		template <Domain D, detail::SupportedCoefficient T, int S, typename Function, typename Slope>
		auto evaluate(Extension<T, S> z, Function function, Slope slope) noexcept
			-> std::expected<Extension<T, S>, NumericError>
		{
			if (!is_finite(z))
				return std::unexpected(NumericError::non_finite);
			const auto [a, b] = z;
			if constexpr (S == -1)
			{
				if constexpr (D == Domain::positive)
					if (a == T{} && b == T{})
						return std::unexpected(NumericError::invalid_argument);
				auto result = function(std::complex<T>{a, b});
				return checked_result(Complex<T>{result.real(), result.imag()});
			}
			else
			{
				const T lower = S == 0 ? a : a - std::abs(b);
				if constexpr (D == Domain::positive)
					if (lower <= T{})
						return std::unexpected(NumericError::invalid_argument);
				if constexpr (D == Domain::nonnegative)
					if (lower < T{})
						return std::unexpected(NumericError::invalid_argument);
				if constexpr (S == 0)
				{
					if constexpr (D == Domain::nonnegative)
						if (a == T{} && b != T{})
							return std::unexpected(NumericError::invalid_argument);
					auto value = function(a);
					return checked_result(Dual<T>{value, b == T{} ? T{} : slope(a, b, value)});
				}
				else
				{
					const auto plus = function(a + b);
					const auto minus = function(a - b);
					return checked_result(SplitComplex<T>{std::midpoint(plus, minus), std::midpoint(plus, -minus)});
				}
			}
		}
	} // namespace planar_detail
	template <detail::SupportedCoefficient T, int S>
	[[nodiscard]] auto try_exp(Extension<T, S> x) noexcept
	{
		return planar_detail::evaluate<planar_detail::Domain::entire>(
			x,
			[](auto z)
			{
				return std::exp(z);
			},
			[](T, T b, T value)
			{
				return b * value;
			});
	}
	template <detail::SupportedCoefficient T, int S>
	[[nodiscard]] auto try_sin(Extension<T, S> x) noexcept
	{
		return planar_detail::evaluate<planar_detail::Domain::entire>(
			x,
			[](auto z)
			{
				return std::sin(z);
			},
			[](T a, T b, T)
			{
				return b * std::cos(a);
			});
	}
	template <detail::SupportedCoefficient T, int S>
	[[nodiscard]] auto try_cos(Extension<T, S> x) noexcept
	{
		return planar_detail::evaluate<planar_detail::Domain::entire>(
			x,
			[](auto z)
			{
				return std::cos(z);
			},
			[](T a, T b, T)
			{
				return -b * std::sin(a);
			});
	}
	template <detail::SupportedCoefficient T, int S>
	[[nodiscard]] auto try_log(Extension<T, S> x) noexcept
	{
		return planar_detail::evaluate<planar_detail::Domain::positive>(
			x,
			[](auto z)
			{
				return std::log(z);
			},
			[](T a, T b, T)
			{
				return b / a;
			});
	}
	template <detail::SupportedCoefficient T, int S>
	[[nodiscard]] auto try_sqrt(Extension<T, S> x) noexcept
	{
		return planar_detail::evaluate<planar_detail::Domain::nonnegative>(
			x,
			[](auto z)
			{
				return std::sqrt(z);
			},
			[](T, T b, T value)
			{
				return b / (T{2} * value);
			});
	}
} // namespace almond::math::numbers
