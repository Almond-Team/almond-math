#pragma once

#include <algorithm>
#include <cmath>
#include <expected>
#include <type_traits>

#include "almond/math/core/numeric_error.hpp"
#include "almond/math/numbers/extension.hpp"

namespace almond::math::numbers
{
	template <detail::SupportedCoefficient T, int S>
	[[nodiscard]] auto is_finite(const Extension<T, S>& z) noexcept -> bool
	{
		return std::isfinite(z.real) && std::isfinite(z.imaginary);
	}

	template <detail::SupportedCoefficient T, int S>
	[[nodiscard]] auto is_invertible(const Extension<T, S>& z) noexcept -> bool
	{
		if (!is_finite(z))
			return false;
		if constexpr (S == 0)
			return z.real != T{};
		if constexpr (S == 1)
			return std::abs(z.real) != std::abs(z.imaginary);
		return z.real != T{} || z.imaginary != T{};
	}

	template <detail::ValueCoefficient N>
	[[nodiscard]] auto checked_result(N value) noexcept -> std::expected<N, NumericError>
	{
		if (!is_finite(value))
			return std::unexpected(NumericError::out_of_range);
		return value;
	}

	template <detail::SupportedCoefficient T, int S>
	[[nodiscard]] auto try_inverse(const Extension<T, S>& z) noexcept -> std::expected<Extension<T, S>, NumericError>
	{
		if (!is_finite(z))
			return std::unexpected(NumericError::non_finite);
		if (!is_invertible(z))
			return std::unexpected(NumericError::zero_divisor);
		if constexpr (S == 0)
		{
			// Keep the exponent of b separate to evaluate -b/a² even when a² is out of range.
			int ea{}, eb{};
			const auto a = std::frexp(z.real, &ea);
			const auto b = std::frexp(z.imaginary, &eb);
			return checked_result(Dual<T>{T{1} / z.real, std::ldexp(-b / (a * a), eb - 2 * ea)});
		}
		else
		{
			const auto exponent = std::ilogb(std::max(std::abs(z.real), std::abs(z.imaginary)));
			const auto a = std::ldexp(z.real, -exponent);
			const auto b = std::ldexp(z.imaginary, -exponent);
			const auto form = S == 1 ? (a - b) * (a + b) : a * a + b * b;
			return checked_result(Extension<T, S>{std::ldexp(a / form, -exponent), std::ldexp(-b / form, -exponent)});
		}
	}

	/// Solve a*x=b. Multiplication order also matters for extensions over quaternions.
	template <MultiplicativeCoefficient N>
	[[nodiscard]] auto try_solve_left(const N& a, const N& b) noexcept -> std::expected<N, NumericError>
	{
		if (!is_finite(b))
			return std::unexpected(NumericError::non_finite);
		const auto inverse = try_inverse(a);
		if (!inverse)
			return std::unexpected(inverse.error());
		return checked_result(*inverse * b);
	}

	/// Solve y*a=b.
	template <MultiplicativeCoefficient N>
	[[nodiscard]] auto try_solve_right(const N& a, const N& b) noexcept -> std::expected<N, NumericError>
	{
		if (!is_finite(b))
			return std::unexpected(NumericError::non_finite);
		const auto inverse = try_inverse(a);
		if (!inverse)
			return std::unexpected(inverse.error());
		return checked_result(b * *inverse);
	}

	template <UnitCoefficient N>
	requires MultiplicativeCoefficient<N>
	[[nodiscard]] auto try_powi(N base, int exponent) noexcept -> std::expected<N, NumericError>
	{
		if (!is_finite(base))
			return std::unexpected(NumericError::non_finite);
		auto result = coefficient_traits<N>::one();
		auto count = static_cast<unsigned>(exponent);
		if (exponent < 0)
		{
			const auto inverse = try_inverse(base);
			if (!inverse)
				return std::unexpected(inverse.error());
			base = *inverse;
			count = 0U - count;
		}
		while (count != 0)
		{
			if ((count & 1U) != 0)
				result = result * base;
			count >>= 1U;
			if (count != 0)
				base = base * base;
		}
		return checked_result(result);
	}
} // namespace almond::math::numbers
