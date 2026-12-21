#pragma once

#include <bit>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <boost/multiprecision/cpp_int.hpp>
#include <expected>
#include <limits>
#include <string_view>

#include "almond/math/core/numeric_error.hpp"
#include "almond/math/numbers/compact.hpp"

namespace almond::math::multiprecision
{
	using BigInt = boost::multiprecision::cpp_int;
	using Rational = boost::multiprecision::cpp_rational;
	template <unsigned Bits>
	requires(Bits >= 2)
	using BigFloat =
		boost::multiprecision::number<boost::multiprecision::cpp_bin_float<Bits, boost::multiprecision::digit_base_2>,
		                              boost::multiprecision::et_off>;
	using boost::multiprecision::cos;
	using boost::multiprecision::exp;
	using boost::multiprecision::gcd;
	using boost::multiprecision::log;
	using boost::multiprecision::sin;
	using boost::multiprecision::sqrt;

	struct Division
	{
		BigInt quotient, remainder;
	};

	/// Truncate toward zero. A nonzero remainder has the dividend's sign.
	[[nodiscard]] inline auto divmod(const BigInt& dividend, const BigInt& divisor)
		-> std::expected<Division, NumericError>
	{
		if (!divisor)
			return std::unexpected(NumericError::zero_divisor);
		Division result;
		boost::multiprecision::divide_qr(dividend, divisor, result.quotient, result.remainder);
		return result;
	}

	[[nodiscard]] inline auto rational(BigInt numerator, BigInt denominator) -> std::expected<Rational, NumericError>
	{
		if (!denominator)
			return std::unexpected(NumericError::zero_divisor);
		if (denominator < 0)
		{
			numerator = -numerator;
			denominator = -denominator;
		}
		return Rational{numerator, denominator};
	}

	[[nodiscard]] inline auto quotient(const Rational& a, const Rational& b) -> std::expected<Rational, NumericError>
	{
		if (!b)
			return std::unexpected(NumericError::zero_divisor);
		return Rational{a / b};
	}
	/// Decode an IEEE binary significand directly, even when DAZ is active.
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto from_binary(T value) -> std::expected<Rational, NumericError>
	{
		using Bits = std::conditional_t<std::same_as<T, float>, std::uint32_t, std::uint64_t>;
		constexpr unsigned fraction = std::numeric_limits<T>::digits - 1;
		constexpr int bias = std::numeric_limits<T>::max_exponent - 1;
		constexpr Bits mask = (Bits{1} << fraction) - 1;
		constexpr Bits infinity = 2 * bias + 1;
		const Bits raw = std::bit_cast<Bits>(value);
		const int e = static_cast<int>((raw >> fraction) & infinity);
		if (e == infinity)
			return std::unexpected(NumericError::non_finite);
		BigInt m = (raw & mask) | (e ? (Bits{1} << fraction) : 0);
		if (!m)
			return Rational{0};
		if (raw >> (std::numeric_limits<Bits>::digits - 1))
			m = -m;
		const int exponent = (e ? e : 1) - bias - static_cast<int>(fraction);
		if (exponent < 0)
			return Rational{m, BigInt{1} << -exponent};
		return Rational{m << exponent};
	}

	template <numbers::CompactCoefficient T>
	[[nodiscard]] auto from_binary(T value) -> std::expected<Rational, NumericError>
	{
		return from_binary(numbers::widen(value));
	}

	/// Plain decimal, optional sign and point. No locale, exponent or binary intermediate.
	[[nodiscard]] inline auto from_decimal(std::string_view text) -> std::expected<Rational, NumericError>
	{
		const bool negative = text.starts_with('-');
		if (negative || text.starts_with('+'))
			text.remove_prefix(1);
		BigInt n = 0, d = 1;
		bool point = false, any = false;
		for (char ch : text)
		{
			if (ch == '.' && !point)
			{
				point = true;
				continue;
			}
			if (ch < '0' || ch > '9')
				return std::unexpected(NumericError::invalid_argument);
			any = true;
			n *= 10;
			n += ch - '0';
			if (point)
				d *= 10;
		}
		if (!any)
			return std::unexpected(NumericError::invalid_argument);
		return Rational{negative ? -n : n, d};
	}
} // namespace almond::math::multiprecision
