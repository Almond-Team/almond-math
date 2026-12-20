#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <expected>
#include <span>
#include <type_traits>

#include "almond/math/linalg/quaternion.hpp"
#include "almond/math/numbers/arithmetic.hpp"

namespace almond::math::numbers
{
	using linalg::Quat;
	template <int S>
	requires(S == 0 || S == -1)
	struct CentralQuaternion {};
	template <detail::SupportedCoefficient T = float>
	using DualQuat = Extension<Quat<T>, 0>;
	template <detail::SupportedCoefficient T = float>
	using BiQuat = Extension<Quat<T>, -1>;

	template <detail::SupportedCoefficient T, int S>
	[[nodiscard]] constexpr auto quaternion_conjugate(const Extension<Quat<T>, S>& value) noexcept
		-> Extension<Quat<T>, S>
	{
		return {conjugate(value.real), conjugate(value.imaginary)};
	}
	template <detail::SupportedCoefficient T, int S>
	[[nodiscard]] constexpr auto combined_conjugate(const Extension<Quat<T>, S>& value) noexcept
		-> Extension<Quat<T>, S>
	{
		return conjugate(quaternion_conjugate(value));
	}
	template <detail::SupportedCoefficient T, int S>
	[[nodiscard]] constexpr auto operator*(const Extension<Quat<T>, S>& x, std::type_identity_t<T> scale) noexcept
		-> Extension<Quat<T>, S>
	{
		return {x.real * scale, x.imaginary * scale};
	}
	template <detail::SupportedCoefficient T, int S>
	[[nodiscard]] constexpr auto operator*(std::type_identity_t<T> scale, const Extension<Quat<T>, S>& x) noexcept
		-> Extension<Quat<T>, S>
	{
		return x * scale;
	}

	template <detail::SupportedCoefficient T, int S>
	[[nodiscard]] auto is_finite(const Extension<Quat<T>, S>& x) noexcept -> bool
	{
		return is_finite(x.real) && is_finite(x.imaginary);
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto is_invertible(const DualQuat<T>& x) noexcept -> bool
	{
		return is_finite(x) && is_invertible(x.real);
	}

	namespace quaternion_detail
	{
		template <detail::SupportedCoefficient T>
		auto exponent(const Quat<T>& a) noexcept -> int
		{
			T largest{};
			for (auto x : std::span{a.coefficients().coefficients().data(), 4})
				largest = std::max(largest, std::abs(x));
			return largest == T{} ? 0 : std::ilogb(largest);
		}
		template <detail::SupportedCoefficient T>
		auto shift(const Quat<T>& a, int power) noexcept -> Quat<T>
		{
			auto data = a.coefficients();
			for (auto& x : std::span{data.coefficients().data(), 4})
				x = std::ldexp(x, power);
			return Quat<T>{data};
		}
	} // namespace quaternion_detail

	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto try_inverse(const DualQuat<T>& x) noexcept -> std::expected<DualQuat<T>, NumericError>
	{
		if (!is_finite(x))
			return std::unexpected(NumericError::non_finite);
		if (!is_invertible(x.real))
			return std::unexpected(NumericError::zero_divisor);
		const int e = quaternion_detail::exponent(x.real), f = quaternion_detail::exponent(x.imaginary);
		const auto q = quaternion_detail::shift(x.real, -e);
		const auto d = quaternion_detail::shift(x.imaginary, -f);
		const auto inverse = conjugate(q) * (T{1} / linalg::dot(q.coefficients(), q.coefficients()));
		return checked_result(DualQuat<T>{quaternion_detail::shift(inverse, -e),
		                                  quaternion_detail::shift(-inverse * d * inverse, f - 2 * e)});
	}

	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto try_inverse(const BiQuat<T>& x) noexcept -> std::expected<BiQuat<T>, NumericError>
	{
		if (!is_finite(x))
			return std::unexpected(NumericError::non_finite);
		const auto e = x.real == Quat<T>{} ?
		                   quaternion_detail::exponent(x.imaginary) :
		               x.imaginary == Quat<T>{} ?
		                   quaternion_detail::exponent(x.real) :
		                   std::max(quaternion_detail::exponent(x.real), quaternion_detail::exponent(x.imaginary));
		const auto& q = x.real.coefficients();
		const auto& r = x.imaginary.coefficients();
		std::complex<double> reduced{};
		const auto component = [&](std::size_t i)
		{
			return std::complex<double>{std::ldexp(static_cast<double>(q.at({i})), -e),
			                            std::ldexp(static_cast<double>(r.at({i})), -e)};
		};
		for (std::size_t i = 0; i < 4; ++i)
		{
			const auto z = component(i);
			reduced += z * z;
		}
		if (reduced == std::complex<double>{})
			return std::unexpected(NumericError::zero_divisor);
		linalg::Vec4<T> a, b;
		for (std::size_t i = 0; i < 4; ++i)
		{
			const auto result = (i == 0 ? component(i) : -component(i)) / reduced;
			a.at({i}) = static_cast<T>(std::ldexp(result.real(), -e));
			b.at({i}) = static_cast<T>(std::ldexp(result.imag(), -e));
		}
		return checked_result(BiQuat<T>{Quat<T>{a}, Quat<T>{b}});
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto is_invertible(const BiQuat<T>& x) noexcept -> bool
	{
		const auto inverse = try_inverse(x);
		return inverse || inverse.error() == NumericError::out_of_range;
	}
} // namespace almond::math::numbers
namespace almond::math
{
	template <int S>
	struct algebra_traits<numbers::CentralQuaternion<S>>
	{
		static constexpr std::size_t dimension = 8;
		template <detail::SupportedCoefficient T>
		using number_type = numbers::Extension<linalg::Quat<T>, S>;
	};
} // namespace almond::math
