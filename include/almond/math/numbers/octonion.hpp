#pragma once

#include <algorithm>
#include <cmath>

#include "almond/math/linalg/quaternion.hpp"
#include "almond/math/numbers/arithmetic.hpp"

namespace almond::math::numbers
{
	struct OctonionAlgebra {};
	/// Ordered basis 1, i, j, k, ell, i ell, j ell, k ell. Keep product trees intact.
	template <detail::SupportedCoefficient T = float>
	struct Octonion
	{
		using Q = linalg::Quat<T>;
		Q a{}, b{};
		constexpr Octonion() noexcept = default;
		explicit constexpr Octonion(T x) noexcept : a(x, 0, 0, 0) {}
		explicit constexpr Octonion(Q x) noexcept : a(x) {}
		constexpr Octonion(Q x, Q y) noexcept : a(x), b(y) {}
		friend constexpr auto operator==(const Octonion&, const Octonion&) noexcept -> bool = default;
		friend constexpr auto operator+(Octonion x, Octonion y) noexcept -> Octonion
		{
			return {x.a + y.a, x.b + y.b};
		}
		friend constexpr auto operator-(Octonion x, Octonion y) noexcept -> Octonion
		{
			return {x.a - y.a, x.b - y.b};
		}
		friend constexpr auto operator-(Octonion x) noexcept -> Octonion
		{
			return {-x.a, -x.b};
		}
		friend constexpr auto operator*(Octonion x, T s) noexcept -> Octonion
		{
			return {x.a * s, x.b * s};
		}
		friend constexpr auto operator*(T s, Octonion x) noexcept -> Octonion
		{
			return x * s;
		}
		friend constexpr auto operator*(Octonion x, Octonion y) noexcept -> Octonion
		{
			return {x.a * y.a - linalg::conjugate(y.b) * x.b, y.b * x.a + x.b * linalg::conjugate(y.a)};
		}
	};
	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto conjugate(Octonion<T> x) noexcept -> Octonion<T>
	{
		return {linalg::conjugate(x.a), -x.b};
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto norm_squared(Octonion<T> x) noexcept -> T
	{
		return linalg::dot(x.a.coefficients(), x.a.coefficients()) +
		       linalg::dot(x.b.coefficients(), x.b.coefficients());
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto norm(Octonion<T> x) noexcept -> T
	{
		T length{};
		for (unsigned i = 0; i < 4; ++i)
			length = std::hypot(length, x.a.coefficients()[i], x.b.coefficients()[i]);
		return length;
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto is_finite(const Octonion<T>& x) noexcept -> bool
	{
		return is_finite(x.a) && is_finite(x.b);
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto is_invertible(const Octonion<T>& x) noexcept -> bool
	{
		return is_finite(x) && x != Octonion<T>{};
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto try_inverse(Octonion<T> x) noexcept -> std::expected<Octonion<T>, NumericError>
	{
		if (!is_finite(x))
			return std::unexpected(NumericError::non_finite);
		T m{};
		for (unsigned i = 0; i < 4; ++i)
			m = std::max({m, std::abs(x.a.coefficients()[i]), std::abs(x.b.coefficients()[i])});
		if (!m)
			return std::unexpected(NumericError::zero_divisor);
		const auto divided = [](auto q, T d)
		{
			auto v = q.coefficients();
			for (unsigned i = 0; i < 4; ++i)
				v[i] /= d;
			return linalg::Quat<T>{v};
		};
		const Octonion<T> scaled{divided(x.a, m), divided(x.b, m)};
		const auto y = conjugate(scaled) * (T{1} / norm_squared(scaled));
		return checked_result(Octonion<T>{divided(y.a, m), divided(y.b, m)});
	}
} // namespace almond::math::numbers
namespace almond::math
{
	template <>
	struct algebra_traits<numbers::OctonionAlgebra>
	{
		static constexpr std::size_t dimension = 8;
		static constexpr bool associative = false;
		template <detail::SupportedCoefficient T>
		using number_type = numbers::Octonion<T>;
	};
	template <detail::SupportedCoefficient T>
	struct coefficient_traits<numbers::Octonion<T>>
	{
		using storage_type = numbers::Octonion<T>;
		static constexpr bool associative = false, commutative = false;
		static constexpr auto zero() noexcept -> storage_type
		{
			return {};
		}
		static constexpr auto one() noexcept -> storage_type
		{
			return storage_type{T{1}};
		}
		static constexpr auto conjugate(storage_type x) noexcept -> storage_type
		{
			return numbers::conjugate(x);
		}
	};
} // namespace almond::math
