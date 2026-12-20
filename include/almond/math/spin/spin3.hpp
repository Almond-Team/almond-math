#pragma once
#include "almond/math/spin/module.hpp"
namespace almond::math::spin
{
	template <Module Rep = Module::pauli, typename From = void, typename To = From, typename T>
	requires(Rep != Module::phase)
	[[nodiscard]] constexpr auto complex_matrix(const linalg::Quat<T>& q) noexcept -> Representation<Rep, T, From, To>
	{
		const auto& c = q.coefficients();
		Representation<Rep, T, From, To> m;
		m(0, 0) = {c[0], c[1]};
		m(1, 0) = {c[2], -c[3]};
		m(0, 1) = -numbers::conjugate(m(1, 0));
		m(1, 1) = numbers::conjugate(m(0, 0));
		return m;
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] constexpr auto su2(const Spin3<T, A, B>& s) noexcept
	{
		return complex_matrix<Module::pauli, A, B>(s.raw());
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] auto from_su2(const linalg::LinearMap<Carrier<Module::pauli, A>, Carrier<Module::pauli, B>,
	                                                    numbers::Extension<T, -1>>& m) noexcept
		-> std::expected<Spin3<T, A, B>, NumericError>
	{
		constexpr T tolerance = 64 * std::numeric_limits<T>::epsilon();
		const auto a = m(0, 0), b = m(1, 0);
		const linalg::Quat<T> q{a.real, a.imaginary, b.real, -b.imaginary};
		const auto expected = complex_matrix<Module::pauli, A, B>(q);
		for (std::size_t j = 0; j < 2; ++j)
			for (std::size_t i = 0; i < 2; ++i)
			{
				auto e = m(i, j) - expected(i, j);
				if (!std::isfinite(e.real) || !std::isfinite(e.imaginary))
					return std::unexpected(NumericError::non_finite);
				if (std::hypot(e.real, e.imaginary) > tolerance)
					return std::unexpected(NumericError::invalid_argument);
			}
		if (std::abs(linalg::norm(q) - 1) > tolerance)
			return std::unexpected(NumericError::invalid_argument);
		return Spin3<T, A, B>{*linalg::UnitQuat<T, A, B>::from_quat(q)};
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] constexpr auto apply(const Spin3<T, A, B>& s, const Spinor<Module::pauli, T, A>& x) noexcept
	{
		return linalg::apply(su2(s), x);
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] constexpr auto apply(const Spin3<T, A, B>& s, const linalg::Vec3<T, A>& x) noexcept
	{
		return linalg::rotate(s.value, x);
	}
	template <typename T, typename A, typename B, typename C>
	[[nodiscard]] auto compose(const Spin3<T, B, C>& g, const Spin3<T, A, B>& h) noexcept
	{
		return Spin3<T, A, C>{linalg::compose(g.value, h.value)};
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] auto inverse(const Spin3<T, A, B>& g) noexcept
	{
		return Spin3<T, B, A>{linalg::inverse(g.value)};
	}
} // namespace almond::math::spin
