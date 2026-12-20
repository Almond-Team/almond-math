#pragma once
#include "almond/math/spin/spin2.hpp"
#include "almond/math/spin/spin4.hpp"
namespace almond::math::spin
{
	template <typename T, typename A, typename B>
	[[nodiscard]] auto lift(const linalg::LinearMap<VectorSpace<2, A>, VectorSpace<2, B>, T>& m, CanonicalLift) noexcept
		-> std::expected<Spin2<T, A, B>, NumericError>
	{
		if (!detail::finite(m))
			return std::unexpected(NumericError::non_finite);
		auto s = Spin2<T, A, B>::rotation(std::atan2(m(1, 0), m(0, 0)));
		if (!s || !(linalg::frobenius_norm(s->matrix() - m) <= 64 * std::numeric_limits<T>::epsilon()))
			return std::unexpected(NumericError::invalid_argument);
		if (m(1, 0) == 0 && m(0, 0) < 0)
			return Spin2<T, A, B>::make({0, 1});
		return s->raw().real < 0 ? s->opposite() : *s;
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] auto lift(const linalg::LinearMap<VectorSpace<3, A>, VectorSpace<3, B>, T>& m, CanonicalLift) noexcept
		-> std::expected<Spin3<T, A, B>, NumericError>
	{
		auto q = linalg::try_rotation(m);
		if (!q)
			return std::unexpected(q.error());
		Spin3<T, A, B> s{*q};
		for (std::size_t j = 0; j < 4; ++j)
		{
			const T v = q->raw().coefficients().at({j});
			if (v != 0)
				return v < 0 ? s.opposite() : s;
		}
		return std::unexpected(NumericError::degenerate);
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] auto lift(const linalg::LinearMap<VectorSpace<4, A>, VectorSpace<4, B>, T>& m,
	                        CanonicalLift rule) noexcept
	{
		return Spin4<T, A, B>::lift(m, rule);
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] auto alignment(const Spin2<T, A, B>& a, const Spin2<T, A, B>& b) noexcept
	{
		return (numbers::conjugate(a.raw()) * b.raw()).real;
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] auto alignment(const Spin3<T, A, B>& a, const Spin3<T, A, B>& b) noexcept
	{
		return linalg::dot(a.raw().coefficients(), b.raw().coefficients());
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] auto alignment(const Spin4<T, A, B>& a, const Spin4<T, A, B>& b) noexcept
	{
		return linalg::dot(a.left.raw().coefficients(), b.left.raw().coefficients()) +
		       linalg::dot(a.right.raw().coefficients(), b.right.raw().coefficients());
	}
	template <typename Matrix, typename Reference>
	requires(!std::same_as<Reference, CanonicalLift>) &&
	        std::same_as<Reference,
	                     typename decltype(spin::lift(std::declval<const Matrix&>(), canonical_lift))::value_type>
	[[nodiscard]] auto lift(const Matrix& m, const Reference& reference) noexcept
	{
		auto s = lift(m, canonical_lift);
		if (s)
		{
			const auto score = alignment(*s, reference);
			if (std::abs(score) <= 16 * std::numeric_limits<decltype(+score)>::epsilon())
				s = std::unexpected(NumericError::ill_conditioned);
			else if (score < 0)
				*s = s->opposite();
		}
		return s;
	}
	/// Follow the chosen representatives without either hemisphere correction.
	template <typename T, typename A, typename B>
	[[nodiscard]] auto interpolate(const Spin4<T, A, B>& a, const Spin4<T, A, B>& b, std::type_identity_t<T> t) noexcept
		-> std::expected<Spin4<T, A, B>, NumericError>
	{
		if (!(t >= 0 && t <= 1))
			return std::unexpected(NumericError::invalid_argument);
		if (t == 0)
			return a;
		if (t == 1)
			return b;
		using U = linalg::UnitQuat<T, A, B>;
		auto path = [&](const U& first, const U& second) -> std::expected<U, NumericError>
		{
			const auto& x = first.raw().coefficients();
			const auto& y = second.raw().coefficients();
			const auto dot = linalg::dot(x, y);
			const auto v = y - x * dot;
			const auto sine = linalg::length(v);
			if (sine <= 16 * std::numeric_limits<T>::epsilon())
			{
				if (dot < 0)
					return std::unexpected(NumericError::ill_conditioned);
				return U::from_quat(linalg::Quat<T>{x * (1 - t) + y * t});
			}
			const auto angle = std::atan2(sine, dot) * t;
			return U::from_quat(linalg::Quat<T>{x * std::cos(angle) + v * (std::sin(angle) / sine)});
		};
		auto left = path(a.left, b.left), right = path(a.right, b.right);
		if (!left || !right)
			return std::unexpected(!left ? left.error() : right.error());
		return Spin4<T, A, B>{*left, *right};
	}
} // namespace almond::math::spin
