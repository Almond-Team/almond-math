#pragma once
#include "almond/math/lie/algebra.hpp"

namespace almond::math::lie
{
	template <typename F, typename T, typename A>
	[[nodiscard]] auto bracket(const Tangent<F, T, A>& x, const Tangent<F, T, A>& y) noexcept
	{
		const auto a = hat(x), b = hat(y);
		return vee<F>(linalg::compose(a, b) - linalg::compose(b, a));
	}
	template <typename F, typename T, typename A>
	[[nodiscard]] auto ad(const Tangent<F, T, A>& x, const Tangent<F, T, A>& y) noexcept
	{
		return bracket(x, y);
	}
	template <typename F, typename T, typename A, typename B>
	[[nodiscard]] auto adjoint(const Group<F, T, A, B>& g, const Tangent<F, T, A>& x) noexcept
		-> std::expected<Tangent<F, T, B>, NumericError>
	{
		const auto inv = linalg::try_inverse(g.matrix());
		if (!inv)
			return std::unexpected(inv.error());
		return vee<F>(linalg::compose(g.matrix(), linalg::compose(hat(x), *inv)));
	}
	template <typename F, typename T, typename A>
	[[nodiscard]] constexpr auto dual_matrix(const Cotangent<F, T, A>& y) noexcept
	{
		Tangent<F, T, A> x;
		auto coefficients = algebra_detail::inverse_gram(y);
		for (std::size_t i = 0; i < x.size; ++i)
			x[i] = coefficients[i];
		return hat(x);
	}
	template <typename F, typename T, typename A, typename B>
	[[nodiscard]] auto coadjoint(const Group<F, T, A, B>& g, const Cotangent<F, T, A>& y) noexcept
		-> std::expected<Cotangent<F, T, B>, NumericError>
	{
		auto inv = linalg::try_inverse(g.matrix());
		if (!inv)
			return std::unexpected(inv.error());
		const auto result =
			linalg::compose(linalg::transpose(*inv), linalg::compose(dual_matrix(y), linalg::transpose(g.matrix())));
		if (!detail::finite(result))
			return std::unexpected(NumericError::out_of_range);
		return algebra_detail::collect<F, T, B, true>(result);
	}
	template <typename F, typename T, typename A, typename B>
	requires(dimension<F> > 0)
	[[nodiscard]] auto adjoint_matrix(const Group<F, T, A, B>& g) noexcept
		-> std::expected<linalg::LinearMap<Coordinates<F, A>, Coordinates<F, B>, T>, NumericError>
	{
		const auto inv = linalg::try_inverse(g.matrix());
		if (!inv)
			return std::unexpected(inv.error());
		linalg::LinearMap<Coordinates<F, A>, Coordinates<F, B>, T> result;
		for (std::size_t j = 0; j < dimension<F>; ++j)
		{
			auto x = hat(*Tangent<F, T, A>::basis(j));
			auto v = vee<F>(linalg::compose(g.matrix(), linalg::compose(x, *inv)));
			if (!v)
				return std::unexpected(v.error());
			linalg::set_column(result, j, v->data);
		}
		return result;
	}
} // namespace almond::math::lie
