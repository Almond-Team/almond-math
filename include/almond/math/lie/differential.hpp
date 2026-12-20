#pragma once
#include "almond/math/lie/small_jacobian.hpp"

namespace almond::math::lie
{
	/// D inverse is -Ad_(g^-1) on the left and -Ad_g on the right.
	template <Side S, typename F, typename T, typename A, typename B>
	[[nodiscard]] auto inverse_jvp(const Group<F, T, A, B>& g, const Tangent<F, T, UpdateFrame<S, A, B>>& dx)
	{
		return transport<S>(g, -dx);
	}
	template <Side S, typename F, typename T, typename A, typename B>
	[[nodiscard]] auto inverse_vjp(const Group<F, T, A, B>& g, const Cotangent<F, T, UpdateFrame<S, B, A>>& w)
	{
		if constexpr (S == Side::left)
			return coadjoint(g, -w);
		else
			return lie::inverse(g).and_then(
				[&](auto inv)
				{
					return coadjoint(inv, -w);
				});
	}

	template <Side S, typename F, typename T, typename A, typename B, typename C>
	[[nodiscard]] auto compose_jvp(const Group<F, T, B, C>& g, const Group<F, T, A, B>& h,
	                               const Tangent<F, T, UpdateFrame<S, B, C>>& dg,
	                               const Tangent<F, T, UpdateFrame<S, A, B>>& dh)
	{
		if constexpr (S == Side::left)
			return transport<Side::right>(g, dh).transform(
				[&](auto x)
				{
					return dg + x;
				});
		else
			return transport<Side::left>(h, dg).transform(
				[&](auto x)
				{
					return x + dh;
				});
	}
	template <Side S, typename F, typename T, typename A, typename B, typename C>
	[[nodiscard]] auto compose_vjp(const Group<F, T, B, C>& g, const Group<F, T, A, B>& h,
	                               const Cotangent<F, T, UpdateFrame<S, A, C>>& w)
	{
		if constexpr (S == Side::left)
			return inverse_vjp<Side::right>(g, -w).transform(
				[&](auto x)
				{
					return std::pair{w, x};
				});
		else
			return inverse_vjp<Side::left>(h, -w).transform(
				[&](auto x)
				{
					return std::pair{x, w};
				});
	}

	template <typename F, typename T, typename A>
	[[nodiscard]] auto exp_differential(const Tangent<F, T, A>& x, Side side)
	{
		if constexpr (SmallFamily<F>)
			return SmallJacobian<F, T, A>::make(x, side);
		else
			return Jacobian<F, T, A>::make(x, side);
	}
	template <typename F, typename T, typename A>
	[[nodiscard]] auto log_jvp(const Group<F, T, A>& g, Side side, const Tangent<F, T, A>& v)
	{
		return lie::log(g)
		    .and_then(
				[&](auto x)
				{
					return exp_differential(x, side);
				})
		    .and_then(
				[&](const auto& j)
				{
					return j.solve(v);
				});
	}
	template <typename F, typename T, typename A>
	[[nodiscard]] auto log_vjp(const Group<F, T, A>& g, Side side, const Cotangent<F, T, A>& w)
	{
		return lie::log(g)
		    .and_then(
				[&](auto x)
				{
					return exp_differential(x, side);
				})
		    .and_then(
				[&](const auto& j)
				{
					return j.solve_transpose(w);
				});
	}

	/// Differentiate the point action, including the homogeneous translation generator.
	template <Side S, typename F, typename T, typename A, typename B>
	requires(dimension<F> > 0)
	[[nodiscard]] auto action_jacobian(const Group<F, T, A, B>& g, const geometry::Point<T, A, F::n>& p)
	{
		using Domain = Coordinates<F, UpdateFrame<S, A, B>>;
		using LocalSpace = VectorSpace<F::n, UpdateFrame<S, A, B>>;
		linalg::LinearMap<Domain, LocalSpace, T> j;
		const auto x = [&]()
		{
			if constexpr (S == Side::left)
				return g.apply(p).coordinates();
			else
				return p.coordinates();
		}();
		algebra_detail::Basis<F>::visit(
			[&](std::size_t k, std::size_t i, std::size_t col, int sign)
			{
				const T value = col == F::n ? T{1} : x.at({col});
				j(i, k) += sign > 0 ? value : -value;
			});
		if constexpr (S == Side::left)
			return j;
		else
			return linalg::compose(g.linear(), j);
	}
} // namespace almond::math::lie
