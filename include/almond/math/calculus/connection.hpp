#pragma once
#include "almond/math/calculus/chart_nabla.hpp"
#include "almond/math/tensor/product.hpp"

namespace almond::math::calculus
{
	/// Component i is the matrix acting on the vector in the second slot.
	template <class Op, class B>
	auto christoffel(const Op& op, const Element<typename Op::V, B>& x)
	{
		using V = typename Op::V;
		constexpr auto n = Op::n;
		std::array<linalg::LinearMap<V, V, B>, n> gamma{}, dg{};
		const auto inverse = op.geometry(x).sharp;
		for (std::size_t i = 0; i < n; ++i)
			dg[i] = op.partial(
				[&](const auto& y)
				{
					return op.gram(y);
				},
				x, i);
		const B half = coordinates::charts::constant<B>(0.5);
		for (std::size_t i = 0; i < n; ++i)
			for (std::size_t j = 0; j <= i; ++j)
			{
				linalg::Covector<V, B> lowered;
				for (std::size_t l = 0; l < n; ++l)
					lowered[l] = (dg[i](j, l) + dg[j](i, l) - dg[l](i, j)) * half;
				auto col = linalg::apply(inverse, lowered);
				linalg::set_column(gamma[i], j, col);
				linalg::set_column(gamma[j], i, col);
			}
		return gamma;
	}
	namespace local
	{
		template <class V, class B, class S>
		void connection_action(const linalg::LinearMap<V, V, B>& a, const Element<S, B>& t, Element<S, B>& out)
		{
			constexpr auto n = space_traits<V>::dimension;
			constexpr auto count = space_traits<S>::dimension;
			std::size_t stride = 1;
			auto act = [&]<class F>()
			{
				static_assert(std::same_as<F, V> || std::same_as<F, dual_t<V>>);
				for (std::size_t k = 0; k < count; ++k)
				{
					auto i = (k / stride) % n;
					for (std::size_t j = 0; j < n; ++j)
					{
						auto c = t.coefficients().data()[k - i * stride + j * stride];
						auto& y = out.coefficients().data()[k];
						if constexpr (std::same_as<F, V>)
							y = y + a(i, j) * c;
						else
							y = y - a(j, i) * c;
					}
				}
				stride *= n;
			};
			[]<class... F>(std::tuple<F...>*, auto& apply)
			{
				(apply.template operator()<F>(), ...);
			}(static_cast<typename detail::factors_of<S>::type*>(nullptr), act);
		}
	} // namespace local
	/// The ordinary derivative may also come from a field given only along a curve.
	template <class Op, class B, class A>
	auto along_curve(const Op& op, const Element<typename Op::V, B>& x, const Element<typename Op::V, B>& velocity,
	                 const A& value, A rate)
	{
		if constexpr (!std::same_as<A, B>)
		{
			auto g = christoffel(op, x);
			linalg::LinearMap<typename Op::V, typename Op::V, B> a;
			for (std::size_t i = 0; i < Op::n; ++i)
				a += g[i] * velocity[i];
			local::connection_action(a, value, rate);
		}
		return rate;
	}
	template <class Op, class F, class B>
	auto covariant(const Op& op, const F& f, const Element<typename Op::V, B>& x, const Element<typename Op::V, B>& v)
	{
		auto y = f(x);
		decltype(y) rate{};
		for (std::size_t i = 0; i < Op::n; ++i)
			rate = rate + op.partial(f, x, i) * v[i];
		return along_curve(op, x, v, y, rate);
	}
	template <class Op, class F>
	auto covariant_hessian(Op op, F f)
	{
		return [op, df = op.df(f)]<class B>(const Element<typename Op::V, B>& x)
		{
			using V = typename Op::V;
			linalg::LinearMap<V, dual_t<V>, B> h;
			auto g = christoffel(op, x);
			auto a = df(x);
			for (std::size_t i = 0; i < Op::n; ++i)
				linalg::set_column(h, i, op.partial(df, x, i) - linalg::pullback(g[i], a));
			return h;
		};
	}
} // namespace almond::math::calculus
