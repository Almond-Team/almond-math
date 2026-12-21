#pragma once
#include "almond/math/coordinates/chart.hpp"

namespace almond::math::coordinates
{
	namespace charts
	{
		template <class C, std::size_t... I>
		struct Slice {};
		template <std::size_t... I, class S, class B, class P>
		auto expand(const Element<S, B>& u, const P& fixed)
		{
			Element<typename P::space_type, B> out;
			for (std::size_t k = 0; k < space_traits<typename P::space_type>::dimension; ++k)
				out[k] = constant<B>(fixed[k]);
			std::size_t i = 0;
			((out[I] = u[i++]), ...);
			return out;
		}
		template <class D, class T, std::size_t... I>
		auto cut(const Coordinates<D, T>& p, std::index_sequence<I...>)
		{
			auto v = p.components();
			auto seam = []<typename A>(T x)
			{
				if constexpr (A::range == Range::periodic)
					return x == 0;
				if constexpr (A::range == Range::signed_periodic)
					return x == -std::numbers::pi_v<T>;
				return false;
			};
			return (seam.template operator()<typename D::template axis<I>>(v[I]) || ...);
		}
	} // namespace charts
	template <std::size_t... I, class D, std::size_t N, class Frame, class T, class F, class Inv, class Region>
	requires(sizeof...(I) > 0 && ((I < D::dimension) && ...) && axes::distinct<typename D::template axis<I>...>)
	auto restrict_axes(const Chart<D, N, Frame, T, F, Inv, Region>& c, Coordinates<D, T> p)
	{
		using R = Domain<charts::Slice<D, I...>, typename D::template axis<I>...>;
		auto expand = [fixed = p.components()](const auto& y)
		{
			return charts::expand<I...>(y, fixed);
		};
		return chart<R, N, Frame, T>(
			[expand, f = c.formula](const auto& y)
			{
				return f(expand(y));
			},
			nullptr,
			[expand, inside = c.contains](const auto& y)
			{
				return inside(expand(y));
			});
	}

	template <class Source, class Target>
	struct Transition
	{
		typename Target::Arguments point;
		linalg::LinearMap<typename Source::Local, typename Target::Local, typename Source::Scalar> tangent;
		[[nodiscard]] auto push(const Element<typename Source::Local, typename Source::Scalar>& v) const
		{
			return linalg::apply(tangent, v);
		}
		[[nodiscard]] auto pull(const Element<dual_t<typename Target::Local>, typename Source::Scalar>& w) const
		{
			return linalg::apply(linalg::dual_map(tangent), w);
		}
	};
	template <class A, class B>
	requires std::same_as<typename A::Position, typename B::Position> &&
	         (A::DomainType::dimension == B::DomainType::dimension)
	auto transition(const A& from, const B& to, const typename A::Arguments& p)
		-> std::expected<Transition<A, B>, NumericError>
	{
		using T = typename A::Scalar;
		constexpr auto k = A::DomainType::dimension;
		auto x = from.evaluate(p);
		if (!x)
			return std::unexpected(x.error());
		auto q = to.inverse(*x);
		if (!q)
			return std::unexpected(q.error());
		if (charts::cut(*q, std::make_index_sequence<k>{}))
			return std::unexpected(NumericError::branch_cut);
		auto a = from.differential(p);
		auto b = to.differential(*q);
		if (!a || !b)
			return std::unexpected(!a ? a.error() : b.error());
		auto f = linalg::qr(*b);
		if (!f)
			return std::unexpected(f.error());
		auto change = linalg::least_squares(*f, *a);
		if (!change)
			return std::unexpected(change.error());
		auto qr = linalg::qr(*change);
		if (!qr)
			return std::unexpected(qr.error());
		auto rank = linalg::numerical_rank(*qr);
		if (!rank || rank->count != k)
			return std::unexpected(NumericError::singular);
		if (linalg::frobenius_norm(linalg::compose(*b, *change) - *a) >
		    128 * std::numeric_limits<T>::epsilon() * linalg::frobenius_norm(*a))
			return std::unexpected(NumericError::wrong_component);
		return Transition<A, B>{*q, *change};
	}

	template <class... C>
	struct Atlas
	{
		std::tuple<C...> charts;
		explicit Atlas(C... c) : charts(std::move(c)...) {}
		template <std::size_t I, std::size_t J>
		auto change(const typename std::tuple_element_t<I, std::tuple<C...>>::Arguments& p) const
		{
			return transition(std::get<I>(charts), std::get<J>(charts), p);
		}
	};
} // namespace almond::math::coordinates
