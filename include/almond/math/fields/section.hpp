#pragma once
#include "almond/math/coordinates/atlas.hpp"
namespace almond::math::fields
{
	template <class C>
	using TangentSpace = typename C::Local;
	template <class C>
	using CotangentSpace = dual_t<TangentSpace<C>>;
	template <class C>
	using Tangent = Element<TangentSpace<C>, typename C::Scalar>;
	template <class C>
	using Covector = Element<CotangentSpace<C>, typename C::Scalar>;

	/// Chart identity matters for charts of the same type with different parameters.
	template <class C>
	struct Anchor
	{
		const C* chart;
		typename C::Arguments point;
		Anchor(const C& map, typename C::Arguments p) : chart(&map), point(p) {}
		Anchor(const C&&, typename C::Arguments) = delete;
		bool operator==(const Anchor& other) const noexcept
		{
			if (chart != other.chart)
				return false;
			auto a = point.components(), b = other.point.components();
			for (std::size_t k = 0; k < C::DomainType::dimension; ++k)
				if (a[k] != b[k])
					return false;
			return true;
		}
	};
	template <class C, class Value>
	struct Section
	{
		Anchor<C> anchor;
		Value value;
	};
	template <class C, class V>
	requires requires(V a) {
		{
			a + a
		} -> std::same_as<V>;
	}
	auto add(const Section<C, V>& a, const Section<C, V>& b) -> std::expected<Section<C, V>, NumericError>
	{
		if (a.anchor != b.anchor)
			return std::unexpected(NumericError::wrong_component);
		return Section<C, V>{a.anchor, a.value + b.value};
	}
	template <class C>
	auto pair(const Section<C, Covector<C>>& a, const Section<C, Tangent<C>>& b)
		-> std::expected<typename C::Scalar, NumericError>
	{
		if (a.anchor != b.anchor)
			return std::unexpected(NumericError::wrong_component);
		return linalg::pair(a.value, b.value);
	}
	template <class A, class B>
	auto reframe(const Section<A, Tangent<A>>& x, const B& target)
		-> std::expected<Section<B, Tangent<B>>, NumericError>
	{
		auto t = coordinates::transition(*x.anchor.chart, target, x.anchor.point);
		if (!t)
			return std::unexpected(t.error());
		return Section<B, Tangent<B>>{Anchor{target, t->point}, t->push(x.value)};
	}
	template <class A, class B>
	auto reframe(const Section<A, Covector<A>>& x, const B& target)
		-> std::expected<Section<B, Covector<B>>, NumericError>
	{
		auto t = coordinates::transition(*x.anchor.chart, target, x.anchor.point);
		if (!t)
			return std::unexpected(t.error());
		auto f = linalg::qr(linalg::dual_map(t->tangent));
		if (!f)
			return std::unexpected(f.error());
		auto y = linalg::least_squares(*f, x.value);
		if (!y)
			return std::unexpected(y.error());
		return Section<B, Covector<B>>{Anchor{target, t->point}, *y};
	}
} // namespace almond::math::fields
