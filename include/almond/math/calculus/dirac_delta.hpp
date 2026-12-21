#pragma once
#include <span>

#include "almond/math/calculus/chart_nabla.hpp"
namespace almond::math::calculus
{
	enum class Regularity
	{
		continuous,
		differentiable
	};
	template <class C>
	struct DiracDelta
	{
		using T = typename C::Scalar;
		using Vector = Element<typename C::Local, T>;
		typename C::Arguments point;
		T weight = T{1};
		template <class F>
		auto act(const C& c, const F& f) const -> std::expected<T, NumericError>
		{
			return on_chart(c).evaluate(
				[&](const auto& x)
				{
					return weight * f(x);
				},
				point);
		}
		template <class Op, class F>
		auto derivative(const Op& op, const F& f, const Vector& v, Regularity regularity) const
			-> std::expected<T, NumericError>
		{
			if (!op.chart().contains(point.components()))
				return std::unexpected(NumericError::out_of_range);
			if (regularity != Regularity::differentiable)
				return std::unexpected(NumericError::unavailable);
			return op.evaluate(
				[&](const auto& x)
				{
					T sum{};
					for (std::size_t i = 0; i < Op::n; ++i)
						sum += op.partial(f, x, i) * v[i];
					return -weight * sum;
				},
				point);
		}
		auto density_weight(const C& c) const -> std::expected<T, NumericError>
		{
			auto frame = coordinates::prepare_frame(c, point);
			if (!frame)
				return std::unexpected(frame.error());
			auto w = weight / frame->density;
			if (!std::isfinite(w))
				return std::unexpected(NumericError::non_finite);
			return w;
		}
	};
	template <class C, class F>
	auto point_load(const C& chart, std::span<const DiracDelta<C>> sources, const F& f)
		-> std::expected<typename C::Scalar, NumericError>
	{
		typename C::Scalar total{};
		for (auto& s : sources)
		{
			auto a = s.act(chart, f);
			if (!a)
				return std::unexpected(a.error());
			total += *a;
		}
		if (!std::isfinite(total))
			return std::unexpected(NumericError::non_finite);
		return total;
	}
} // namespace almond::math::calculus
