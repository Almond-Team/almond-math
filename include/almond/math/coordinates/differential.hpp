#pragma once
#include "almond/math/calculus/difference.hpp"
#include "almond/math/calculus/higher.hpp"
#include "almond/math/coordinates/frame.hpp"
namespace almond::math::coordinates
{
	template <class C>
	struct Variation
	{
		using F = CoordinateFrame<C>;
		Element<typename C::World, typename C::Scalar> position;
		typename C::Differential jacobian;
		typename F::Matrix gram;
		typename C::Scalar density;
	};
	template <class C>
	struct ChartJet
	{
		using F = CoordinateFrame<C>;
		using T = typename C::Scalar;
		F frame;
		std::array<typename C::Differential, F::dimension> second;
		[[nodiscard]] auto jvp(const typename F::Vector& v) const -> Variation<C>
		{
			typename C::Differential dj;
			for (std::size_t k = 0; k < F::dimension; ++k)
				dj += second[k] * v[k];
			auto half = linalg::compose(linalg::transpose(frame.jacobian), dj);
			return {linalg::apply(frame.jacobian, v), dj, half + linalg::transpose(half),
			        frame.density * linalg::trace(linalg::compose(frame.reciprocal, dj))};
		}
		/// Dual coefficients of the output Gram matrix pair componentwise.
		[[nodiscard]] auto vjp(const linalg::Covector<typename C::World, T>& position,
		                       const typename F::Matrix& metric_seed = {}, T density_seed = {}) const
		{
			auto out = linalg::pullback(frame.jacobian, position);
			auto weight = linalg::compose(frame.jacobian, metric_seed + linalg::transpose(metric_seed)) +
			              linalg::transpose(frame.reciprocal) * (density_seed * frame.density);
			for (std::size_t k = 0; k < F::dimension; ++k)
				out[k] += linalg::trace(linalg::compose(linalg::transpose(weight), second[k]));
			return out;
		}
	};
	template <class C>
	[[nodiscard]] auto prepare_jet(const C& map, const typename C::Arguments& p,
	                               calculus::Orientation o = calculus::Orientation::positive)
		-> std::expected<ChartJet<C>, NumericError>
	{
		auto frame = prepare_frame(map, p, o);
		if (!frame)
			return std::unexpected(frame.error());
		ChartJet<C> result{*frame, {}};
		for (std::size_t i = 0; i < result.second.size(); ++i)
			for (std::size_t j = 0; j <= i; ++j)
			{
				typename CoordinateFrame<C>::Vector a, b;
				a[i] = 1;
				b[j] = 1;
				auto term = calculus::bilinear(map.formula, calculus::at(p.components()), calculus::along(a),
				                               calculus::along(b));
				if (!linalg::factorization::finite(term))
					return std::unexpected(NumericError::non_finite);
				linalg::set_column(result.second[i], j, term);
				linalg::set_column(result.second[j], i, term);
			}
		return result;
	}
	/// A stencil stays inside this parameter patch. Wrapping must be requested explicitly.
	template <class C>
	auto stencil_domain(const C& c, bool periodic = false)
	{
		return [&c, periodic](const auto&, const auto& y)
		{
			auto p = C::Arguments::from_components(y);
			if (!p || !c.contains(p->components()))
				return false;
			if (!periodic)
				for (std::size_t i = 0; i < C::DomainType::dimension; ++i)
					if (y[i] != p->components()[i])
						return false;
			return true;
		};
	}
	template <class C>
	auto difference(const C& c, const typename C::Arguments& p, const typename CoordinateFrame<C>::Vector& v,
	                typename C::Scalar h, calculus::Stencil mode = calculus::Stencil::central, bool periodic = false)
	{
		return calculus::directional_difference(c.formula, p.components(), v, h, mode, stencil_domain(c, periodic));
	}
} // namespace almond::math::coordinates
