#pragma once

#include "almond/math/geometry/simplex.hpp"
#include "almond/math/sampling/geometric.hpp"

namespace almond::math::sampling
{
	template <std::size_t K, class Frame = void>
	struct SimplexPoint
	{
		geometry::Point<double, Frame> point;
		std::array<double, K + 1> barycentric;
	};

	namespace geometric_detail
	{
		template <std::size_t K, class Frame>
		auto simplex_point(Support support, const geometry::Simplex<K, double, Frame>& domain,
		                   const std::array<double, K + 1>& weights) noexcept
			-> Draw<SimplexPoint<K, Frame>, K == 2 ? Measure::area : Measure::volume>
		{
			if (domain.rank() != K)
				return std::unexpected(NumericError::degenerate);
			auto p = domain.reconstruct(weights);
			if (!p)
				return std::unexpected(p.error());
			return result<K == 2 ? Measure::area : Measure::volume>(support, SimplexPoint<K, Frame>{*p, weights},
			                                                        1 / domain.measure());
		}
	} // namespace geometric_detail

	[[nodiscard]] inline auto triangle_weights(double u, double v) noexcept
		-> std::expected<std::array<double, 3>, NumericError>
	{
		if (!geometric_detail::unit(u) || !geometric_detail::unit(v))
			return std::unexpected(NumericError::invalid_argument);
		const double s = std::sqrt(u);
		return std::array{1 - s, s * (1 - v), s * v};
	}
	template <class Frame>
	[[nodiscard]] auto triangle(probability::Support support, const geometry::Simplex<2, double, Frame>& domain,
	                            double u, double v) noexcept
		-> geometric_detail::Draw<SimplexPoint<2, Frame>, probability::Measure::area>
	{
		const auto weights = triangle_weights(u, v);
		if (!weights)
			return std::unexpected(weights.error());
		return geometric_detail::simplex_point(support, domain, *weights);
	}
	template <class Frame>
	[[nodiscard]] auto tetrahedron(probability::Support support, const geometry::Simplex<3, double, Frame>& domain,
	                               double u, double v, double w) noexcept
		-> geometric_detail::Draw<SimplexPoint<3, Frame>, probability::Measure::volume>
	{
		const auto face = triangle_weights(v, w);
		if (!face || !geometric_detail::unit(u))
			return std::unexpected(NumericError::invalid_argument);
		const double r = std::cbrt(u);
		return geometric_detail::simplex_point(support, domain,
		                                       std::array{1 - r, r * (*face)[0], r * (*face)[1], r * (*face)[2]});
	}
} // namespace almond::math::sampling
