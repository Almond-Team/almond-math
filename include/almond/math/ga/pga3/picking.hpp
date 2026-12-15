#pragma once

#include "almond/math/ga/pga3/incidence.hpp"
#include "almond/math/geometry/queries.hpp"

namespace almond::math::ga::pga3
{
	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	struct PickingIncidence
	{
		geometry::PlaneRelation relation;
		std::optional<Point<T, Frame>> projective;
		std::optional<geometry::PlaneHit<T, Frame>> hit;
	};

	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto to_projective(const geometry::Line<T, Frame>& line) noexcept
		-> std::expected<Line<T, Frame>, NumericError>
	{
		const auto at = Point<T, Frame>::make(line.origin().coordinates());
		const auto ideal = Point<T, Frame>::make(line.axis().direction().coordinates(), T{});
		if (!at || !ideal)
		{
			return std::unexpected(!at ? at.error() : ideal.error());
		}
		return join(*at, *ideal);
	}

	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto meet(const geometry::Ray<T, Frame>& ray, const Plane<T, Frame>& plane) noexcept
		-> std::expected<PickingIncidence<T, Frame>, NumericError>
	{
		const auto line = to_projective(*geometry::Line<T, Frame>::make(ray.origin(), ray.axis()));
		if (!line)
		{
			return std::unexpected(line.error());
		}
		const auto projective = meet(*line, plane);
		using Result = PickingIncidence<T, Frame>;
		using Relation = geometry::PlaneRelation;
		if (!projective)
		{
			if (projective.error() == NumericError::degenerate)
			{
				return Result{Relation::coplanar, {}, {}};
			}
			return std::unexpected(projective.error());
		}
		if (projective->ideal())
		{
			return Result{Relation::parallel, *projective, {}};
		}
		const auto point = projective->cartesian();
		if (!point)
		{
			return std::unexpected(point.error());
		}
		const auto distance = linalg::dot((*point - ray.origin()).coordinates(), ray.axis().direction().coordinates());
		if (!std::isfinite(distance))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		if (distance < T{})
		{
			return Result{Relation::behind_ray, *projective, {}};
		}
		return Result{Relation::finite, *projective, geometry::PlaneHit<T, Frame>{*point, distance}};
	}
} // namespace almond::math::ga::pga3
