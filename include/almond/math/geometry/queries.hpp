#pragma once

#include <algorithm>
#include <cmath>
#include <expected>
#include <limits>
#include <optional>
#include <span>

#include "almond/math/geometry/primitives.hpp"
#include "almond/math/linalg/basis.hpp"

namespace almond::math::geometry
{
	enum class PlaneRelation
	{
		finite,
		parallel,
		coplanar,
		behind_ray,
	};

	template <detail::SupportedCoefficient T, typename Frame>
	struct PlaneHit
	{
		Point<T, Frame> point;
		T distance;
	};

	template <detail::SupportedCoefficient T, typename Frame>
	struct PlaneIntersection
	{
		PlaneRelation relation;
		std::optional<PlaneHit<T, Frame>> hit;
	};

	template <detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto intersect(const Line<T, Frame>& line, const Plane<T, Frame>& plane) noexcept
		-> std::expected<PlaneIntersection<T, Frame>, NumericError>
	{
		const auto normal = plane.normal();
		const auto origin = line.origin();
		const auto direction = line.axis().direction();
		double normal_scale{};
		double point_scale = 1.0;
		for (std::size_t axis = 0; axis < 3; ++axis)
		{
			normal_scale = std::max(normal_scale, std::abs(static_cast<double>(normal.coordinates().at({axis}))));
			point_scale = std::max(point_scale, std::abs(static_cast<double>(origin.coordinates().at({axis}))));
		}
		const auto offset = static_cast<double>(plane.offset());
		// Dividing in this order avoids overflowing a finite offset divided by a tiny normal.
		double numerator = (offset / point_scale) / normal_scale;
		double denominator{};
		for (std::size_t axis = 0; axis < 3; ++axis)
		{
			const auto n = static_cast<double>(normal.coordinates().at({axis})) / normal_scale;
			numerator = std::fma(n, static_cast<double>(origin.coordinates().at({axis})) / point_scale, numerator);
			denominator = std::fma(n, static_cast<double>(direction.coordinates().at({axis})), denominator);
		}
		if (denominator == 0.0)
		{
			return PlaneIntersection<T, Frame>{numerator == 0.0 ? PlaneRelation::coplanar : PlaneRelation::parallel,
			                                   std::nullopt};
		}
		const auto wide_distance = (-numerator / denominator) * point_scale;
		if (!std::isfinite(wide_distance) ||
		    std::abs(wide_distance) > static_cast<double>(std::numeric_limits<T>::max()))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		const auto distance = static_cast<T>(wide_distance);
		const auto point = line.at(distance);
		if (!point)
		{
			return std::unexpected(point.error());
		}
		return PlaneIntersection<T, Frame>{PlaneRelation::finite, PlaneHit<T, Frame>{*point, distance}};
	}

	template <detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto intersect(const Ray<T, Frame>& ray, const Plane<T, Frame>& plane) noexcept
		-> std::expected<PlaneIntersection<T, Frame>, NumericError>
	{
		const auto line = Line<T, Frame>::make(ray.origin(), ray.axis());
		auto result = intersect(*line, plane);
		if (result && result->hit && result->hit->distance < T{})
		{
			return PlaneIntersection<T, Frame>{PlaneRelation::behind_ray, std::nullopt};
		}
		return result;
	}

	template <typename PointType, detail::SupportedCoefficient T>
	struct ClosestSegmentPoint
	{
		PointType point;
		T parameter;
		T distance_squared;
	};

	namespace query_detail
	{
		template <typename Space, detail::SupportedCoefficient T>
		[[nodiscard]] auto closest(const Element<Space, T>& point, const Element<Space, T>& first,
		                           const Element<Space, T>& last) noexcept
			-> std::expected<ClosestSegmentPoint<Element<Space, T>, T>, NumericError>
		{
			if (!detail::finite(point) || !detail::finite(first) || !detail::finite(last))
			{
				return std::unexpected(NumericError::non_finite);
			}
			const auto delta = last - first;
			const auto relative = point - first;
			const auto size = linalg::length(delta);
			if (!std::isfinite(size) || !detail::finite(relative))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			const auto parameter =
				size == T{} ? T{} : std::clamp(linalg::dot(relative, delta / size) / size, T{}, T{1});
			const auto result = linalg::mix(first, last, parameter);
			const auto squared = linalg::distance_squared(point, result);
			if (!std::isfinite(squared))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			return ClosestSegmentPoint<Element<Space, T>, T>{result, parameter, squared};
		}
	} // namespace query_detail

	template <detail::SupportedCoefficient T, typename Tag>
	[[nodiscard]] auto closest_point(const linalg::Vec2<T, Tag>& point, const linalg::Vec2<T, Tag>& first,
	                                 const linalg::Vec2<T, Tag>& last) noexcept
	{
		return query_detail::closest(point, first, last);
	}

	template <detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto closest_point(Point<T, Frame> point, const Segment<T, Frame>& segment) noexcept
		-> std::expected<ClosestSegmentPoint<Point<T, Frame>, T>, NumericError>
	{
		const auto first = segment.first();
		const auto last = segment.last();
		const auto result = query_detail::closest(point.coordinates(), first.coordinates(), last.coordinates());
		if (!result)
		{
			return std::unexpected(result.error());
		}
		return ClosestSegmentPoint<Point<T, Frame>, T>{Point<T, Frame>{result->point}, result->parameter,
		                                               result->distance_squared};
	}
} // namespace almond::math::geometry
