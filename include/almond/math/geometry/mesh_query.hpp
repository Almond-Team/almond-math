#pragma once

#include <cmath>
#include <expected>
#include <optional>
#include <span>

#include "almond/math/geometry/affine.hpp"
#include "almond/math/geometry/mesh_view.hpp"
#include "almond/math/geometry/triangle_query.hpp"
#include "almond/math/linalg/matrix_ops.hpp"

namespace almond::math::geometry
{
	template <detail::SupportedCoefficient T, typename Frame>
	struct MappedRay
	{
		Ray<T, Frame> ray;
		T distance_scale;
	};

	/// Mapped distances are original distances multiplied by distance_scale.
	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto transform_ray(const Affine<T, From, To>& map, const Ray<T, From>& ray) noexcept
		-> std::expected<MappedRay<T, To>, NumericError>
	{
		if (!detail::finite(map.linear) || !detail::finite(map.translation.coordinates()))
		{
			return std::unexpected(NumericError::non_finite);
		}
		const auto direction = transform_direction(map, ray.axis().direction());
		const auto length = linalg::length(direction.coordinates());
		if (!std::isfinite(length))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		if (length == T{})
		{
			return std::unexpected(NumericError::degenerate);
		}
		const auto axis = UnitDirection<T, To>::make(direction);
		const auto origin = transform_point(map, ray.origin());
		if (!axis || !detail::finite(origin.coordinates()))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return MappedRay<T, To>{*Ray<T, To>::make(origin, *axis), length};
	}

	template <detail::SupportedCoefficient T, typename Frame>
	struct MeshHit
	{
		std::size_t face;
		TriangleHit<T, Frame> intersection;
	};

	/// An optional order selects face IDs from the original mesh. Empty order visits every face.
	template <detail::SupportedCoefficient T, typename Frame, std::unsigned_integral I>
	[[nodiscard]] auto closest_hit(const Ray<T, Frame>& ray, const MeshView<T, Frame, I>& mesh,
	                               FaceCull cull = FaceCull::none, TriangleBoundary boundary = TriangleBoundary::closed,
	                               std::span<const std::size_t> order = {}) noexcept
		-> std::expected<std::optional<MeshHit<T, Frame>>, NumericError>
	{
		std::optional<MeshHit<T, Frame>> best;
		const auto count = order.empty() ? mesh.face_count() : order.size();
		for (std::size_t i = 0; i < count; ++i)
		{
			const auto face = order.empty() ? i : order.subspan(i, 1).front();
			if (face >= mesh.face_count())
			{
				return std::unexpected(NumericError::invalid_argument);
			}
			const auto vertices = mesh.vertices(face);
			const auto triangle = Triangle<T, Frame>::make(vertices.at(0), vertices.at(1), vertices.at(2));
			if (!triangle)
			{
				if (triangle.error() == NumericError::degenerate)
				{
					continue;
				}
				return std::unexpected(triangle.error());
			}
			const auto candidate = intersect(ray, *triangle, cull, boundary);
			if (!candidate)
			{
				return std::unexpected(candidate.error());
			}
			if (candidate->hit && (!best || candidate->hit->distance < best->intersection.distance ||
			                       (candidate->hit->distance == best->intersection.distance && face < best->face)))
			{
				best = MeshHit<T, Frame>{face, *candidate->hit};
			}
		}
		return best;
	}

	template <detail::SupportedCoefficient T, typename Frame, typename Local, std::unsigned_integral I>
	[[nodiscard]] auto closest_hit(const Ray<T, Frame>& ray, const Affine<T, Frame, Local>& to_local,
	                               const MeshView<T, Local, I>& mesh, FaceCull cull = FaceCull::none,
	                               TriangleBoundary boundary = TriangleBoundary::closed,
	                               std::span<const std::size_t> order = {}) noexcept
		-> std::expected<std::optional<MeshHit<T, Frame>>, NumericError>
	{
		const auto local_ray = transform_ray(to_local, ray);
		if (!local_ray)
		{
			return std::unexpected(local_ray.error());
		}
		const auto winding = orientation(Point<T, Local>{}, Point<T, Local>{linalg::column(to_local.linear, 0)},
		                                 Point<T, Local>{linalg::column(to_local.linear, 1)},
		                                 Point<T, Local>{linalg::column(to_local.linear, 2)});
		if (!winding || *winding == Orientation::zero)
		{
			return std::unexpected(NumericError::singular);
		}
		if (*winding == Orientation::negative && cull != FaceCull::none)
		{
			cull = cull == FaceCull::front ? FaceCull::back : FaceCull::front;
		}
		const auto result = closest_hit(local_ray->ray, mesh, cull, boundary, order);
		if (!result)
		{
			return std::unexpected(result.error());
		}
		if (!*result)
		{
			return std::nullopt;
		}
		const auto& [id, hit] = **result;
		const auto distance = hit.distance / local_ray->distance_scale;
		if (!std::isfinite(distance))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		const auto point = ray.at(distance);
		if (!point)
		{
			return std::unexpected(point.error());
		}
		return MeshHit<T, Frame>{id, {*point, distance, hit.barycentric}};
	}
} // namespace almond::math::geometry
