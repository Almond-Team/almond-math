#pragma once

#include <array>

#include "almond/math/geometry/aabb.hpp"
#include "almond/math/geometry/camera.hpp"
#include "almond/math/geometry/queries.hpp"

namespace almond::math::geometry
{
	template <detail::SupportedCoefficient T, typename F>
	struct TangentFrame
	{
		linalg::Vec3<T, F> normal, tangent, bitangent;
		T sign;
	};

	template <detail::SupportedCoefficient T, typename A, typename B>
	[[nodiscard]] auto tangent_frame(const Affine<T, A, B>& map, Normal<T, A> n, Direction<T, A> tangent,
	                                 std::type_identity_t<T> uv) noexcept
		-> std::expected<TangentFrame<T, B>, NumericError>
	{
		if (!std::isfinite(uv))
			return std::unexpected(NumericError::non_finite);
		if (std::abs(uv) != T{1})
			return std::unexpected(NumericError::invalid_argument);
		auto normal = transform_normal(map, n);
		if (!normal)
			return std::unexpected(normal.error());
		auto axis = linalg::try_normalize(normal->coordinates());
		auto v = linalg::try_normalize(transform_direction(map, tangent).coordinates());
		if (!axis || !v)
			return std::unexpected(axis ? v.error() : axis.error());
		auto t = *v - scale(*axis, linalg::dot(*v, *axis));
		if (linalg::length(t) <= static_cast<T>(1e-6))
			return std::unexpected(NumericError::degenerate);
		auto unit = linalg::try_normalize(t);
		if (!unit)
			return std::unexpected(unit.error());
		const auto sign = linalg::determinant(map.linear) < T{} ? -uv : uv;
		return TangentFrame<T, B>{*axis, *unit, scale(linalg::cross(*axis, *unit), sign), sign};
	}

	enum class Visibility
	{
		outside,
		boundary,
		inside
	};
	template <detail::SupportedCoefficient T, typename Frame>
	struct FrustumPlanes
	{
		std::array<linalg::Vec4<T, Frame>, 6> planes;
	};

	template <ClipConvention Convention, typename Frame, typename To, detail::SupportedCoefficient T>
	[[nodiscard]] auto
	extract_planes(const linalg::LinearMap<VectorSpace<4, Frame>, VectorSpace<4, To>, T>& vp) noexcept
		-> std::expected<FrustumPlanes<T, Frame>, NumericError>
	{
		if (!detail::finite(vp))
			return std::unexpected(NumericError::non_finite);
		FrustumPlanes<T, Frame> result;
		for (std::size_t k = 0; k < 4; ++k)
		{
			for (std::size_t j = 0; j < 3; ++j)
			{
				result.planes.at(2 * j).at({k}) = vp(3, k) + vp(j, k);
				result.planes.at(2 * j + 1).at({k}) = vp(3, k) - vp(j, k);
			}
			if constexpr (Convention.depth == DepthRange::zero_to_one)
				result.planes[4].at({k}) = vp(2, k);
		}
		if constexpr (Convention.order == DepthOrder::reverse)
			std::swap(result.planes[4], result.planes[5]);
		for (auto& p : result.planes)
		{
			if (!detail::finite(p))
				return std::unexpected(NumericError::out_of_range);
			if (p[0] == 0 && p[1] == 0 && p[2] == 0)
				return std::unexpected(NumericError::degenerate);
		}
		return result;
	}

	template <detail::SupportedCoefficient T, typename F>
	[[nodiscard]] auto classify(const FrustumPlanes<T, F>& planes, Point<T, F> center,
	                            std::type_identity_t<T> radius = T{}, linalg::Vec3<T, F> extent = {}) noexcept
		-> std::expected<Visibility, NumericError>
	{
		if (!detail::finite(center.coordinates()) || !detail::finite(extent) || !std::isfinite(radius))
			return std::unexpected(NumericError::non_finite);
		if (radius < T{} || extent[0] < 0 || extent[1] < 0 || extent[2] < 0)
			return std::unexpected(NumericError::invalid_argument);
		auto result = Visibility::inside;
		for (auto& p : planes.planes)
		{
			auto n = linalg::make_vec<T, F>(p[0], p[1], p[2]);
			auto reach = linalg::length(n) * radius;
			auto d = p[3], bound = std::abs(p[3]);
			for (unsigned j = 0; j < 3; ++j)
			{
				const auto term = n[j] * center.coordinates()[j];
				d += term;
				bound += std::abs(term);
				reach += std::abs(n[j]) * extent[j];
			}
			const auto eps = static_cast<T>(1e-6) * (bound + reach);
			if (d < -reach - eps)
				return Visibility::outside;
			if (d <= reach + eps)
				result = Visibility::boundary;
		}
		return result;
	}

	template <detail::SupportedCoefficient T, typename F>
	[[nodiscard]] auto classify(const FrustumPlanes<T, F>& planes, const Aabb<T, F>& box) noexcept
		-> std::expected<Visibility, NumericError>
	{
		if (box.empty())
			return Visibility::outside;
		auto lo = scale(box.minimum().coordinates(), T{.5});
		auto hi = scale(box.maximum().coordinates(), T{.5});
		return classify(planes, Point<T, F>{lo + hi}, T{}, hi - lo);
	}

	template <detail::SupportedCoefficient T, typename F>
	[[nodiscard]] auto signed_distance(Point<T, F> point, const Plane<T, F>& plane) noexcept
		-> std::expected<T, NumericError>
	{
		if (!detail::finite(point.coordinates()))
			return std::unexpected(NumericError::non_finite);
		auto n = plane.normal().coordinates();
		auto d = linalg::dot(point.coordinates(), *linalg::try_normalize(n)) + plane.offset() / linalg::length(n);
		if (!std::isfinite(d))
			return std::unexpected(NumericError::out_of_range);
		return d;
	}
	template <detail::SupportedCoefficient T, typename F>
	[[nodiscard]] auto closest_point(Point<T, F> p, const Plane<T, F>& plane) noexcept
		-> std::expected<Point<T, F>, NumericError>
	{
		auto d = signed_distance(p, plane);
		if (!d)
			return std::unexpected(d.error());
		auto q = p.coordinates() - scale(*linalg::try_normalize(plane.normal().coordinates()), *d);
		if (!detail::finite(q))
			return std::unexpected(NumericError::out_of_range);
		return Point<T, F>{q};
	}
	template <detail::SupportedCoefficient T, typename F>
	[[nodiscard]] auto closest_point(Point<T, F> p, const Aabb<T, F>& box) noexcept
		-> std::expected<Point<T, F>, NumericError>
	{
		if (box.empty())
			return std::unexpected(NumericError::invalid_argument);
		if (!detail::finite(p.coordinates()))
			return std::unexpected(NumericError::non_finite);
		auto q = p.coordinates();
		for (unsigned i = 0; i < 3; ++i)
			q[i] = std::clamp(q[i], box.minimum().coordinates()[i], box.maximum().coordinates()[i]);
		return Point<T, F>{q};
	}
	template <typename Shape, typename T, typename F>
	concept DistanceTarget =
		std::same_as<Shape, Aabb<T, F>> || std::same_as<Shape, Plane<T, F>> || std::same_as<Shape, Segment<T, F>>;

	template <detail::SupportedCoefficient T, typename F, DistanceTarget<T, F> Shape>
	[[nodiscard]] auto distance(Point<T, F> p, const Shape& shape) noexcept -> std::expected<T, NumericError>
	{
		if constexpr (std::same_as<Shape, Plane<T, F>>)
		{
			auto d = signed_distance(p, shape);
			if (!d)
				return std::unexpected(d.error());
			return std::abs(*d);
		}
		else
		{
			auto q = closest_point(p, shape);
			if (!q)
				return std::unexpected(q.error());
			if constexpr (std::same_as<Shape, Segment<T, F>>)
				return std::sqrt(q->distance_squared);
			else
			{
				auto d = linalg::distance(p.coordinates(), q->coordinates());
				if (!std::isfinite(d))
					return std::unexpected(NumericError::out_of_range);
				return d;
			}
		}
	}
	template <detail::SupportedCoefficient T, typename F, DistanceTarget<T, F> Shape>
	[[nodiscard]] auto distance_squared(Point<T, F> p, const Shape& shape) noexcept -> std::expected<T, NumericError>
	{
		if constexpr (std::same_as<Shape, Segment<T, F>>)
		{
			auto q = closest_point(p, shape);
			if (!q)
				return std::unexpected(q.error());
			return q->distance_squared;
		}
		auto d = distance(p, shape);
		if (!d)
			return std::unexpected(d.error());
		if (!std::isfinite(*d * *d))
			return std::unexpected(NumericError::out_of_range);
		return *d * *d;
	}
} // namespace almond::math::geometry
