#pragma once
#include "almond/math/ga/cga3/construction.hpp"
namespace almond::math::ga::cga3
{
	enum class IntersectionKind
	{
		real,
		tangent,
		imaginary,
		coincident
	};
	template <typename T, typename F, typename Real>
	struct Intersection
	{
		IntersectionKind kind;
		std::variant<std::monostate, Point<T, F>, Real> value{};
	};
	template <typename T, typename F>
	using SphereCut = Intersection<T, F, Circle<T, F>>;
	template <typename T, typename F>
	using CircleCut = Intersection<T, F, PointPair<T, F>>;

	namespace conformal_detail
	{
		template <typename T, typename F>
		auto section_at(const Sphere<T, F>& sphere, linalg::Vec3<T, F> normal, T signed_height) noexcept
			-> std::expected<SphereCut<T, F>, NumericError>
		{
			using Cut = SphereCut<T, F>;
			const T h = std::abs(signed_height), r = sphere.radius();
			const auto tol = 64 * std::numeric_limits<T>::epsilon() * r;
			if (!std::isfinite(h))
				return std::unexpected(NumericError::out_of_range);
			if (h - r > tol)
				return Cut{IntersectionKind::imaginary};
			auto center =
				Point<T, F>::make(sphere.center().cartesian() + geometry::Displacement<T, F>{normal * signed_height});
			if (!center)
				return std::unexpected(center.error());
			if (r - h <= tol)
				return Cut{IntersectionKind::tangent, *center};
			auto circle =
				Circle<T, F>::make(*center, geometry::Normal<T, F>{normal}, r * std::sqrt((1 - h / r) * (1 + h / r)));
			if (!circle)
				return std::unexpected(circle.error());
			return Cut{IntersectionKind::real, *circle};
		}
	} // namespace conformal_detail
	template <typename T, typename F>
	[[nodiscard]] auto intersect(const Sphere<T, F>& a, const Sphere<T, F>& b) noexcept
		-> std::expected<SphereCut<T, F>, NumericError>
	{
		const auto v = (b.center().cartesian() - a.center().cartesian()).coordinates();
		const auto distance = linalg::length(v);
		if (!std::isfinite(distance))
			return std::unexpected(NumericError::out_of_range);
		const T scale = std::max({distance, a.radius(), b.radius()});
		const T d = distance / scale, r = a.radius() / scale, s = b.radius() / scale;
		const T tol = 64 * std::numeric_limits<T>::epsilon();
		if (d <= tol && std::abs(r - s) <= tol)
			return SphereCut<T, F>{IntersectionKind::coincident};
		if (d == 0 || d > r + s + tol || d < std::abs(r - s) - tol)
			return SphereCut<T, F>{IntersectionKind::imaginary};
		return conformal_detail::section_at(a, v / distance, scale * (d + (r - s) * (r + s) / d) / 2);
	}
	template <typename T, typename F>
	[[nodiscard]] auto intersect(const Sphere<T, F>& sphere, const geometry::Plane<T, F>& plane) noexcept
		-> std::expected<SphereCut<T, F>, NumericError>
	{
		const auto v = plane.normal().coordinates();
		const T length = linalg::length(v);
		if (!std::isfinite(length) || !length)
			return std::unexpected(NumericError::degenerate);
		const auto n = v / length;
		return conformal_detail::section_at(
			sphere, n, -plane.offset() / length - linalg::dot(n, sphere.center().cartesian().coordinates()));
	}
	template <typename T, typename F>
	[[nodiscard]] auto intersect(const Circle<T, F>& circle, const geometry::Plane<T, F>& plane) noexcept
		-> std::expected<CircleCut<T, F>, NumericError>
	{
		using Cut = CircleCut<T, F>;
		const auto axis = circle.normal().coordinates();
		const auto v = plane.normal().coordinates();
		const T length = linalg::length(v);
		if (!std::isfinite(length) || !length)
			return std::unexpected(NumericError::degenerate);
		const auto n = v / length;
		const auto u = linalg::cross(axis, n);
		const T sin_angle = linalg::length(u);
		const T d = -plane.offset() / length - linalg::dot(n, circle.center().cartesian().coordinates());
		if (!std::isfinite(d))
			return std::unexpected(NumericError::out_of_range);
		const T r = circle.radius();
		const T eps = 64 * std::numeric_limits<T>::epsilon();
		if (sin_angle <= eps)
			return Cut{std::abs(d) <= eps * r ? IntersectionKind::coincident : IntersectionKind::imaginary};
		const auto h = d / sin_angle;
		if (std::abs(h) - r > eps * r)
			return Cut{IntersectionKind::imaginary};
		const auto direction = u / sin_angle;
		const auto center =
			circle.center().cartesian() + geometry::Displacement<T, F>{linalg::cross(direction, axis) * h};
		if (r - std::abs(h) <= eps * r)
		{
			auto p = Point<T, F>::make(center);
			if (!p)
				return std::unexpected(p.error());
			return Cut{IntersectionKind::tangent, *p};
		}
		const geometry::Displacement<T, F> delta{direction * (r * std::sqrt((1 - h / r) * (1 + h / r)))};
		auto a = Point<T, F>::make(center - delta), b = Point<T, F>::make(center + delta);
		if (!a || !b)
			return std::unexpected(NumericError::out_of_range);
		return Cut{IntersectionKind::real, PointPair<T, F>{*a, *b}};
	}
} // namespace almond::math::ga::cga3
