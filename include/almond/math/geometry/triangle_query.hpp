#pragma once

#include "almond/math/geometry/detail/determinant.hpp"
#include "almond/math/geometry/detail/orientation.hpp"
#include "almond/math/geometry/queries.hpp"

namespace almond::math::geometry
{
	enum class Orientation
	{
		negative = -1,
		zero = 0,
		positive = 1,
	};

	namespace predicate_detail
	{
		template <std::size_t D = 3, typename A, typename B>
		[[nodiscard]] auto difference(const A& first, const B& second) noexcept -> std::array<Difference, D>
		{
			std::array<Difference, D> values{};
			for (std::size_t i = 0; i < D; ++i)
			{
				values.at(i) = {original(first.at({i})), original(second.at({i}))};
			}
			return values;
		}
	} // namespace predicate_detail

	template <detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto orientation(Point<T, Frame> a, Point<T, Frame> b, Point<T, Frame> c, Point<T, Frame> d) noexcept
		-> std::expected<Orientation, NumericError>
	{
		if (!detail::finite(a.coordinates()) || !detail::finite(b.coordinates()) || !detail::finite(c.coordinates()) ||
		    !detail::finite(d.coordinates()))
		{
			return std::unexpected(NumericError::non_finite);
		}
		using namespace predicate_detail;
		const OrientationInput<3> matrix{difference(b.coordinates(), a.coordinates()),
		                                 difference(c.coordinates(), a.coordinates()),
		                                 difference(d.coordinates(), a.coordinates())};
		return static_cast<Orientation>(adaptive_sign(matrix).sign);
	}

	template <detail::SupportedCoefficient T, typename Tag>
	[[nodiscard]] auto orientation(const linalg::Vec2<T, Tag>& a, const linalg::Vec2<T, Tag>& b,
	                               const linalg::Vec2<T, Tag>& c) noexcept -> std::expected<Orientation, NumericError>
	{
		if (!detail::finite(a) || !detail::finite(b) || !detail::finite(c))
			return std::unexpected(NumericError::non_finite);
		using namespace predicate_detail;
		const OrientationInput<2> matrix{difference<2>(b, a), difference<2>(c, a)};
		return static_cast<Orientation>(adaptive_sign(matrix).sign);
	}

	enum class FaceCull
	{
		none,
		back,
		front,
	};
	enum class TriangleBoundary
	{
		closed,
		open,
	};
	enum class TriangleRelation
	{
		miss,
		coplanar,
		hit,
	};

	template <detail::SupportedCoefficient T, typename Frame>
	struct TriangleHit
	{
		Point<T, Frame> point;
		T distance;
		std::array<T, 3> barycentric;
	};

	template <detail::SupportedCoefficient T, typename Frame>
	struct TriangleIntersection
	{
		TriangleRelation relation;
		std::optional<TriangleHit<T, Frame>> hit;
	};

	template <detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto intersect(const Ray<T, Frame>& ray, const Triangle<T, Frame>& triangle,
	                             FaceCull cull = FaceCull::none,
	                             TriangleBoundary boundary = TriangleBoundary::closed) noexcept
		-> std::expected<TriangleIntersection<T, Frame>, NumericError>
	{
		using namespace predicate_detail;
		const auto vertices = triangle.vertices();
		const auto& a = std::get<0>(vertices).coordinates();
		const auto& b = std::get<1>(vertices).coordinates();
		const auto& c = std::get<2>(vertices).coordinates();
		const auto origin = ray.origin();
		const auto& o = origin.coordinates();
		const auto direction = ray.axis().direction();
		const auto heading = difference(direction.coordinates(), linalg::Vec3<T, Frame>{});
		const auto ab = difference(b, a);
		const auto ac = difference(c, a);
		const auto ao = difference(o, a);
		const auto determinant = triple(ab, heading, ac);
		const auto t = triple(ac, ao, ab);
		const auto facing = determinant.sign();
		using Result = TriangleIntersection<T, Frame>;
		constexpr Result miss{TriangleRelation::miss, std::nullopt};
		if (facing == 0)
		{
			return t.sign() == 0 ? Result{TriangleRelation::coplanar, std::nullopt} : miss;
		}
		if ((cull == FaceCull::back && facing < 0) || (cull == FaceCull::front && facing > 0) ||
		    (t.sign() != 0 && t.sign() != facing))
		{
			return miss;
		}
		const auto bo = difference(b, o);
		const auto co = difference(c, o);
		const std::array weights{triple(bo, heading, co), triple(ao, heading, co), triple(heading, ao, bo)};
		for (const auto weight : weights)
		{
			if (weight.sign() == 0 ? boundary == TriangleBoundary::open : weight.sign() != facing)
			{
				return miss;
			}
		}
		const auto distance = ratio(t, determinant);
		if (!std::isfinite(distance) || distance > static_cast<double>(std::numeric_limits<T>::max()))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		const auto point = ray.at(static_cast<T>(distance));
		if (!point)
		{
			return std::unexpected(point.error());
		}
		std::array<T, 3> coordinates{};
		for (std::size_t i = 0; i < coordinates.size(); ++i)
		{
			coordinates.at(i) = static_cast<T>(ratio(weights.at(i), determinant));
		}
		return Result{TriangleRelation::hit, TriangleHit<T, Frame>{*point, static_cast<T>(distance), coordinates}};
	}
} // namespace almond::math::geometry
