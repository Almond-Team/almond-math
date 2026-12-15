#pragma once

#include <algorithm>
#include <cmath>
#include <expected>
#include <limits>
#include <span>

#include "almond/math/ga/cga3/point.hpp"

namespace almond::math::ga::cga3
{
	namespace conformal_detail
	{
		template <typename T, typename Frame>
		[[nodiscard]] constexpr auto wide(const linalg::Vec3<T, Frame>& value) noexcept -> linalg::Vec3<double, Frame>
		{
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			return linalg::make_vec<double, Frame>(static_cast<double>(value[0]), static_cast<double>(value[1]),
			                                       static_cast<double>(value[2]));
		}

		template <typename T, typename Frame>
		[[nodiscard]] auto narrow(const linalg::Vec3<double, Frame>& value) noexcept
			-> std::expected<linalg::Vec3<T, Frame>, NumericError>
		{
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			return coordinates<T, Frame>(value[0], value[1], value[2]);
		}

		template <typename Frame>
		[[nodiscard]] auto divide(linalg::Vec3<double, Frame> value, double divisor) noexcept
			-> linalg::Vec3<double, Frame>
		{
			auto values = std::span{value.coefficients().data(), linalg::Vec3<double, Frame>::shape_type::size};
			for (auto& coefficient : values)
			{
				coefficient /= divisor;
			}
			return value;
		}
	} // namespace conformal_detail

	template <almond::math::detail::SupportedCoefficient T = float, typename Frame = void>
	class Sphere
	{
	public:
		[[nodiscard]] static auto make(Point<T, Frame> center, T radius) noexcept -> std::expected<Sphere, NumericError>
		{
			if (!std::isfinite(radius))
			{
				return std::unexpected(NumericError::non_finite);
			}
			if (radius <= T{})
			{
				return std::unexpected(NumericError::degenerate);
			}
			return Sphere{center, radius};
		}

		[[nodiscard]] constexpr auto center() const noexcept -> Point<T, Frame>
		{
			return center_;
		}
		[[nodiscard]] constexpr auto radius() const noexcept -> T
		{
			return radius_;
		}

	private:
		constexpr Sphere(Point<T, Frame> center, T radius) noexcept : center_{center}, radius_{radius} {}
		Point<T, Frame> center_;
		T radius_;
	};

	template <almond::math::detail::SupportedCoefficient T = float, typename Frame = void>
	class Circle
	{
	public:
		[[nodiscard]] static auto make(Point<T, Frame> center, geometry::Normal<T, Frame> normal, T radius) noexcept
			-> std::expected<Circle, NumericError>
		{
			const auto sphere = Sphere<T, Frame>::make(center, radius);
			if (!sphere)
			{
				return std::unexpected(sphere.error());
			}
			const auto unit = linalg::try_normalize(normal.coordinates());
			if (!unit)
			{
				return std::unexpected(unit.error());
			}
			return Circle{*sphere, geometry::Normal<T, Frame>{*unit}};
		}

		[[nodiscard]] static auto through(Point<T, Frame> first, Point<T, Frame> second, Point<T, Frame> third) noexcept
			-> std::expected<Circle, NumericError>
		{
			using namespace conformal_detail;
			using linalg::cross;
			using linalg::dot;
			const auto origin = wide(first.cartesian().coordinates());
			const auto second_delta = wide(second.cartesian().coordinates()) - origin;
			const auto third_delta = wide(third.cartesian().coordinates()) - origin;
			const auto width = std::max(linalg::length(second_delta), linalg::length(third_delta));
			if (!std::isfinite(width))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			if (width == 0.0)
			{
				return std::unexpected(NumericError::degenerate);
			}
			const auto u = divide(second_delta, width);
			const auto v = divide(third_delta, width);
			const auto axis = cross(u, v);
			const auto area = linalg::length(axis);
			constexpr auto tolerance = static_cast<double>(T{32} * std::numeric_limits<T>::epsilon());
			if (area <= tolerance * linalg::length(u) * linalg::length(v))
			{
				return std::unexpected(NumericError::degenerate);
			}
			const auto unit = divide(axis, area);
			const auto offset = divide(scale(cross(v, unit), dot(u, u)) + scale(cross(unit, u), dot(v, v)), 2.0 * area);
			const auto radius = width * linalg::length(offset);
			const auto center = narrow<T>(origin + scale(offset, width));
			const auto normal = narrow<T>(unit);
			if (!center || !normal || !representable<T>(radius))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			const auto point = Point<T, Frame>::make(geometry::Point<T, Frame>{*center});
			return point.and_then(
				[&](auto value)
				{
					return make(value, geometry::Normal<T, Frame>{*normal}, static_cast<T>(radius));
				});
		}

		[[nodiscard]] constexpr auto center() const noexcept -> Point<T, Frame>
		{
			return sphere_.center();
		}
		[[nodiscard]] constexpr auto radius() const noexcept -> T
		{
			return sphere_.radius();
		}
		[[nodiscard]] constexpr auto normal() const noexcept -> geometry::Normal<T, Frame>
		{
			return normal_;
		}

	private:
		constexpr Circle(Sphere<T, Frame> sphere, geometry::Normal<T, Frame> normal) noexcept
			: sphere_{sphere}, normal_{normal}
		{}
		Sphere<T, Frame> sphere_;
		geometry::Normal<T, Frame> normal_;
	};

	template <almond::math::detail::SupportedCoefficient T = float, typename Frame = void>
	class TangentAt
	{
	public:
		[[nodiscard]] static auto make(Point<T, Frame> contact, geometry::Displacement<T, Frame> tangent) noexcept
			-> std::expected<TangentAt, NumericError>
		{
			const auto valid = linalg::try_normalize(tangent.coordinates());
			if (!valid)
			{
				return std::unexpected(valid.error());
			}
			return TangentAt{contact, tangent};
		}
		[[nodiscard]] constexpr auto contact() const noexcept -> Point<T, Frame>
		{
			return contact_;
		}
		[[nodiscard]] constexpr auto tangent() const noexcept -> geometry::Displacement<T, Frame>
		{
			return tangent_;
		}

	private:
		constexpr TangentAt(Point<T, Frame> contact, geometry::Displacement<T, Frame> tangent) noexcept
			: contact_{contact}, tangent_{tangent}
		{}
		Point<T, Frame> contact_;
		geometry::Displacement<T, Frame> tangent_;
	};

	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto tangent_at(const Circle<T, Frame>& circle, const Point<T, Frame>& point) noexcept
		-> std::expected<TangentAt<T, Frame>, NumericError>
	{
		using namespace conformal_detail;
		const auto normal = wide(circle.normal().coordinates());
		const auto radial =
			divide(wide(point.cartesian().coordinates()) - wide(circle.center().cartesian().coordinates()),
			       static_cast<double>(circle.radius()));
		constexpr auto tolerance = static_cast<double>(T{64} * std::numeric_limits<T>::epsilon());
		if (!(std::abs(linalg::dot(normal, radial)) <= tolerance) ||
		    !(std::abs(linalg::length(radial) - 1.0) <= tolerance))
		{
			return std::unexpected(NumericError::invalid_argument);
		}
		return narrow<T>(linalg::cross(normal, radial))
		    .and_then(
				[&](auto tangent)
				{
					return TangentAt<T, Frame>::make(point, geometry::Displacement<T, Frame>{tangent});
				});
	}
} // namespace almond::math::ga::cga3
