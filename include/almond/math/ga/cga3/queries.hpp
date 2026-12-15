#pragma once

#include <array>
#include <cmath>
#include <expected>
#include <numbers>
#include <optional>

#include "almond/math/ga/cga3/rounds.hpp"
#include "almond/math/geometry/primitives.hpp"
#include "almond/math/linalg/basis.hpp"

namespace almond::math::ga::cga3
{
	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	struct SphereLineHit
	{
		Point<T, Frame> point;
		T distance;
	};

	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	using SphereLineIntersection = std::array<std::optional<SphereLineHit<T, Frame>>, 2>;

	/// Intersects the supporting line. A tangency occupies only the first slot.
	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto intersect(const Sphere<T, Frame>& sphere, const geometry::Line<T, Frame>& line) noexcept
		-> std::expected<SphereLineIntersection<T, Frame>, NumericError>
	{
		const auto delta = conformal_detail::wide(sphere.center().cartesian().coordinates()) -
		                   conformal_detail::wide(line.origin().coordinates());
		if (!almond::math::detail::finite(delta))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		const auto direction = conformal_detail::wide(line.axis().direction().coordinates());
		const auto speed = linalg::length(direction);
		const auto radius = static_cast<double>(sphere.radius());
		const auto transverse = linalg::length(linalg::cross(delta, direction)) / speed;
		if (std::isnan(transverse))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		if (transverse > radius)
		{
			return SphereLineIntersection<T, Frame>{};
		}
		const auto middle = linalg::dot(delta, direction) / (speed * speed);
		const auto half_width =
			(std::sqrt(((radius - transverse) / radius) * (1.0 + transverse / radius)) * radius) / speed;
		const auto lower = middle - half_width;
		const auto higher = middle + half_width;
		if (!conformal_detail::representable<T>(lower) || !conformal_detail::representable<T>(higher) ||
		    (half_width != 0.0 && static_cast<T>(lower) == static_cast<T>(higher)))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		const auto make_hit = [&](T distance) -> std::expected<SphereLineHit<T, Frame>, NumericError>
		{
			return line.at(distance).and_then(
				[&](auto value)
				{
					return Point<T, Frame>::make(value).transform(
						[&](auto point)
						{
							return SphereLineHit<T, Frame>{point, distance};
						});
				});
		};
		const auto first = make_hit(static_cast<T>(lower));
		if (!first)
		{
			return std::unexpected(first.error());
		}
		if (half_width == 0.0)
		{
			return SphereLineIntersection<T, Frame>{*first, {}};
		}
		const auto second = make_hit(static_cast<T>(higher));
		if (!second)
		{
			return std::unexpected(second.error());
		}
		return SphereLineIntersection<T, Frame>{*first, *second};
	}

	/// Evaluates the circle with angles measured from the projected reference, in radians.
	/// The tangent is the derivative with respect to the angle.
	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto evaluate(const Circle<T, Frame>& circle, geometry::Direction<T, Frame> reference,
	                            T angle) noexcept -> std::expected<TangentAt<T, Frame>, NumericError>
	{
		if (!std::isfinite(angle))
		{
			return std::unexpected(NumericError::non_finite);
		}
		const auto unit = linalg::try_normalize(reference.coordinates());
		if (!unit)
		{
			return std::unexpected(unit.error());
		}
		const auto normal = circle.normal();
		const auto bitangent = linalg::try_normalize(linalg::cross(normal.coordinates(), *unit));
		if (!bitangent ||
		    linalg::length(linalg::cross(normal.coordinates(), *unit)) <= T{8} * std::numeric_limits<T>::epsilon())
		{
			return std::unexpected(NumericError::degenerate);
		}
		const auto tangent = linalg::cross(*bitangent, normal.coordinates());
		const auto s = std::sin(angle);
		const auto c = std::cos(angle);
		const auto radial = scale(scale(tangent, c) + scale(*bitangent, s), circle.radius());
		const auto derivative = scale(scale(*bitangent, c) - scale(tangent, s), circle.radius());
		const auto center = circle.center();
		const auto contact = center.cartesian() + geometry::Displacement<T, Frame>{radial};
		if (!almond::math::detail::finite(contact.coordinates()) || !almond::math::detail::finite(derivative))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return Point<T, Frame>::make(contact).and_then(
			[&](auto point)
			{
				return TangentAt<T, Frame>::make(point, geometry::Displacement<T, Frame>{derivative});
			});
	}
} // namespace almond::math::ga::cga3
