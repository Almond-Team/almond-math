#pragma once

#include <algorithm>
#include <cmath>
#include <expected>
#include <limits>
#include <optional>

#include "almond/math/geometry/affine.hpp"

namespace almond::math::geometry
{
	template <detail::SupportedCoefficient T = float, typename Frame = void>
	class Aabb
	{
	public:
		constexpr Aabb() noexcept = default;

		[[nodiscard]] static auto make(Point<T, Frame> minimum, Point<T, Frame> maximum) noexcept
			-> std::expected<Aabb, NumericError>
		{
			if (!detail::finite(minimum.coordinates()) || !detail::finite(maximum.coordinates()))
			{
				return std::unexpected(NumericError::non_finite);
			}
			for (std::size_t axis = 0; axis < 3; ++axis)
			{
				if (minimum.coordinates().at({axis}) > maximum.coordinates().at({axis}))
				{
					return std::unexpected(NumericError::invalid_argument);
				}
			}
			return Aabb{minimum, maximum};
		}

		[[nodiscard]] constexpr auto empty() const noexcept -> bool
		{
			return empty_;
		}

		[[nodiscard]] constexpr auto minimum() const noexcept -> Point<T, Frame>
		{
			return minimum_;
		}

		[[nodiscard]] constexpr auto maximum() const noexcept -> Point<T, Frame>
		{
			return maximum_;
		}

		[[nodiscard]] friend constexpr auto unite(const Aabb& a, const Aabb& b) noexcept -> Aabb
		{
			if (a.empty() || b.empty())
			{
				return a.empty() ? b : a;
			}
			const auto low = detail::transform_coefficients(
				[](T lhs, T rhs)
				{
					return std::min(lhs, rhs);
				},
				a.minimum_.coordinates(), b.minimum_.coordinates());
			const auto high = detail::transform_coefficients(
				[](T lhs, T rhs)
				{
					return std::max(lhs, rhs);
				},
				a.maximum_.coordinates(), b.maximum_.coordinates());
			return Aabb{Point<T, Frame>{low}, Point<T, Frame>{high}};
		}

	private:
		constexpr Aabb(Point<T, Frame> minimum, Point<T, Frame> maximum) noexcept
			: minimum_{minimum}, maximum_{maximum}, empty_{false}
		{}

		Point<T, Frame> minimum_;
		Point<T, Frame> maximum_;
		bool empty_ = true;
	};

	template <detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] constexpr auto contains(const Aabb<T, Frame>& box, Point<T, Frame> point) noexcept -> bool
	{
		if (box.empty())
		{
			return false;
		}
		const auto minimum = box.minimum();
		const auto maximum = box.maximum();
		for (std::size_t axis = 0; axis < 3; ++axis)
		{
			const auto value = point.coordinates().at({axis});
			if (!(value >= minimum.coordinates().at({axis}) && value <= maximum.coordinates().at({axis})))
			{
				return false;
			}
		}
		return true;
	}

	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto transform_bounds(const Affine<T, From, To>& map, const Aabb<T, From>& box) noexcept
		-> std::expected<Aabb<T, To>, NumericError>
	{
		if (!detail::finite(map.linear) || !detail::finite(map.translation.coordinates()))
		{
			return std::unexpected(NumericError::non_finite);
		}
		if (box.empty())
		{
			return Aabb<T, To>{};
		}
		const auto minimum = box.minimum();
		const auto maximum = box.maximum();
		linalg::Vec3<T, To> output_min;
		linalg::Vec3<T, To> output_max;
		constexpr auto infinity = std::numeric_limits<T>::infinity();
		for (std::size_t row = 0; row < 3; ++row)
		{
			T low{};
			T high{};
			for (std::size_t column = 0; column < 3; ++column)
			{
				const auto coefficient = map.linear(row, column);
				const auto a = minimum.coordinates().at({column});
				const auto b = maximum.coordinates().at({column});
				if (coefficient == T{})
				{
					continue;
				}
				const auto lo_product = coefficient * (coefficient < T{} ? b : a);
				const auto hi_product = coefficient * (coefficient < T{} ? a : b);
				low = std::nextafter(low + std::nextafter(lo_product, -infinity), -infinity);
				high = std::nextafter(high + std::nextafter(hi_product, infinity), infinity);
			}
			const auto translation = map.translation.coordinates().at({row});
			if (translation != T{})
			{
				low = std::nextafter(low + translation, -infinity);
				high = std::nextafter(high + translation, infinity);
			}
			if (!std::isfinite(low) || !std::isfinite(high))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			output_min.at({row}) = low;
			output_max.at({row}) = high;
		}
		return Aabb<T, To>::make(Point<T, To>{output_min}, Point<T, To>{output_max});
	}

	template <detail::SupportedCoefficient T>
	struct RayInterval
	{
		T begin;
		T end;
	};

	template <detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto intersect(const Ray<T, Frame>& ray, const Aabb<T, Frame>& box) noexcept
		-> std::expected<std::optional<RayInterval<T>>, NumericError>
	{
		if (box.empty())
		{
			return std::nullopt;
		}
		const auto minimum = box.minimum();
		const auto maximum = box.maximum();
		const auto origin = ray.origin();
		const auto direction = ray.axis().direction();
		double entry{};
		auto exit = std::numeric_limits<double>::infinity();
		for (std::size_t axis = 0; axis < 3; ++axis)
		{
			const auto point = static_cast<double>(origin.coordinates().at({axis}));
			const auto slope = static_cast<double>(direction.coordinates().at({axis}));
			const auto low = static_cast<double>(minimum.coordinates().at({axis}));
			const auto high = static_cast<double>(maximum.coordinates().at({axis}));
			if (slope == 0.0)
			{
				if (point < low || point > high)
				{
					return std::nullopt;
				}
				continue;
			}
			const auto a = (low - point) / slope;
			const auto b = (high - point) / slope;
			entry = std::max(entry, std::min(a, b));
			exit = std::min(exit, std::max(a, b));
			if (entry > exit)
			{
				return std::nullopt;
			}
		}
		if (!std::isfinite(exit) || exit > static_cast<double>(std::numeric_limits<T>::max()))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return RayInterval<T>{static_cast<T>(entry), static_cast<T>(exit)};
	}
} // namespace almond::math::geometry
