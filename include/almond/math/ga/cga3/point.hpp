#pragma once

#include <algorithm>
#include <cmath>
#include <expected>
#include <limits>

#include "almond/math/ga/sparse.hpp"
#include "almond/math/geometry/roles.hpp"

namespace almond::math::ga::cga3
{
	template <almond::math::detail::SupportedCoefficient T = float, typename Frame = void>
	using ConformalVector = SparseMV<Cga3<Frame>, T, 1, 2, 4, 8, 16>;

	template <almond::math::detail::SupportedCoefficient T = float, typename Frame = void>
	[[nodiscard]] constexpr auto n_origin() noexcept -> ConformalVector<T, Frame>
	{
		return ConformalVector<T, Frame>{{T{}, T{}, T{}, -T{1} / T{2}, T{1} / T{2}}};
	}

	template <almond::math::detail::SupportedCoefficient T = float, typename Frame = void>
	[[nodiscard]] constexpr auto n_infinity() noexcept -> ConformalVector<T, Frame>
	{
		return ConformalVector<T, Frame>{{T{}, T{}, T{}, T{1}, T{1}}};
	}

	namespace conformal_detail
	{
		template <typename T>
		[[nodiscard]] auto representable(double value) noexcept -> bool
		{
			return std::isfinite(value) && std::abs(value) <= static_cast<double>(std::numeric_limits<T>::max());
		}

		template <typename T, typename Frame>
		[[nodiscard]] auto coordinates(double x, double y, double z) noexcept
			-> std::expected<linalg::Vec3<T, Frame>, NumericError>
		{
			if (!representable<T>(x) || !representable<T>(y) || !representable<T>(z))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			return linalg::make_vec<T, Frame>(static_cast<T>(x), static_cast<T>(y), static_cast<T>(z));
		}
	} // namespace conformal_detail

	/// Stores a normalized finite point in Cartesian form, keeping its weight implicit.
	template <almond::math::detail::SupportedCoefficient T = float, typename Frame = void>
	class Point
	{
	public:
		[[nodiscard]] static auto make(geometry::Point<T, Frame> point) noexcept -> std::expected<Point, NumericError>
		{
			if (!almond::math::detail::finite(point.coordinates()))
			{
				return std::unexpected(NumericError::non_finite);
			}
			return Point{point};
		}

		[[nodiscard]] constexpr auto cartesian() const noexcept -> geometry::Point<T, Frame>
		{
			return point_;
		}

	private:
		explicit constexpr Point(geometry::Point<T, Frame> point) noexcept : point_{point} {}
		geometry::Point<T, Frame> point_;
	};

	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto up(const Point<T, Frame>& point) noexcept
		-> std::expected<ConformalVector<T, Frame>, NumericError>
	{
		const auto coordinates = point.cartesian().coordinates();
		// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		const auto x = static_cast<double>(coordinates[0]);
		const auto y = static_cast<double>(coordinates[1]);
		const auto z = static_cast<double>(coordinates[2]);
		const auto square_half = (0.5 * x * x) + (0.5 * y * y) + (0.5 * z * z);
		if (!conformal_detail::representable<T>(square_half + 0.5))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		const auto plus = static_cast<T>(square_half - 0.5);
		const auto minus = static_cast<T>(square_half + 0.5);
		constexpr auto weight_tolerance = T{8} * std::numeric_limits<T>::epsilon();
		if (std::abs((minus - plus) - T{1}) > weight_tolerance)
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return ConformalVector<T, Frame>{{coordinates[0], coordinates[1], coordinates[2], plus, minus}};
		// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
	}

	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto try_down(const ConformalVector<T, Frame>& value) noexcept
		-> std::expected<Point<T, Frame>, NumericError>
	{
		const auto& coefficients = value.coefficients();
		if (!std::ranges::all_of(coefficients,
		                         [](T coefficient)
		                         {
									 return std::isfinite(coefficient);
								 }))
		{
			return std::unexpected(NumericError::non_finite);
		}
		const auto maximum = std::abs(std::ranges::max(coefficients, {},
		                                               [](T coefficient)
		                                               {
														   return std::abs(coefficient);
													   }));
		if (maximum == T{})
		{
			return std::unexpected(NumericError::degenerate);
		}
		const auto raw_x = static_cast<double>(value.coefficient(1));
		const auto raw_y = static_cast<double>(value.coefficient(2));
		const auto raw_z = static_cast<double>(value.coefficient(4));
		const auto plus = static_cast<double>(value.coefficient(8));
		const auto minus = static_cast<double>(value.coefficient(16));
		if (plus == minus)
		{
			return std::unexpected(raw_x == 0.0 && raw_y == 0.0 && raw_z == 0.0 ? NumericError::at_infinity :
			                                                                      NumericError::invalid_argument);
		}
		const auto divisor = static_cast<double>(maximum);
		const auto x = raw_x / divisor;
		const auto y = raw_y / divisor;
		const auto z = raw_z / divisor;
		const auto p = plus / divisor;
		const auto m = minus / divisor;
		const auto residual = (x * x) + (y * y) + (z * z) + ((p - m) * (p + m));
		constexpr auto null_tolerance = T{64} * std::numeric_limits<T>::epsilon();
		if (std::abs(residual) > static_cast<double>(null_tolerance))
		{
			return std::unexpected(NumericError::invalid_argument);
		}
		const auto full_weight = minus - plus;
		const auto result =
			std::isfinite(full_weight) ?
				conformal_detail::coordinates<T, Frame>(raw_x / full_weight, raw_y / full_weight, raw_z / full_weight) :
				conformal_detail::coordinates<T, Frame>(x / (m - p), y / (m - p), z / (m - p));
		return result.and_then(
			[](auto coords)
			{
				return Point<T, Frame>::make(geometry::Point<T, Frame>{coords});
			});
	}
} // namespace almond::math::ga::cga3
