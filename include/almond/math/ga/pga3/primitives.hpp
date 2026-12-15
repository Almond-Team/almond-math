#pragma once

#include <algorithm>
#include <cmath>
#include <expected>
#include <limits>

#include "almond/math/ga/sparse.hpp"
#include "almond/math/geometry/primitives.hpp"

namespace almond::math::ga::pga3
{
	namespace projective_detail
	{
		[[nodiscard]] auto validate_blade(const auto& value) noexcept -> std::expected<void, NumericError>
		{
			if (!std::ranges::all_of(value.coefficients(),
			                         [](auto coefficient)
			                         {
										 return std::isfinite(coefficient);
									 }))
			{
				return std::unexpected(NumericError::non_finite);
			}
			if (std::ranges::none_of(value.coefficients(),
			                         [](auto coefficient)
			                         {
										 return coefficient != 0;
									 }))
			{
				return std::unexpected(NumericError::degenerate);
			}
			return {};
		}
	} // namespace projective_detail

	template <almond::math::detail::SupportedCoefficient T = float, typename Frame = void>
	class Point
	{
	public:
		using Coefficients = SparseMV<Pga3<Frame>, T, 7, 11, 13, 14>;

		/// The ordered embedding is w e123 - x e023 + y e013 - z e012.
		[[nodiscard]] static auto make(linalg::Vec3<T, Frame> numerator, T weight = T{1}) noexcept
			-> std::expected<Point, NumericError>
		{
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			return from_coefficients(Coefficients{{-numerator[2], numerator[1], -numerator[0], weight}});
		}

		[[nodiscard]] static auto from_coefficients(Coefficients value) noexcept -> std::expected<Point, NumericError>
		{
			return projective_detail::validate_blade(value).transform(
				[value]
				{
					return Point{value};
				});
		}

		[[nodiscard]] constexpr auto coefficients() const& noexcept -> const Coefficients&
		{
			return value_;
		}
		[[nodiscard]] constexpr auto weight() const noexcept -> T
		{
			return value_.coefficient(14);
		}
		[[nodiscard]] constexpr auto ideal() const noexcept -> bool
		{
			return weight() == T{};
		}
		[[nodiscard]] constexpr auto numerator() const noexcept -> linalg::Vec3<T, Frame>
		{
			return linalg::make_vec<T, Frame>(-value_.coefficient(13), value_.coefficient(11), -value_.coefficient(7));
		}

		[[nodiscard]] auto cartesian() const noexcept -> std::expected<geometry::Point<T, Frame>, NumericError>
		{
			if (ideal())
			{
				return std::unexpected(NumericError::at_infinity);
			}
			const auto coords = numerator();
			const auto divisor = weight();
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			const auto divided =
				linalg::make_vec<T, Frame>(coords[0] / divisor, coords[1] / divisor, coords[2] / divisor);
			if (!almond::math::detail::finite(divided))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			return geometry::Point<T, Frame>{divided};
		}

	private:
		explicit constexpr Point(Coefficients value) noexcept : value_{value} {}
		Coefficients value_;
	};

	template <almond::math::detail::SupportedCoefficient T = float, typename Frame = void>
	class Plane
	{
	public:
		using Coefficients = SparseMV<Pga3<Frame>, T, 1, 2, 4, 8>;

		[[nodiscard]] static auto make(geometry::Normal<T, Frame> normal, T offset) noexcept
			-> std::expected<Plane, NumericError>
		{
			const auto& coords = normal.coordinates();
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			return from_coefficients(Coefficients{{offset, coords[0], coords[1], coords[2]}});
		}

		[[nodiscard]] static auto from_coefficients(Coefficients value) noexcept -> std::expected<Plane, NumericError>
		{
			return projective_detail::validate_blade(value).transform(
				[value]
				{
					return Plane{value};
				});
		}

		[[nodiscard]] constexpr auto coefficients() const& noexcept -> const Coefficients&
		{
			return value_;
		}
		[[nodiscard]] constexpr auto offset() const noexcept -> T
		{
			return value_.coefficient(1);
		}
		[[nodiscard]] constexpr auto normal() const noexcept -> geometry::Normal<T, Frame>
		{
			return geometry::Normal<T, Frame>{
				linalg::make_vec<T, Frame>(value_.coefficient(2), value_.coefficient(4), value_.coefficient(8))};
		}

	private:
		explicit constexpr Plane(Coefficients value) noexcept : value_{value} {}
		Coefficients value_;
	};

	template <almond::math::detail::SupportedCoefficient T = float, typename Frame = void>
	class Line
	{
	public:
		using Coefficients = SparseMV<Pga3<Frame>, T, 3, 5, 6, 9, 10, 12>;

		[[nodiscard]] static auto from_coefficients(Coefficients value) noexcept -> std::expected<Line, NumericError>
		{
			const auto valid = projective_detail::validate_blade(value);
			if (!valid)
			{
				return std::unexpected(valid.error());
			}
			auto normalized = value;
			const auto divisor = std::abs(std::ranges::max(value.coefficients(), {},
			                                               [](T coefficient)
			                                               {
															   return std::abs(coefficient);
														   }));
			for (auto& coefficient : normalized.coefficients())
			{
				coefficient /= divisor;
			}
			constexpr auto tolerance = T{32} * std::numeric_limits<T>::epsilon();
			if (std::abs(wedge(normalized, normalized).coefficient(15)) > tolerance)
			{
				return std::unexpected(NumericError::degenerate);
			}
			return Line{value};
		}

		[[nodiscard]] constexpr auto coefficients() const& noexcept -> const Coefficients&
		{
			return value_;
		}
		[[nodiscard]] constexpr auto ideal() const noexcept -> bool
		{
			return value_.coefficient(6) == T{} && value_.coefficient(10) == T{} && value_.coefficient(12) == T{};
		}

	private:
		explicit constexpr Line(Coefficients value) noexcept : value_{value} {}
		Coefficients value_;
	};

	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] constexpr auto incidence(const Plane<T, Frame>& plane, const Point<T, Frame>& point) noexcept -> T
	{
		return wedge(plane.coefficients(), point.coefficients()).coefficient(15);
	}
} // namespace almond::math::ga::pga3
