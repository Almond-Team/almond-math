#pragma once

#include <array>
#include <cmath>
#include <expected>
#include <limits>

#include "almond/math/geometry/roles.hpp"

namespace almond::math::geometry
{
	namespace primitive_detail
	{
		template <typename T, typename Frame>
		[[nodiscard]] auto advance(Point<T, Frame> origin, UnitDirection<T, Frame> axis, T parameter) noexcept
			-> std::expected<Point<T, Frame>, NumericError>
		{
			if (!std::isfinite(parameter))
			{
				return std::unexpected(NumericError::non_finite);
			}
			const auto result = origin + Displacement<T, Frame>{scale(axis.direction().coordinates(), parameter)};
			if (!almond::math::detail::finite(result.coordinates()))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			return result;
		}
	} // namespace primitive_detail

	template <detail::SupportedCoefficient T = float, typename Frame = void>
	class Line
	{
	public:
		[[nodiscard]] static auto make(Point<T, Frame> origin, UnitDirection<T, Frame> axis) noexcept
			-> std::expected<Line, NumericError>
		{
			if (!detail::finite(origin.coordinates()))
			{
				return std::unexpected(NumericError::non_finite);
			}
			return Line{origin, axis};
		}

		[[nodiscard]] static auto through(Point<T, Frame> first, Point<T, Frame> second) noexcept
			-> std::expected<Line, NumericError>
		{
			if (!detail::finite(first.coordinates()) || !detail::finite(second.coordinates()))
			{
				return std::unexpected(NumericError::non_finite);
			}
			const auto axis = UnitDirection<T, Frame>::make(Direction<T, Frame>{(second - first).coordinates()});
			if (!axis)
			{
				return std::unexpected(axis.error() == NumericError::zero_length ? NumericError::degenerate :
				                                                                   NumericError::out_of_range);
			}
			return Line{first, *axis};
		}

		[[nodiscard]] auto at(T signed_distance) const noexcept -> std::expected<Point<T, Frame>, NumericError>
		{
			return primitive_detail::advance(origin_, axis_, signed_distance);
		}
		[[nodiscard]] constexpr auto origin() const noexcept -> Point<T, Frame>
		{
			return origin_;
		}
		[[nodiscard]] constexpr auto axis() const noexcept -> UnitDirection<T, Frame>
		{
			return axis_;
		}

	private:
		constexpr Line(Point<T, Frame> origin, UnitDirection<T, Frame> axis) noexcept : origin_{origin}, axis_{axis} {}
		Point<T, Frame> origin_;
		UnitDirection<T, Frame> axis_;
	};

	template <detail::SupportedCoefficient T = float, typename Frame = void>
	class Ray
	{
	public:
		[[nodiscard]] static auto make(Point<T, Frame> origin, UnitDirection<T, Frame> axis) noexcept
			-> std::expected<Ray, NumericError>
		{
			if (!detail::finite(origin.coordinates()))
			{
				return std::unexpected(NumericError::non_finite);
			}
			return Ray{origin, axis};
		}

		[[nodiscard]] auto at(T distance) const noexcept -> std::expected<Point<T, Frame>, NumericError>
		{
			if (distance < T{})
			{
				return std::unexpected(NumericError::invalid_argument);
			}
			return primitive_detail::advance(origin_, axis_, distance);
		}
		[[nodiscard]] constexpr auto origin() const noexcept -> Point<T, Frame>
		{
			return origin_;
		}
		[[nodiscard]] constexpr auto axis() const noexcept -> UnitDirection<T, Frame>
		{
			return axis_;
		}

	private:
		constexpr Ray(Point<T, Frame> origin, UnitDirection<T, Frame> axis) noexcept : origin_{origin}, axis_{axis} {}
		Point<T, Frame> origin_;
		UnitDirection<T, Frame> axis_;
	};

	template <detail::SupportedCoefficient T = float, typename Frame = void>
	class Segment
	{
	public:
		[[nodiscard]] static auto make(Point<T, Frame> first, Point<T, Frame> last) noexcept
			-> std::expected<Segment, NumericError>
		{
			if (!detail::finite(first.coordinates()) || !detail::finite(last.coordinates()))
			{
				return std::unexpected(NumericError::non_finite);
			}
			if (linalg::length((last - first).coordinates()) == T{})
			{
				return std::unexpected(NumericError::degenerate);
			}
			return Segment{first, last};
		}

		[[nodiscard]] auto at(T parameter) const noexcept -> std::expected<Point<T, Frame>, NumericError>
		{
			if (!std::isfinite(parameter))
			{
				return std::unexpected(NumericError::non_finite);
			}
			if (parameter < T{} || parameter > T{1})
			{
				return std::unexpected(NumericError::invalid_argument);
			}
			return Point<T, Frame>{linalg::mix(first_.coordinates(), last_.coordinates(), parameter)};
		}
		[[nodiscard]] constexpr auto first() const noexcept -> Point<T, Frame>
		{
			return first_;
		}
		[[nodiscard]] constexpr auto last() const noexcept -> Point<T, Frame>
		{
			return last_;
		}

	private:
		constexpr Segment(Point<T, Frame> first, Point<T, Frame> last) noexcept : first_{first}, last_{last} {}
		Point<T, Frame> first_;
		Point<T, Frame> last_;
	};

	/// The implicit equation is normal · position + offset = 0.
	template <detail::SupportedCoefficient T = float, typename Frame = void>
	class Plane
	{
	public:
		[[nodiscard]] static auto make(Normal<T, Frame> normal, T offset) noexcept -> std::expected<Plane, NumericError>
		{
			if (!detail::finite(normal.coordinates()) || !std::isfinite(offset))
			{
				return std::unexpected(NumericError::non_finite);
			}
			if (linalg::length(normal.coordinates()) == T{})
			{
				return std::unexpected(NumericError::degenerate);
			}
			return Plane{normal, offset};
		}

		[[nodiscard]] constexpr auto evaluate(Point<T, Frame> point) const noexcept -> T
		{
			return linalg::dot(normal_.coordinates(), point.coordinates()) + offset_;
		}
		[[nodiscard]] constexpr auto normal() const noexcept -> Normal<T, Frame>
		{
			return normal_;
		}
		[[nodiscard]] constexpr auto offset() const noexcept -> T
		{
			return offset_;
		}

	private:
		constexpr Plane(Normal<T, Frame> normal, T offset) noexcept : normal_{normal}, offset_{offset} {}
		Normal<T, Frame> normal_;
		T offset_;
	};

	template <detail::SupportedCoefficient T = float, typename Frame = void>
	class Triangle
	{
	public:
		[[nodiscard]] static auto make(Point<T, Frame> first, Point<T, Frame> second, Point<T, Frame> third) noexcept
			-> std::expected<Triangle, NumericError>
		{
			if (!detail::finite(first.coordinates()) || !detail::finite(second.coordinates()) ||
			    !detail::finite(third.coordinates()))
			{
				return std::unexpected(NumericError::non_finite);
			}
			const auto left = linalg::try_normalize((second - first).coordinates());
			const auto right = linalg::try_normalize((third - first).coordinates());
			if ((!left && left.error() == NumericError::non_finite) ||
			    (!right && right.error() == NumericError::non_finite))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			constexpr auto minimum_sine = T{8} * std::numeric_limits<T>::epsilon();
			if (!left || !right || linalg::length(linalg::cross(*left, *right)) <= minimum_sine)
			{
				return std::unexpected(NumericError::degenerate);
			}
			return Triangle{{first, second, third}};
		}

		[[nodiscard]] constexpr auto vertices() const noexcept -> std::array<Point<T, Frame>, 3>
		{
			return vertices_;
		}

	private:
		explicit constexpr Triangle(std::array<Point<T, Frame>, 3> vertices) noexcept : vertices_{vertices} {}
		std::array<Point<T, Frame>, 3> vertices_;
	};
} // namespace almond::math::geometry
