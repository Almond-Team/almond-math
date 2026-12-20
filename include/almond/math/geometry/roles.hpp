#pragma once

#include <expected>

#include "almond/math/linalg/vector_ops.hpp"

namespace almond::math::geometry
{
	namespace frame
	{
		struct Object {};
		struct World {};
		struct View {};
	} // namespace frame

	enum class SpatialRole
	{
		point,
		displacement,
		direction,
		normal,
		velocity,
	};

	/// Coordinates of a value with a specific geometric role and frame.
	template <detail::SupportedCoefficient T, typename Frame, SpatialRole Role, std::size_t N = 3>
	class SpatialValue
	{
	public:
		using coefficient_type = T;
		using frame_type = Frame;
		static constexpr std::size_t dimension = N;
		static constexpr SpatialRole role = Role;

		constexpr SpatialValue() noexcept = default;
		explicit constexpr SpatialValue(linalg::Vec<T, N, Frame> coordinates) noexcept : coordinates_{coordinates} {}

		[[nodiscard]] constexpr auto coordinates() const& noexcept -> const linalg::Vec<T, N, Frame>&
		{
			return coordinates_;
		}

		[[nodiscard]] constexpr auto coordinates() const&& noexcept -> linalg::Vec<T, N, Frame>
		{
			return coordinates_;
		}

	private:
		linalg::Vec<T, N, Frame> coordinates_;
	};

	template <detail::SupportedCoefficient T = float, typename Frame = void, std::size_t N = 3>
	using Point = SpatialValue<T, Frame, SpatialRole::point, N>;
	template <detail::SupportedCoefficient T = float, typename Frame = void, std::size_t N = 3>
	using Displacement = SpatialValue<T, Frame, SpatialRole::displacement, N>;
	template <detail::SupportedCoefficient T = float, typename Frame = void, std::size_t N = 3>
	using Direction = SpatialValue<T, Frame, SpatialRole::direction, N>;
	template <detail::SupportedCoefficient T = float, typename Frame = void, std::size_t N = 3>
	using Normal = SpatialValue<T, Frame, SpatialRole::normal, N>;
	template <detail::SupportedCoefficient T = float, typename Frame = void, std::size_t N = 3>
	using Velocity = SpatialValue<T, Frame, SpatialRole::velocity, N>;

	template <detail::SupportedCoefficient T, typename Frame, std::size_t N>
	[[nodiscard]] constexpr auto operator-(Point<T, Frame, N> end, Point<T, Frame, N> start) noexcept
		-> Displacement<T, Frame, N>
	{
		return Displacement<T, Frame, N>{end.coordinates() - start.coordinates()};
	}

	template <detail::SupportedCoefficient T, typename Frame, std::size_t N>
	[[nodiscard]] constexpr auto operator+(Point<T, Frame, N> point, Displacement<T, Frame, N> delta) noexcept
		-> Point<T, Frame, N>
	{
		return Point<T, Frame, N>{point.coordinates() + delta.coordinates()};
	}

	template <detail::SupportedCoefficient T, typename Frame, std::size_t N>
	[[nodiscard]] constexpr auto operator+(Displacement<T, Frame, N> delta, Point<T, Frame, N> point) noexcept
		-> Point<T, Frame, N>
	{
		return point + delta;
	}

	template <detail::SupportedCoefficient T, typename Frame, std::size_t N>
	[[nodiscard]] constexpr auto operator-(Point<T, Frame, N> point, Displacement<T, Frame, N> delta) noexcept
		-> Point<T, Frame, N>
	{
		return Point<T, Frame, N>{point.coordinates() - delta.coordinates()};
	}

	template <detail::SupportedCoefficient T, typename Frame, std::size_t N>
	[[nodiscard]] constexpr auto pair(Normal<T, Frame, N> normal, Displacement<T, Frame, N> delta) noexcept -> T
	{
		return linalg::dot(normal.coordinates(), delta.coordinates());
	}

	template <detail::SupportedCoefficient T = float, typename Frame = void, std::size_t N = 3>
	class UnitDirection
	{
	public:
		[[nodiscard]] static auto make(Direction<T, Frame, N> direction) noexcept
			-> std::expected<UnitDirection, NumericError>
		{
			const auto normalized = linalg::try_normalize(direction.coordinates());
			if (!normalized)
			{
				return std::unexpected(normalized.error());
			}
			return UnitDirection{Direction<T, Frame, N>{*normalized}};
		}

		[[nodiscard]] constexpr auto direction() const noexcept -> Direction<T, Frame, N>
		{
			return direction_;
		}

	private:
		explicit constexpr UnitDirection(Direction<T, Frame, N> direction) noexcept : direction_{direction} {}

		Direction<T, Frame, N> direction_;
	};
} // namespace almond::math::geometry
