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
	template <detail::SupportedCoefficient T, typename Frame, SpatialRole Role>
	class SpatialValue
	{
	public:
		using coefficient_type = T;
		using frame_type = Frame;
		static constexpr SpatialRole role = Role;

		constexpr SpatialValue() noexcept = default;
		explicit constexpr SpatialValue(linalg::Vec3<T, Frame> coordinates) noexcept : coordinates_{coordinates} {}

		[[nodiscard]] constexpr auto coordinates() const& noexcept -> const linalg::Vec3<T, Frame>&
		{
			return coordinates_;
		}

		[[nodiscard]] constexpr auto coordinates() const&& noexcept -> linalg::Vec3<T, Frame>
		{
			return coordinates_;
		}

	private:
		linalg::Vec3<T, Frame> coordinates_;
	};

	template <detail::SupportedCoefficient T = float, typename Frame = void>
	using Point = SpatialValue<T, Frame, SpatialRole::point>;
	template <detail::SupportedCoefficient T = float, typename Frame = void>
	using Displacement = SpatialValue<T, Frame, SpatialRole::displacement>;
	template <detail::SupportedCoefficient T = float, typename Frame = void>
	using Direction = SpatialValue<T, Frame, SpatialRole::direction>;
	template <detail::SupportedCoefficient T = float, typename Frame = void>
	using Normal = SpatialValue<T, Frame, SpatialRole::normal>;
	template <detail::SupportedCoefficient T = float, typename Frame = void>
	using Velocity = SpatialValue<T, Frame, SpatialRole::velocity>;

	template <detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] constexpr auto operator-(Point<T, Frame> end, Point<T, Frame> start) noexcept
		-> Displacement<T, Frame>
	{
		return Displacement<T, Frame>{end.coordinates() - start.coordinates()};
	}

	template <detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] constexpr auto operator+(Point<T, Frame> point, Displacement<T, Frame> delta) noexcept
		-> Point<T, Frame>
	{
		return Point<T, Frame>{point.coordinates() + delta.coordinates()};
	}

	template <detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] constexpr auto operator+(Displacement<T, Frame> delta, Point<T, Frame> point) noexcept
		-> Point<T, Frame>
	{
		return point + delta;
	}

	template <detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] constexpr auto operator-(Point<T, Frame> point, Displacement<T, Frame> delta) noexcept
		-> Point<T, Frame>
	{
		return Point<T, Frame>{point.coordinates() - delta.coordinates()};
	}

	template <detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] constexpr auto pair(Normal<T, Frame> normal, Displacement<T, Frame> delta) noexcept -> T
	{
		return linalg::dot(normal.coordinates(), delta.coordinates());
	}

	template <detail::SupportedCoefficient T = float, typename Frame = void>
	class UnitDirection
	{
	public:
		[[nodiscard]] static auto make(Direction<T, Frame> direction) noexcept
			-> std::expected<UnitDirection, NumericError>
		{
			const auto normalized = linalg::try_normalize(direction.coordinates());
			if (!normalized)
			{
				return std::unexpected(normalized.error());
			}
			return UnitDirection{Direction<T, Frame>{*normalized}};
		}

		[[nodiscard]] constexpr auto direction() const noexcept -> Direction<T, Frame>
		{
			return direction_;
		}

	private:
		explicit constexpr UnitDirection(Direction<T, Frame> direction) noexcept : direction_{direction} {}

		Direction<T, Frame> direction_;
	};
} // namespace almond::math::geometry
