#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <expected>
#include <type_traits>
#include <variant>

#include "almond/math/geometry/roles.hpp"
#include "almond/math/storage/strided_span.hpp"

namespace almond::math::geometry
{
	/// Borrows AoS values or N coordinate channels. It inherits the lifetime of those buffers.
	template <typename T, typename Frame = void, SpatialRole Role = SpatialRole::point, std::size_t N = 3>
	requires detail::SupportedCoefficient<std::remove_const_t<T>>
	class SpatialSetView
	{
	public:
		using coefficient_type = std::remove_const_t<T>;
		using value_type = SpatialValue<coefficient_type, Frame, Role, N>;
		using AoS = StridedSpan<std::conditional_t<std::is_const_v<T>, const value_type, value_type>>;
		using SoA = std::array<StridedSpan<T>, N>;

		[[nodiscard]] static constexpr auto from_aos(AoS points) noexcept -> SpatialSetView
		{
			return SpatialSetView{points, points.size()};
		}

		[[nodiscard]] static constexpr auto from_soa(SoA channels) noexcept -> std::expected<SpatialSetView, ViewError>
		{
			const auto size = channels.front().size();
			if (!std::ranges::all_of(channels,
			                         [&](const auto& c)
			                         {
										 return c.size() == size;
									 }))
			{
				return std::unexpected(ViewError::mismatched_extents);
			}
			return SpatialSetView{channels, size};
		}

		[[nodiscard]] constexpr auto size() const noexcept -> std::size_t
		{
			return size_;
		}
		[[nodiscard]] constexpr auto aos() const noexcept -> const AoS*
		{
			return std::get_if<AoS>(&storage_);
		}
		[[nodiscard]] constexpr auto soa() const noexcept -> const SoA*
		{
			return std::get_if<SoA>(&storage_);
		}

		/// index must be less than size().
		[[nodiscard]] constexpr auto read(std::size_t index) const noexcept -> value_type
		{
			// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			if (const auto* points = aos())
			{
				return (*points)[index];
			}
			const auto& channels = *soa();
			linalg::Vec<coefficient_type, N, Frame> point;
			for (std::size_t i = 0; i < N; ++i)
				point.at({i}) = channels.at(i)[index];
			return value_type{point};
			// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		}

		/// index must be less than size(). Mutable channels of one element must be distinct.
		constexpr void write(std::size_t index, value_type point) const noexcept
		requires(!std::is_const_v<T>)
		{
			// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			if (const auto* points = aos())
			{
				(*points)[index] = point;
			}
			else
			{
				const auto& coords = point.coordinates();
				const auto& channels = *soa();
				for (std::size_t i = 0; i < N; ++i)
					channels.at(i)[index] = coords.at({i});
			}
			// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		}

	private:
		constexpr SpatialSetView(std::variant<AoS, SoA> storage, std::size_t size) noexcept
			: storage_{storage}, size_{size}
		{}

		std::variant<AoS, SoA> storage_;
		std::size_t size_;
	};

	template <typename T, typename Frame = void>
	using PointSetView = SpatialSetView<T, Frame, SpatialRole::point>;
} // namespace almond::math::geometry
