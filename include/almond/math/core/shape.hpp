#pragma once

#include <array>
#include <cstddef>
#include <limits>

namespace almond::math
{
	namespace detail
	{
		template <std::size_t Rank>
		[[nodiscard]] consteval auto valid_shape_extents(const std::array<std::size_t, Rank>& extents) noexcept -> bool
		{
			std::size_t count = 1;
			for (const auto extent : extents)
			{
				if (extent == 0 || count > std::numeric_limits<std::size_t>::max() / extent)
				{
					return false;
				}
				count *= extent;
			}
			return true;
		}
	} // namespace detail

	template <std::size_t Rank>
	using Index = std::array<std::size_t, Rank>;

	/// Static coefficient extents. A scalar has one coefficient and no axes.
	template <std::size_t... Extents>
	requires(detail::valid_shape_extents(std::array<std::size_t, sizeof...(Extents)>{Extents...}))
	struct Shape
	{
		static constexpr std::size_t rank = sizeof...(Extents);
		static constexpr std::size_t size = (std::size_t{1} * ... * Extents);
		static constexpr std::array<std::size_t, rank> extents{Extents...};
	};

	namespace detail
	{
		template <typename>
		inline constexpr bool is_shape = false;

		template <std::size_t... Extents>
		inline constexpr bool is_shape<Shape<Extents...>> = true;
	} // namespace detail
} // namespace almond::math
