#pragma once

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>

#include "almond/math/core/coefficient_traits.hpp"
#include "almond/math/core/shape.hpp"

namespace almond::math
{
	namespace layout
	{
		/// Contiguous storage with axis zero varying fastest.
		struct packed {};
	} // namespace layout

	/// Owns a zero-initialized buffer. Indices are zero-based and must be within the shape's extents.
	template <detail::StorageCoefficient T, typename ShapeType, typename Layout = layout::packed>
	requires(detail::is_shape<ShapeType> && std::same_as<Layout, layout::packed>)
	class Coefficients
	{
	public:
		[[nodiscard]] constexpr auto operator[](this auto&& self, std::size_t index) noexcept -> decltype(auto)
		requires(ShapeType::rank == 1)
		{
			return self.packed_at(index);
		}

		[[nodiscard]] constexpr auto operator()(this auto&& self, std::size_t row, std::size_t column) noexcept
			-> decltype(auto)
		requires(ShapeType::rank == 2)
		{
			return self.at(Index<2>{row, column});
		}

		/// Access a logical index. Each coordinate must be within its extent.
		[[nodiscard]] constexpr auto at(this auto&& self, const Index<ShapeType::rank>& index) noexcept
			-> decltype(auto)
		{
			std::size_t offset = 0;
			for (auto axis = ShapeType::rank; axis != 0; --axis)
			{
				const auto extent = ShapeType::extents.at(axis - 1);
				const auto coordinate = index.at(axis - 1);
				assert(coordinate < extent);
				offset = (offset * extent) + coordinate;
			}
			return self.packed_at(offset);
		}

		/// Points to ShapeType::size values in storage order for the lifetime of this object.
		[[nodiscard]] constexpr auto data(this auto&& self) noexcept
		{
			return self.values_.data();
		}

	private:
		[[nodiscard]] constexpr auto packed_at(this auto& self, std::size_t index) noexcept -> decltype(auto)
		{
			assert(index < ShapeType::size);
			// This access implements the documented index precondition.
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-constant-array-index,cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			return self.values_[index];
		}

		std::array<T, ShapeType::size> values_{};
	};
} // namespace almond::math
