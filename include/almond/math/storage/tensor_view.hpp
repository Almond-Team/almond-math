#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <expected>
#include <limits>
#include <span>
#include <type_traits>

#include "almond/math/core/shape.hpp"
#include "almond/math/storage/view_error.hpp"

namespace almond::math
{
	namespace detail
	{
		template <std::size_t Rank, std::size_t... Axes>
		consteval auto permutation() -> bool
		{
			if constexpr (sizeof...(Axes) != Rank || ((Axes >= Rank) || ...))
				return false;
			std::array<bool, Rank> seen{};
			for (const auto axis : Index<sizeof...(Axes)>{Axes...})
			{
				if (seen.at(axis))
					return false;
				seen.at(axis) = true;
			}
			return true;
		}
	} // namespace detail

	/// Borrows a buffer with strides measured in elements and a stable caller-owned lifetime.
	template <typename T, std::size_t Rank>
	class TensorView
	{
	public:
		using element_type = T;

		template <std::size_t Extent>
		[[nodiscard]] static constexpr auto make(std::span<T, Extent> buffer, Index<Rank> extents,
		                                         Index<Rank> strides) noexcept -> std::expected<TensorView, ViewError>
		{
			if (std::ranges::find(strides, 0) != strides.end())
			{
				return std::unexpected(ViewError::invalid_stride);
			}
			if (std::ranges::find(extents, 0) != extents.end())
			{
				return TensorView{buffer, extents, strides};
			}
			if (buffer.empty())
			{
				return std::unexpected(ViewError::outside_buffer);
			}
			std::array<std::size_t, Rank> axes{};
			for (std::size_t axis = 0; axis < Rank; ++axis)
			{
				axes.at(axis) = axis;
			}
			std::ranges::sort(axes,
			                  [&](auto lhs, auto rhs)
			                  {
								  return strides.at(lhs) < strides.at(rhs);
							  });
			std::size_t covered = 0;
			for (const auto axis : axes)
			{
				const auto last = extents.at(axis) - 1;
				if (last == 0)
				{
					continue;
				}
				const auto stride = strides.at(axis);
				if (last > (buffer.size() - 1 - covered) / stride)
				{
					return std::unexpected(ViewError::outside_buffer);
				}
				if constexpr (!std::is_const_v<T>)
				{
					// Each slice along this axis must begin beyond the reach of faster axes.
					if (stride <= covered)
					{
						return std::unexpected(ViewError::overlapping_elements);
					}
				}
				covered += last * stride;
			}
			return TensorView{buffer, extents, strides};
		}

		/// Subsample an existing mapping. A subview inherits the parent's uniqueness guarantee.
		[[nodiscard]] constexpr auto slice(Index<Rank> start, Index<Rank> extents, Index<Rank> steps) const noexcept
			-> std::expected<TensorView, ViewError>
		{
			const auto empty = std::ranges::find(extents, 0) != extents.end();
			Index<Rank> strides{};
			std::size_t offset = 0;
			for (std::size_t axis = 0; axis < Rank; ++axis)
			{
				const auto step = steps.at(axis);
				const auto stride = strides_.at(axis);
				const auto begin = start.at(axis);
				const auto limit = extents_.at(axis);
				if (step == 0 || step > std::numeric_limits<std::size_t>::max() / stride)
				{
					return std::unexpected(ViewError::invalid_stride);
				}
				strides.at(axis) = step * stride;
				if (extents.at(axis) == 0)
				{
					if (begin > limit)
					{
						return std::unexpected(ViewError::outside_buffer);
					}
				}
				else if (begin >= limit || extents.at(axis) - 1 > (limit - 1 - begin) / step)
				{
					return std::unexpected(ViewError::outside_buffer);
				}
				if (!empty)
				{
					offset += begin * stride;
				}
			}
			return TensorView{buffer_.subspan(offset), extents, strides};
		}

		/// The original bounds and uniqueness proof survives reordering and fixing axes.
		template <std::size_t... Axes>
		requires(detail::permutation<Rank, Axes...>())
		[[nodiscard]] constexpr auto permute() const noexcept -> TensorView
		{
			return TensorView{buffer_, {extents_.at(Axes)...}, {strides_.at(Axes)...}};
		}

		template <std::size_t Axis>
		requires(Axis < Rank)
		[[nodiscard]] constexpr auto fix(std::size_t position) const noexcept
		{
			using Result = std::expected<TensorView<T, Rank - 1>, ViewError>;
			if (position >= extents_.at(Axis))
				return Result{std::unexpected(ViewError::invalid_index)};
			Index<Rank - 1> extents{}, strides{};
			for (std::size_t i = 0; i < Rank; ++i)
			{
				if (i == Axis)
					continue;
				const auto j = i < Axis ? i : i - 1;
				extents.at(j) = extents_.at(i);
				strides.at(j) = strides_.at(i);
			}
			const bool empty = std::ranges::find(extents, 0) != extents.end();
			return Result{
				TensorView<T, Rank - 1>{buffer_.subspan(empty ? 0 : position * strides_.at(Axis)), extents, strides}};
		}

		[[nodiscard]] constexpr auto at(const Index<Rank>& index) const noexcept -> T&
		{
			std::size_t offset = 0;
			for (std::size_t axis = 0; axis < Rank; ++axis)
			{
				assert(index.at(axis) < extents_.at(axis));
				offset += index.at(axis) * strides_.at(axis);
			}
			return buffer_.subspan(offset, 1).front();
		}

		[[nodiscard]] constexpr auto extents() const noexcept -> Index<Rank>
		{
			return extents_;
		}

		[[nodiscard]] constexpr auto strides() const noexcept -> Index<Rank>
		{
			return strides_;
		}

	private:
		template <typename, std::size_t>
		friend class TensorView;

		constexpr TensorView(std::span<T> buffer, Index<Rank> extents, Index<Rank> strides) noexcept
			: buffer_{buffer}, extents_{extents}, strides_{strides}
		{}

		std::span<T> buffer_;
		Index<Rank> extents_;
		Index<Rank> strides_;
	};
} // namespace almond::math
