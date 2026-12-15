#pragma once

#include <cassert>
#include <cstddef>
#include <expected>
#include <span>

#include "almond/math/core/shape.hpp"
#include "almond/math/storage/view_error.hpp"

namespace almond::math
{
	/// Borrows elements at a positive stride. The caller keeps the buffer alive and at a stable address.
	template <typename T>
	class StridedSpan
	{
	public:
		using element_type = T;

		/// The buffer must already be a span. An owning temporary cannot be passed directly.
		template <std::size_t Extent>
		[[nodiscard]] static constexpr auto make(std::span<T, Extent> buffer, std::size_t count,
		                                         std::size_t stride = 1) noexcept
			-> std::expected<StridedSpan, ViewError>
		{
			if (stride == 0)
			{
				return std::unexpected(ViewError::invalid_stride);
			}
			if (count != 0 && (buffer.empty() || (count - 1) > (buffer.size() - 1) / stride))
			{
				return std::unexpected(ViewError::outside_buffer);
			}
			return StridedSpan{buffer, count, stride};
		}

		/// Index must be less than size().
		[[nodiscard]] constexpr auto operator[](std::size_t index) const noexcept -> T&
		{
			assert(index < count_);
			// The factory checks the complete index range against the buffer.
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			return buffer_[index * stride_];
		}

		[[nodiscard]] constexpr auto data() const noexcept -> T*
		{
			return buffer_.data();
		}
		[[nodiscard]] constexpr auto extents() const noexcept -> Index<1>
		{
			return {count_};
		}
		[[nodiscard]] constexpr auto at(const Index<1>& index) const noexcept -> T&
		{
			return (*this)[std::get<0>(index)];
		}
		[[nodiscard]] constexpr auto size() const noexcept -> std::size_t
		{
			return count_;
		}
		[[nodiscard]] constexpr auto stride() const noexcept -> std::size_t
		{
			return stride_;
		}
		[[nodiscard]] constexpr auto empty() const noexcept -> bool
		{
			return count_ == 0;
		}

	private:
		constexpr StridedSpan(std::span<T> buffer, std::size_t count, std::size_t stride) noexcept
			: buffer_{buffer}, count_{count}, stride_{stride}
		{}

		std::span<T> buffer_;
		std::size_t count_;
		std::size_t stride_;
	};
} // namespace almond::math
