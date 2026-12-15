#pragma once

#include <cassert>
#include <cstddef>
#include <expected>
#include <numeric>
#include <span>
#include <type_traits>

#include "almond/math/core/shape.hpp"
#include "almond/math/storage/view_error.hpp"

namespace almond::math
{
	/// Borrows a matrix. Strides are positive and measured in elements, independently of storage order.
	/// The caller keeps the buffer alive and at a stable address.
	template <typename T>
	class MatrixView
	{
	public:
		using element_type = T;

		template <std::size_t Extent>
		[[nodiscard]] static constexpr auto make(std::span<T, Extent> buffer, std::size_t rows, std::size_t columns,
		                                         std::size_t row_stride, std::size_t column_stride) noexcept
			-> std::expected<MatrixView, ViewError>
		{
			if (row_stride == 0 || column_stride == 0)
			{
				return std::unexpected(ViewError::invalid_stride);
			}
			if (rows == 0 || columns == 0)
			{
				return MatrixView{buffer, rows, columns, row_stride, column_stride};
			}
			if (buffer.empty() || (rows - 1) > (buffer.size() - 1) / row_stride)
			{
				return std::unexpected(ViewError::outside_buffer);
			}
			const auto available = buffer.size() - 1 - ((rows - 1) * row_stride);
			if ((columns - 1) > available / column_stride)
			{
				return std::unexpected(ViewError::outside_buffer);
			}
			if constexpr (!std::is_const_v<T>)
			{
				// Minimum nonzero coordinate differences whose offsets cancel.
				const auto divisor = std::gcd(row_stride, column_stride);
				if ((column_stride / divisor) < rows && (row_stride / divisor) < columns)
				{
					return std::unexpected(ViewError::overlapping_elements);
				}
			}
			return MatrixView{buffer, rows, columns, row_stride, column_stride};
		}

		/// Both zero-based indices must be within the matrix extents.
		[[nodiscard]] constexpr auto operator()(std::size_t row, std::size_t column) const noexcept -> T&
		{
			assert(row < rows_);
			assert(column < columns_);
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			return buffer_[(row * row_stride_) + (column * column_stride_)];
		}

		[[nodiscard]] constexpr auto data() const noexcept -> T*
		{
			return buffer_.data();
		}
		[[nodiscard]] constexpr auto extents() const noexcept -> Index<2>
		{
			return {rows_, columns_};
		}
		[[nodiscard]] constexpr auto at(const Index<2>& index) const noexcept -> T&
		{
			return (*this)(std::get<0>(index), std::get<1>(index));
		}
		[[nodiscard]] constexpr auto rows() const noexcept -> std::size_t
		{
			return rows_;
		}
		[[nodiscard]] constexpr auto columns() const noexcept -> std::size_t
		{
			return columns_;
		}
		[[nodiscard]] constexpr auto row_stride() const noexcept -> std::size_t
		{
			return row_stride_;
		}
		[[nodiscard]] constexpr auto column_stride() const noexcept -> std::size_t
		{
			return column_stride_;
		}
		[[nodiscard]] constexpr auto empty() const noexcept -> bool
		{
			return rows_ == 0 || columns_ == 0;
		}

	private:
		constexpr MatrixView(std::span<T> buffer, std::size_t rows, std::size_t columns, std::size_t row_stride,
		                     std::size_t column_stride) noexcept
			: buffer_{buffer}, rows_{rows}, columns_{columns}, row_stride_{row_stride}, column_stride_{column_stride}
		{}

		std::span<T> buffer_;
		std::size_t rows_;
		std::size_t columns_;
		std::size_t row_stride_;
		std::size_t column_stride_;
	};
} // namespace almond::math
