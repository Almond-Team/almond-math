#pragma once
#include <cmath>

#include "almond/math/core/numeric_error.hpp"
#include "almond/math/storage/operation_buffers.hpp"
namespace almond::math::batch
{
	namespace channel_detail
	{
		using Input = MatrixView<const double>;
		using Output = MatrixView<double>;
		using Result = std::expected<void, NumericError>;
		inline auto validate(Input x, Output y, std::size_t rows, std::size_t output_rows, double bound) -> Result
		{
			if (x.rows() != rows || y.rows() != output_rows || x.columns() != y.columns())
				return std::unexpected(NumericError::invalid_argument);
			if (!x.columns())
				return {};
			if (storage::detail::intersects(storage::detail::footprint(x), storage::detail::footprint(y)) &&
			    storage::detail::any_row(x,
			                             [&](auto row)
			                             {
											 return storage::detail::touches(y, row);
										 }))
				return std::unexpected(NumericError::invalid_argument);
			const double limit = std::numeric_limits<double>::max() / std::max(1., bound);
			for (std::size_t r = 0; r < rows; r++)
				for (std::size_t j = 0; j < x.columns(); j++)
				{
					if (!std::isfinite(x(r, j)))
						return std::unexpected(NumericError::non_finite);
					if (std::abs(x(r, j)) > limit)
						return std::unexpected(NumericError::out_of_range);
				}
			return {};
		}
		/// Inner dimension consists of independent fields. Dense planes admit packed multiply-adds.
		inline void add(Input x, Output y, std::size_t in, std::size_t out, double scale, bool first)
		{
			if (!x.columns())
				return;
			if (x.column_stride() == 1 && y.column_stride() == 1)
			{
				auto src = &x(in, 0);
				auto dst = &y(out, 0);
				if (first)
					for (std::size_t j = 0; j < x.columns(); j++)
						dst[j] = scale * src[j];
				else
					for (std::size_t j = 0; j < x.columns(); j++)
						dst[j] += scale * src[j];
			}
			else
				for (std::size_t j = 0; j < x.columns(); j++)
					y(out, j) = (first ? 0. : y(out, j)) + scale * x(in, j);
		}
	} // namespace channel_detail

} // namespace almond::math::batch
