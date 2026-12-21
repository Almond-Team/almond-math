#pragma once

#include <optional>

#include "almond/math/probability/categorical_table.hpp"
#include "almond/math/storage/operation_buffers.hpp"

namespace almond::math::batch
{
	/// Without columns, use the inverse CDF. Otherwise each column must already be uniform on [0,n).
	[[nodiscard]] inline auto categorical(const probability::CategoricalTable& table,
	                                      StridedSpan<const sampling::Word> words, StridedSpan<sampling::Word> result,
	                                      std::optional<StridedSpan<const sampling::Word>> columns = {}) noexcept
		-> std::expected<void, NumericError>
	{
		if (table.bins().empty())
			return std::unexpected(NumericError::zero_length);
		if (!storage::validate_buffers(words, result, storage::Placement::allow_exact))
			return std::unexpected(NumericError::invalid_argument);
		if (columns)
		{
			if (!storage::validate_buffers(*columns, result, storage::Placement::allow_exact))
				return std::unexpected(NumericError::invalid_argument);
			for (std::size_t i = 0; i < words.size(); ++i)
				if ((*columns)[i] >= table.bins().size())
					return std::unexpected(NumericError::out_of_range);
			for (std::size_t i = 0; i < words.size(); ++i)
				result[i] = *table.select_alias((*columns)[i], words[i]);
		}
		else
			for (std::size_t i = 0; i < words.size(); ++i)
				result[i] = *table.select_cdf(words[i]);
		return {};
	}
} // namespace almond::math::batch
