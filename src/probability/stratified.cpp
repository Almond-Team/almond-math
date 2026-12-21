#include "almond/math/sampling/stratified.hpp"

namespace almond::math::sampling
{
	auto latin_column(Stream key, Word count, Word dimension, Word retry_budget, std::pmr::memory_resource& memory)
		-> std::expected<std::pmr::vector<Stratum>, DrawError>
	{
		if (count == 0)
			return std::unexpected(DrawError::invalid_bound);
		std::pmr::vector<Stratum> column{&memory};
		column.reserve(count);
		for (Word i = 0; i < count; ++i)
		{
			column.push_back(*stratified(key, count, i, dimension));
			if (!i)
				continue;
			const auto select = uniform_below(key, {i, 1, dimension, 0}, i + 1, retry_budget);
			if (!select)
				return std::unexpected(select.error());
			std::swap(column[i], column[select->value]);
		}
		return column;
	}
} // namespace almond::math::sampling
