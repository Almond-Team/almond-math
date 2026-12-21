#pragma once

#include <cmath>
#include <memory_resource>
#include <vector>

#include "almond/math/sampling/philox.hpp"

namespace almond::math::sampling
{
	struct Stratum
	{
		Word index;
		double value;
		bool operator==(const Stratum&) const = default;
	};

	[[nodiscard]] inline auto stratified(Stream key, Word count, Word stratum, Word dimension)
		-> std::expected<Stratum, DrawError>
	{
		if (count == 0 || stratum >= count)
			return std::unexpected(DrawError::invalid_bound);
		const auto jitter = open_unit_interval(philox_word(key, {stratum, 0, dimension, 0}));
		auto x = (double(stratum) + jitter) / count;
		// For large counts a rounded endpoint may fall in the neighbouring bin.
		if (x * count >= double(stratum) + 1)
			x = std::nextafter(x, 0.);
		if (x * count < stratum)
			x = std::nextafter(x, 1.);
		return Stratum{stratum, x};
	}

	/// The i-th sample uses element i from each independent column.
	[[nodiscard]] auto latin_column(Stream key, Word count, Word dimension, Word retry_budget = 64,
	                                std::pmr::memory_resource& memory = *std::pmr::get_default_resource())
		-> std::expected<std::pmr::vector<Stratum>, DrawError>;
} // namespace almond::math::sampling
