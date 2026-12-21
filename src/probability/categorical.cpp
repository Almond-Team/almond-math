#include <algorithm>
#include <cmath>

#include "almond/math/probability/categorical.hpp"

namespace almond::math::probability
{
	auto CategoricalCdf::make(std::span<const double> weights, std::pmr::memory_resource& resource)
		-> std::expected<CategoricalCdf, NumericError>
	{
		if (weights.empty())
			return std::unexpected(NumericError::zero_length);
		double scale = 0;
		for (const auto w : weights)
		{
			if (!std::isfinite(w))
				return std::unexpected(NumericError::non_finite);
			if (w < 0)
				return std::unexpected(NumericError::invalid_argument);
			scale = std::max(scale, w);
		}
		if (scale == 0)
			return std::unexpected(NumericError::zero_weight);

		// A power of two preserves exactly representable CDF boundaries (e.g. repeated 1:3 bins).
		scale = std::scalbn(1., std::ilogb(scale));
		CategoricalCdf result{resource};
		result.thresholds_.reserve(weights.size());
		double total = 0;
		for (const auto w : weights)
		{
			total += w / scale;
			result.thresholds_.push_back(total);
		}
		double previous = 0;
		for (std::size_t i = 0; i < weights.size(); ++i)
		{
			auto& current = result.thresholds_.at(i);
			current /= total;
			// Do not silently drop positive bins below the precision of the cumulative sum.
			if (weights[i] > 0 && current <= previous)
				return std::unexpected(NumericError::ill_conditioned);
			previous = current;
		}
		return result;
	}

	auto CategoricalCdf::select(double u) const noexcept -> std::expected<std::size_t, NumericError>
	{
		if (!std::isfinite(u))
			return std::unexpected(NumericError::non_finite);
		if (u < 0 || u >= 1 || thresholds_.empty())
			return std::unexpected(NumericError::invalid_argument);
		const auto found = std::ranges::upper_bound(thresholds_, u);
		return static_cast<std::size_t>(found - thresholds_.begin());
	}
} // namespace almond::math::probability
