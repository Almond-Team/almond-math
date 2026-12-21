#pragma once

#include <cstddef>
#include <expected>
#include <memory_resource>
#include <span>
#include <vector>

#include "almond/math/core/numeric_error.hpp"

namespace almond::math::probability
{
	/// The i-th threshold is the exclusive upper bound for sampling category i.
	class CategoricalCdf
	{
	public:
		/// The resource must outlive the prepared thresholds.
		[[nodiscard]] static auto make(std::span<const double> weights,
		                               std::pmr::memory_resource& resource = *std::pmr::get_default_resource())
			-> std::expected<CategoricalCdf, NumericError>;
		[[nodiscard]] auto select(double u) const noexcept -> std::expected<std::size_t, NumericError>;
		[[nodiscard]] auto thresholds() const& noexcept -> std::span<const double>
		{
			return thresholds_;
		}
		auto thresholds() const&& -> std::span<const double> = delete;

	private:
		explicit CategoricalCdf(std::pmr::memory_resource& resource) : thresholds_{&resource} {}
		std::pmr::vector<double> thresholds_;
	};
} // namespace almond::math::probability
