#include <algorithm>
#include <cmath>
#include <limits>

#include "almond/math/statistics/histogram.hpp"

namespace almond::math::statistics
{
	namespace
	{
		constexpr auto max_count = std::numeric_limits<std::uint64_t>::max();
	}
	auto Histogram::make(std::span<const double> edges, RightEdge right, std::pmr::memory_resource& memory)
		-> std::expected<Histogram, NumericError>
	{
		if (edges.size() < 2)
			return std::unexpected(NumericError::zero_length);
		for (std::size_t i = 0; i < edges.size(); ++i)
		{
			if (!std::isfinite(edges[i]))
				return std::unexpected(NumericError::non_finite);
			if (i && !(edges[i] > edges[i - 1]))
				return std::unexpected(NumericError::invalid_argument);
			if (i && !std::isfinite(edges[i] - edges[i - 1]))
				return std::unexpected(NumericError::out_of_range);
		}
		return Histogram{edges, right, memory};
	}
	auto Histogram::add(double value, std::uint64_t count) noexcept -> std::expected<void, NumericError>
	{
		if (!std::isfinite(value))
			return std::unexpected(NumericError::non_finite);
		auto slot = static_cast<std::size_t>(std::ranges::upper_bound(edges_, value) - edges_.begin());
		if (value == edges_.back() && right_ == RightEdge::include)
			--slot;
		const bool inside = slot > 0 && slot < edges_.size();
		if (count > max_count - counts_[slot] || (inside && count > max_count - in_range_))
			return std::unexpected(NumericError::out_of_range);
		counts_[slot] += count;
		if (inside)
			in_range_ += count;
		return {};
	}
	auto Histogram::merge(const Histogram& rhs) noexcept -> std::expected<void, NumericError>
	{
		if (right_ != rhs.right_ || edges_ != rhs.edges_)
			return std::unexpected(NumericError::invalid_argument);
		if (rhs.in_range_ > max_count - in_range_)
			return std::unexpected(NumericError::out_of_range);
		for (std::size_t i = 0; i < counts_.size(); ++i)
			if (rhs.counts_[i] > max_count - counts_[i])
				return std::unexpected(NumericError::out_of_range);
		for (std::size_t i = 0; i < counts_.size(); ++i)
			counts_[i] += rhs.counts_[i];
		in_range_ += rhs.in_range_;
		return {};
	}
	auto Histogram::mass(std::size_t bin) const noexcept -> std::expected<double, NumericError>
	{
		if (bin >= bins().size())
			return std::unexpected(NumericError::out_of_range);
		if (!in_range_)
			return std::unexpected(NumericError::zero_weight);
		return static_cast<double>(counts_[bin + 1]) / static_cast<double>(in_range_);
	}
	auto Histogram::density(std::size_t bin) const noexcept -> std::expected<double, NumericError>
	{
		const auto m = mass(bin);
		if (!m)
			return std::unexpected(m.error());
		const auto value = *m / (edges_[bin + 1] - edges_[bin]);
		if (!std::isfinite(value))
			return std::unexpected(NumericError::out_of_range);
		return value;
	}
} // namespace almond::math::statistics
