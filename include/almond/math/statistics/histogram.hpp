#pragma once

#include <cstdint>
#include <expected>
#include <memory_resource>
#include <span>
#include <vector>

#include "almond/math/core/numeric_error.hpp"

namespace almond::math::statistics
{
	enum class RightEdge
	{
		exclude,
		include
	};

	class Histogram
	{
	public:
		[[nodiscard]] static auto make(std::span<const double> edges, RightEdge right,
		                               std::pmr::memory_resource& memory = *std::pmr::get_default_resource())
			-> std::expected<Histogram, NumericError>;
		[[nodiscard]] auto add(double value, std::uint64_t count = 1) noexcept -> std::expected<void, NumericError>;
		[[nodiscard]] auto merge(const Histogram& rhs) noexcept -> std::expected<void, NumericError>;
		[[nodiscard]] auto below() const noexcept -> std::uint64_t
		{
			return counts_.front();
		}
		[[nodiscard]] auto above() const noexcept -> std::uint64_t
		{
			return counts_.back();
		}
		[[nodiscard]] auto in_range() const noexcept -> std::uint64_t
		{
			return in_range_;
		}
		[[nodiscard]] auto bins() const& noexcept -> std::span<const std::uint64_t>
		{
			return std::span{counts_}.subspan(1, counts_.size() - 2);
		}
		auto bins() const&& -> std::span<const std::uint64_t> = delete;
		[[nodiscard]] auto edges() const& noexcept -> std::span<const double>
		{
			return edges_;
		}
		auto edges() const&& -> std::span<const double> = delete;
		[[nodiscard]] auto right_edge() const noexcept -> RightEdge
		{
			return right_;
		}
		/// Normalization is conditional on the values inside this grid.
		[[nodiscard]] auto mass(std::size_t bin) const noexcept -> std::expected<double, NumericError>;
		[[nodiscard]] auto density(std::size_t bin) const noexcept -> std::expected<double, NumericError>;

	private:
		Histogram(std::span<const double> edges, RightEdge right, std::pmr::memory_resource& memory)
			: edges_(edges.begin(), edges.end(), &memory), counts_(edges.size() + 1, &memory), right_(right)
		{}
		std::pmr::vector<double> edges_;
		std::pmr::vector<std::uint64_t> counts_;
		RightEdge right_;
		std::uint64_t in_range_{};
	};
} // namespace almond::math::statistics
