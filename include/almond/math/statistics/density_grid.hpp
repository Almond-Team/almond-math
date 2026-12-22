#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "almond/math/statistics/histogram.hpp"

namespace almond::math::statistics
{
	enum class Observation
	{
		accepted,
		outside,
		discarded,
		invalid
	};
	enum class Normalization
	{
		accepted,
		submitted
	};
	struct AxisBins
	{
		std::vector<double> edges;
		RightEdge right = RightEdge::exclude;
		friend bool operator==(const AxisBins&, const AxisBins&) = default;
	};
	template <size_t N, size_t Channels>
	requires(N == 2 || N == 3)
	class DensityGrid
	{
	public:
		using Point = std::array<double, N>;
		using Values = std::array<double, Channels>;
		using Axes = std::array<AxisBins, N>;
		struct Cell
		{
			std::uint64_t count{};
			double weight{};
			Values sums{};
			auto mean(size_t channel) const -> std::expected<double, NumericError>
			{
				if (channel >= Channels)
					return std::unexpected(NumericError::out_of_range);
				if (!weight)
					return std::unexpected(NumericError::zero_weight);
				const auto x = sums[channel] / weight;
				if (!std::isfinite(x))
					return std::unexpected(NumericError::out_of_range);
				return x;
			}
			friend bool operator==(const Cell&, const Cell&) = default;
		};
		struct Totals
		{
			std::array<std::uint64_t, 4> count{};
			double inside{}, submitted{};
			friend bool operator==(const Totals&, const Totals&) = default;
		};

	private:
		Axes axes_;
		std::vector<Cell> cells_;
		Totals totals_{};
		DensityGrid(Axes axes, size_t size) : axes_(std::move(axes)), cells_(size) {}
		static auto combine(Cell& x, const Cell& y) -> bool
		{
			if (UINT64_MAX - x.count < y.count || !std::isfinite(x.weight + y.weight))
				return false;
			x.count += y.count;
			x.weight += y.weight;
			for (size_t k = 0; k < Channels; ++k)
				if (!std::isfinite(x.sums[k] += y.sums[k]))
					return false;
			return true;
		}

	public:
		[[nodiscard]] static auto make(Axes axes) -> std::expected<DensityGrid, NumericError>
		{
			size_t n = 1;
			for (const auto& axis : axes)
			{
				const auto& edges = axis.edges;
				if (edges.size() < 2 || !std::isfinite(edges.front()))
					return std::unexpected(NumericError::invalid_argument);
				for (size_t j = 1; j < edges.size(); ++j)
					if (!(edges[j] > edges[j - 1]) || !std::isfinite(edges[j] - edges[j - 1]))
						return std::unexpected(NumericError::invalid_argument);
				if (n > std::vector<Cell>{}.max_size() / (edges.size() - 1))
					return std::unexpected(NumericError::out_of_range);
				n *= edges.size() - 1;
			}
			return DensityGrid{std::move(axes), n};
		}
		[[nodiscard]] auto cells() const& -> std::span<const Cell>
		{
			return cells_;
		}
		auto cells() const&& -> std::span<const Cell> = delete;
		[[nodiscard]] auto totals() const -> Totals
		{
			return totals_;
		}
		[[nodiscard]] auto axes() const& -> const Axes&
		{
			return axes_;
		}
		[[nodiscard]] auto add(Point point, double weight = 1, Values channels = {}, std::uint64_t count = 1,
		                       bool discard = false) -> std::expected<Observation, NumericError>
		{
			using enum Observation;
			bool valid = std::isfinite(weight) && weight >= 0;
			for (auto v : channels)
				valid &= std::isfinite(v);
			bool in = true;
			size_t index = 0;
			for (size_t i = 0; i < N; ++i)
			{
				auto p = point[i];
				valid &= std::isfinite(p);
				if (!valid)
					break;
				const auto& axis = axes_[i];
				const auto& e = axis.edges;
				if (p < e.front() || p > e.back() || (p == e.back() && axis.right == RightEdge::exclude))
				{
					in = false;
					continue;
				}
				const size_t j =
					p == e.back() ? e.size() - 2 : size_t(std::upper_bound(e.begin(), e.end(), p) - e.begin() - 1);
				index = index * (e.size() - 1) + j;
			}
			auto type = !valid ? invalid : discard ? discarded : in ? accepted : outside;
			auto next = totals_;
			auto& counter = next.count[size_t(type)];
			const auto mass = valid ? weight * double(count) : 0.;
			if (count > UINT64_MAX - counter || !std::isfinite(next.submitted += mass))
				return std::unexpected(NumericError::out_of_range);
			counter += count;
			if (type == accepted)
			{
				Cell delta{count, mass, channels}, cell = cells_[index];
				for (double& v : delta.sums)
					v *= mass;
				if (!combine(cell, delta) || !std::isfinite(next.inside += mass))
					return std::unexpected(NumericError::out_of_range);
				cells_[index] = cell;
			}
			totals_ = next;
			return type;
		}
		[[nodiscard]] auto mass(size_t index, Normalization mode) const -> std::expected<double, NumericError>
		{
			if (index >= cells_.size())
				return std::unexpected(NumericError::out_of_range);
			const auto total = mode == Normalization::accepted ? totals_.inside : totals_.submitted;
			if (!total)
				return std::unexpected(NumericError::zero_weight);
			return cells_[index].weight / total;
		}
		[[nodiscard]] auto density(size_t index, Normalization mode) const -> std::expected<double, NumericError>
		{
			auto probability = mass(index, mode);
			if (!probability)
				return probability;
			double size = 1;
			for (size_t i = N; i--;)
			{
				const auto& e = axes_[i].edges;
				auto j = index % (e.size() - 1);
				index /= e.size() - 1;
				size *= e[j + 1] - e[j];
			}
			if (!(size > 0) || !std::isfinite(size) || !std::isfinite(*probability / size))
				return std::unexpected(NumericError::out_of_range);
			return *probability / size;
		}
		[[nodiscard]] auto merge(const DensityGrid& other) -> std::expected<void, NumericError>
		{
			if (axes_ != other.axes_)
				return std::unexpected(NumericError::invalid_argument);
			for (size_t i = 0; i < cells_.size(); ++i)
			{
				auto next = cells_[i];
				if (!combine(next, other.cells_[i]))
					return std::unexpected(NumericError::out_of_range);
			}
			auto totals = totals_;
			for (size_t k = 0; k < 4; ++k)
			{
				auto n = other.totals_.count[k];
				if (n > UINT64_MAX - totals.count[k])
					return std::unexpected(NumericError::out_of_range);
				totals.count[k] += n;
			}
			if (!std::isfinite(totals.inside += other.totals_.inside) ||
			    !std::isfinite(totals.submitted += other.totals_.submitted))
				return std::unexpected(NumericError::out_of_range);
			for (size_t i = 0; i < cells_.size(); ++i)
				combine(cells_[i], other.cells_[i]);
			totals_ = totals;
			return {};
		}
	};
} // namespace almond::math::statistics
