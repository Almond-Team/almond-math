#pragma once

#include <map>

#include "almond/math/fractals/density.hpp"
#include "almond/math/linalg/vector_ops.hpp"
#include "almond/math/statistics/density_grid.hpp"

namespace almond::math::fractals
{
	struct ContributionId
	{
		std::uint64_t series, chain, begin, end;
	};
	template <size_t N, size_t K>
	requires(K >= 2)
	class Accumulation
	{
	public:
		using Grid = statistics::DensityGrid<N, K>;
		using Knots = typename Grid::Values;
		using RGB = linalg::Vec3<double>;
		using Colors = std::array<RGB, K>;
		using Status = std::expected<statistics::Observation, NumericError>;

	private:
		std::uint64_t series_;
		Knots knots_;
		Grid totals_;
		std::map<std::pair<std::uint64_t, std::uint64_t>, std::uint64_t> intervals_;
		Accumulation(std::uint64_t series, Knots knots, Grid empty)
			: series_(series), knots_(knots), totals_(std::move(empty))
		{}

	public:
		struct Block
		{
			ContributionId id;
			Knots knots;
			Grid grid;
			[[nodiscard]] auto observe(typename Grid::Point x, double color, double opacity) -> Status
			{
				if (!(color >= knots.front() && color <= knots.back()))
					return std::unexpected(NumericError::out_of_range);
				const size_t j =
					std::min(K - 1, size_t(std::upper_bound(knots.begin(), knots.end(), color) - knots.begin()));
				const double t = (color - knots[j - 1]) / (knots[j] - knots[j - 1]);
				Knots basis{};
				basis[j - 1] = 1 - t;
				basis[j] = t;
				return grid.add(x, opacity, basis);
			}
			template <class T>
			requires(N == 2)
			[[nodiscard]] auto observe(const Visit<T>& visit) -> Status
			{
				if (visit.channel >= K || visit.id != id.chain || visit.step < id.begin || visit.step >= id.end)
					return std::unexpected(NumericError::invalid_argument);
				Knots basis{};
				basis[visit.channel] = 1;
				return grid.add({visit.z.real, visit.z.imaginary}, 1, basis);
			}
		};
		[[nodiscard]] static auto make(std::uint64_t series, Knots knots, typename Grid::Axes axes)
			-> std::expected<Accumulation, NumericError>
		{
			if (knots.front() != 0 || knots.back() != 1)
				return std::unexpected(NumericError::invalid_argument);
			for (size_t i = 1; i < K; ++i)
				if (!(knots[i] > knots[i - 1]))
					return std::unexpected(NumericError::invalid_argument);
			auto grid = Grid::make(std::move(axes));
			if (!grid)
				return std::unexpected(grid.error());
			return Accumulation{series, knots, std::move(*grid)};
		}
		[[nodiscard]] auto block(std::uint64_t chain, std::uint64_t begin, std::uint64_t end) const -> Block
		{
			return {{series_, chain, begin, end}, knots_, Grid::make(totals_.axes()).value()};
		}
		[[nodiscard]] auto deliver(const Block& block) -> std::expected<bool, NumericError>
		{
			auto [series, chain, begin, end] = block.id;
			if (series != series_ || block.knots != knots_ || end <= begin)
				return std::unexpected(NumericError::invalid_argument);
			const auto key = std::pair{chain, begin};
			auto it = intervals_.lower_bound(key);
			if (it != intervals_.end() && it->first.first == chain && it->first.second < end)
				return false;
			if (it != intervals_.begin() && std::prev(it)->first.first == chain && std::prev(it)->second > begin)
				return false;
			auto added = intervals_.emplace_hint(it, key, end);
			if (auto merged = totals_.merge(block.grid); !merged)
			{
				intervals_.erase(added);
				return std::unexpected(merged.error());
			}
			return true;
		}
		[[nodiscard]] auto grid() const& -> const Grid&
		{
			return totals_;
		}
		[[nodiscard]] auto color_sum(size_t bin, const Knots& knots, const Colors& rgb) const
			-> std::expected<RGB, NumericError>
		{
			if (knots_ != knots)
				return std::unexpected(NumericError::unavailable);
			if (bin >= totals_.cells().size())
				return std::unexpected(NumericError::out_of_range);
			RGB sum{};
			for (size_t i = 0; i < K; ++i)
				sum = sum + scale(rgb[i], totals_.cells()[bin].sums[i]);
			if (!detail::finite(sum))
				return std::unexpected(NumericError::out_of_range);
			return sum;
		}
	};
} // namespace almond::math::fractals
