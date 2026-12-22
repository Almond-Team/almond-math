#pragma once

#include "almond/math/fractals/ifs.hpp"
#include "almond/math/probability/categorical_table.hpp"
#include "almond/math/sampling/philox.hpp"

namespace almond::math::fractals
{
	class MapSelection
	{
		std::vector<probability::CategoricalTable> rows_;
		MapSelection() = default;

	public:
		static auto make(const MapWeights& weights) -> std::expected<MapSelection, markov::RowError>
		{
			MapSelection table;
			const size_t n = weights.size();
			if (n > UINT32_MAX)
				return std::unexpected(markov::RowError{NumericError::out_of_range, n});
			for (size_t i = 0; i <= (weights.conditional() ? n : 0); ++i)
			{
				auto p = i ? weights.row(i - 1) : weights.row();
				auto row = probability::CategoricalTable::make({1, 1}, p);
				if (!row)
					return std::unexpected(markov::RowError{row.error(), i ? i - 1 : n});
				table.rows_.push_back(std::move(*row));
			}
			return table;
		}
		auto rows() const& -> std::span<const probability::CategoricalTable>
		{
			return rows_;
		}
		auto size() const -> size_t
		{
			return rows_.front().bins().size();
		}
		auto choose(std::optional<size_t> previous, std::uint32_t word) const
			-> std::expected<std::uint32_t, NumericError>
		{
			if (previous && *previous >= size())
				return std::unexpected(NumericError::out_of_range);
			return rows_[previous && rows_.size() > 1 ? 1 + *previous : 0].select_cdf(word);
		}
	};
	template <class T, size_t N, class F>
	[[nodiscard]] auto choose_affine(std::span<const AffineMap<T, N, F>> maps, const MapSelection& selection,
	                                 Branch<T, N, F> state, std::uint32_t word)
		-> std::expected<Branch<T, N, F>, NumericError>
	{
		if (maps.size() != selection.size())
			return std::unexpected(NumericError::invalid_argument);
		auto j = selection.choose(state.previous, word);
		if (!j)
			return std::unexpected(j.error());
		auto x = geometry::transform_point(maps[*j], state.point);
		if (!detail::finite(x.coordinates()))
			return std::unexpected(NumericError::out_of_range);
		return Branch<T, N, F>{x, *j, state.mass};
	}
} // namespace almond::math::fractals
