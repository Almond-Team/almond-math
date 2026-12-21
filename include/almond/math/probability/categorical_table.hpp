#pragma once

#include <array>

#include "almond/math/probability/categorical.hpp"
#include "almond/math/probability/univariate.hpp"

namespace almond::math::probability
{
	/// CDF and alias selections with identical normalized integer masses (one unit is 2^-32).
	class CategoricalTable
	{
	public:
		using Word = sampling::Word;
		// Transfer words per category: CDF cutoff, alias cutoff, alias ID, high bits of both cutoffs.
		using Bin = std::array<Word, 4>;
		[[nodiscard]] static auto make(Support domain, std::span<const double> weights,
		                               std::pmr::memory_resource& memory = *std::pmr::get_default_resource())
			-> std::expected<CategoricalTable, NumericError>;
		[[nodiscard]] auto bins() const& noexcept -> std::span<const Bin>
		{
			return bins_;
		}
		auto bins() const&& -> std::span<const Bin> = delete;
		[[nodiscard]] auto pmf(Word i) const noexcept -> Mass<>;
		[[nodiscard]] auto select_cdf(Word word) const noexcept -> std::expected<Word, NumericError>;
		[[nodiscard]] auto select_alias(Word column, Word coin) const noexcept -> std::expected<Word, NumericError>;
		[[nodiscard]] auto sample(sampling::Stream key, sampling::Address at, Word budget = 64) const noexcept
			-> std::expected<CountSample, NumericError>;

	private:
		CategoricalTable(Support domain, std::pmr::memory_resource& memory) : domain_(domain), bins_(&memory) {}
		Support domain_;
		std::pmr::vector<Bin> bins_;
	};
} // namespace almond::math::probability
