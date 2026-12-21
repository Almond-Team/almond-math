#include "almond/math/probability/categorical_table.hpp"

namespace almond::math::probability
{
	namespace
	{
		constexpr std::uint64_t total = std::uint64_t{1} << 32;
		auto threshold(const CategoricalTable::Bin& bin) noexcept -> std::uint64_t
		{
			return (bin[3] & 1u) ? total : bin[0];
		}
	} // namespace

	auto CategoricalTable::make(Support domain, std::span<const double> weights, std::pmr::memory_resource& memory)
		-> std::expected<CategoricalTable, NumericError>
	{
		if (weights.size() >= total)
			return std::unexpected(NumericError::out_of_range);
		auto cdf = CategoricalCdf::make(weights, memory);
		if (!cdf)
			return std::unexpected(cdf.error());
		CategoricalTable table{domain, memory};
		table.bins_.resize(weights.size());
		std::pmr::vector<std::uint64_t> remaining(weights.size(), &memory);
		std::pmr::vector<Word> small{&memory}, large{&memory};
		small.reserve(weights.size());
		large.reserve(weights.size());
		const auto queue = [&](Word i)
		{
			(remaining[i] < total ? small : large).push_back(i);
		};
		std::uint64_t previous = 0;
		for (Word i = 0; i < weights.size(); ++i)
		{
			const auto upper = static_cast<std::uint64_t>(std::ceil(cdf->thresholds()[i] * 0x1p32));
			if (weights[i] > 0 && upper <= previous)
				return std::unexpected(NumericError::ill_conditioned);
			table.bins_[i] = {static_cast<Word>(upper), 0, i, upper == total ? 1u : 0u};
			remaining[i] = (upper - previous) * weights.size();
			queue(i);
			previous = upper;
		}
		while (!small.empty() && !large.empty())
		{
			const auto i = small.back(), j = large.back();
			small.pop_back();
			large.pop_back();
			table.bins_[i][1] = static_cast<Word>(remaining[i]);
			table.bins_[i][2] = j;
			remaining[j] -= total - remaining[i];
			queue(j);
		}
		if (!small.empty())
			return std::unexpected(NumericError::ill_conditioned);
		for (auto i : large)
		{
			if (remaining[i] != total)
				return std::unexpected(NumericError::ill_conditioned);
			table.bins_[i][3] |= 2u;
		}
		return table;
	}

	auto CategoricalTable::pmf(Word i) const noexcept -> Mass<>
	{
		if (i >= bins_.size())
			return Mass<>::outside(domain_);
		const auto units = threshold(bins_[i]) - (i ? threshold(bins_[i - 1]) : 0);
		return Mass<>::make(domain_, static_cast<double>(units) * 0x1p-32);
	}
	auto CategoricalTable::select_cdf(Word word) const noexcept -> std::expected<Word, NumericError>
	{
		const auto it = std::ranges::upper_bound(bins_, word, std::less<>{}, threshold);
		if (it == bins_.end())
			return std::unexpected(NumericError::zero_length);
		return static_cast<Word>(it - bins_.begin());
	}
	auto CategoricalTable::select_alias(Word column, Word coin) const noexcept -> std::expected<Word, NumericError>
	{
		if (column >= bins_.size())
			return std::unexpected(NumericError::out_of_range);
		const auto& b = bins_[column];
		return (b[3] & 2u) || coin < b[1] ? column : b[2];
	}
	auto CategoricalTable::sample(sampling::Stream key, sampling::Address at, Word budget) const noexcept
		-> std::expected<CountSample, NumericError>
	{
		if (!sampling::contains_range(at.dimension, 2))
			return std::unexpected(NumericError::out_of_range);
		const auto draw = sampling::uniform_below(key, at, static_cast<Word>(bins_.size()), budget);
		if (!draw)
			return std::unexpected(univariate::draw_error(draw.error()));
		++at.dimension;
		const auto id = select_alias(draw->value, sampling::philox_word(key, at));
		if (!id)
			return std::unexpected(id.error());
		return CountSample{*id, pmf(*id)};
	}
} // namespace almond::math::probability
