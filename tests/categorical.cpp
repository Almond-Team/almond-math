#include "almond/math/batch/categorical.hpp"
#include "almond/math/probability/categorical_table.hpp"

namespace almond::math::tests
{
	namespace
	{
		using namespace probability;
		constexpr Support domain{11, 8};
		auto reconstruct(std::span<const double> weights) -> bool
		{
			auto table = CategoricalTable::make(domain, weights);
			if (!table)
				return false;
			std::vector<std::uint64_t> units(weights.size());
			constexpr std::uint64_t full = 1ull << 32;
			for (unsigned i = 0; i < weights.size(); ++i)
			{
				const auto& b = table->bins()[i];
				const auto cutoff = (b[3] & 2) ? full : b[1];
				if (b[2] >= units.size())
					return false;
				units[i] += cutoff;
				units[b[2]] += full - cutoff;
				if (cutoff && table->select_alias(i, static_cast<unsigned>(cutoff - 1)) != i)
					return false;
				if (cutoff < full && table->select_alias(i, static_cast<unsigned>(cutoff)) != b[2])
					return false;
			}
			const double sum = std::accumulate(weights.begin(), weights.end(), 0.);
			for (unsigned i = 0; i < weights.size(); ++i)
			{
				const double mass = table->pmf(i).value();
				if (units[i] != static_cast<std::uint64_t>(mass * 0x1p32) * weights.size() ||
				    std::abs(weights[i] / sum - mass) > 0x1p-32)
					return false;
			}
			return true;
		}
	} // namespace

	auto categorical_law() -> bool
	{
		constexpr std::array w{0., 1., 0., 3.};
		if (!reconstruct(w) || !reconstruct(std::array{1., 2., 4., 0., 3.}) || !reconstruct(std::array{3., 0.}) ||
		    !reconstruct(std::array{1.}) || CategoricalTable::make(domain, std::array{0., 0.}) ||
		    CategoricalTable::make(domain, std::array{1., 0x1p-40}))
			return false;
		std::array<double, 256> repeated{};
		for (std::size_t i = 0; i < repeated.size(); ++i)
			repeated[i] = w[i % w.size()];
		const auto exact = CategoricalTable::make(domain, repeated);
		for (unsigned i = 0; i < repeated.size(); ++i)
			if (!exact || exact->pmf(i).value() != repeated[i] / 256.)
				return false;
		const auto table = *CategoricalTable::make(domain, w);
		std::array<unsigned, 9> lanes{0, 0, 9, 0x40000000u, 1, 9, ~0u, 2, 9};
		auto src = std::span{std::as_const(lanes)};
		const auto words = *StridedSpan<const unsigned>::make(src, 3, 3);
		const auto columns = *StridedSpan<const unsigned>::make(src.subspan(1), 3, 3);
		auto dst = *StridedSpan<unsigned>::make(std::span{lanes}.subspan(2), 3, 3);
		if (!batch::categorical(table, words, dst) || dst[0] != 1 || dst[1] != 3 || dst[2] != 3)
			return false;
		if (!batch::categorical(table, words, dst, columns))
			return false;
		for (unsigned j = 0; j < 3; ++j)
			if (dst[j] != table.select_alias(columns[j], words[j]))
				return false;
		lanes[7] = 4;
		dst[0] = 42;
		if (batch::categorical(table, words, dst, columns) || dst[0] != 42)
			return false;
		if (table.select_cdf(0) != 1u || table.select_cdf(0x3fffffffu) != 1u || table.select_cdf(0x40000000u) != 3u ||
		    table.select_cdf(~0u) != 3u || table.select_alias(4, 0) || table.sample({}, {0, 0, ~0u, 0}) ||
		    table.sample({}, {}, 0))
			return false;
		constexpr unsigned n = 4096, repeats = 16;
		unsigned cdf_count = 0, alias_count = 0;
		for (unsigned r = 0; r < repeats; ++r)
			for (unsigned i = 0; i < n; ++i)
			{
				const sampling::Stream key{123456789, r};
				const auto c = table.select_cdf(sampling::philox_word(key, {i}));
				const auto a = table.sample(key, {i});
				if (!c || !a || (*c != 1 && *c != 3) || (a->value != 1 && a->value != 3))
					return false;
				cdf_count += *c == 1;
				alias_count += a->value == 1;
			}
		const auto bound = std::sqrt(std::log(8 / .001) / (2 * n * repeats));
		return std::abs(double(cdf_count) / (n * repeats) - .25) < bound &&
		       std::abs(double(alias_count) / (n * repeats) - .25) < bound;
	}
} // namespace almond::math::tests
