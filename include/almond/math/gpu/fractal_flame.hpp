#pragma once

#include <vector>

#include "almond/math/fractals/chain.hpp"
#include "almond/math/gpu/fractals.hpp"

namespace almond::math::gpu::fractals
{
	namespace flame = almond::math::fractals::flame;
	struct Histogram2
	{
		Word width, height, stride = 5, padding = 0;
		std::array<float, 2> origin{}, scale{1, 1};
		bool local = false;
		Word group = 64;
	};
	struct FlamePlan
	{
		std::vector<Word> words;
		Word output_words{}, clear_groups{}, groups{}, table_end{}, group = 64;
		[[nodiscard]] auto validate(Range src, Range dst, Limits limits = {}) const -> std::expected<void, Error>
		{
			if (words.empty())
				return {};
			if (words.size() < 32 || words[0] != version)
				return std::unexpected(Error::version);
			if (!limits.fp32 || !limits.storage_atomic_add || (group != 32 && group != 64) ||
			    limits.max_width < group || limits.shared_bytes < 5120 || limits.bindings < 2 ||
			    limits.push_bytes < 4 || std::max(clear_groups, groups) > limits.max_groups ||
			    !std::has_single_bit(limits.alignment))
				return std::unexpected(Error::unsupported);
			Plan plan{};
			plan.input_bytes = words.size() * 4ull;
			plan.output_bytes = output_words * 4ull;
			plan.alignment = std::max<Bytes>(limits.alignment, 4);
			plan.count = 1;
			if (plan.input_bytes > limits.max_range || plan.output_bytes > limits.max_range)
				return std::unexpected(Error::unsupported);
			if (!words[1] || !words[2] || (words[3] != 1 && words[3] != Bytes(words[2]) + 1) || words[7] > 1 ||
			    (words[7] && Bytes(words[8]) * words[9] > 256) || words[10] > output_words || table_end < 32 ||
			    table_end > words.size() || words[4] != 32 || words[5] != table_end || (table_end - 32) % 4 ||
			    Bytes(words[3]) * words[2] != (table_end - 32) / 4 || words[6] + Bytes(words[1]) * 12 != words.size() ||
			    words[14] > words[15] || words[10] < 8 + Bytes(words[1]) * 16 || words[11] < 5 || !words[8] ||
			    !words[9] || Bytes(words[8]) * words[9] > (output_words - words[10]) / words[11])
				return std::unexpected(Error::layout);
			const Bytes maps = words[2] + Bytes(words[18] != 0);
			Bytes cursor = table_end + 48 * maps;
			if (cursor > words[6] || (words[18] && words[18] != table_end + 48 * Bytes(words[2])) ||
			    groups != (Bytes(words[1]) + group - 1) / group ||
			    clear_groups != (Bytes(words[8]) * words[9] + group - 1) / group)
				return std::unexpected(Error::layout);
			for (Bytes k = 0; k < maps; ++k)
			{
				const auto i = table_end + k * 48 + 40;
				if (words[i] != cursor)
					return std::unexpected(Error::layout);
				cursor += 12 * Bytes(words[i + 1]);
			}
			if (cursor != words[6])
				return std::unexpected(Error::layout);
			return plan.validate(src, dst);
		}
	};
	[[nodiscard]] inline auto pack_variation(const flame::Variation<float>& v, Word dimension) -> std::array<Word, 12>
	{
		std::array<Word, 12> out{Word(v.kind), dimension, std::bit_cast<Word>(v.weight)};
		for (unsigned j = 0; j < 8; ++j)
			out[j + 4] = std::bit_cast<Word>(v.p[j]);
		return out;
	}
	template <size_t N>
	requires(N >= 2 && N <= 4)
	[[nodiscard]] auto prepare_flame(const flame::Series<float, N>& series,
	                                 std::span<const flame::Chain<float, N>> lanes, Word first, Word end,
	                                 Histogram2 grid) -> std::expected<FlamePlan, Error>
	{
		FlamePlan result;
		if (lanes.empty())
			return result;
		const auto n = series.selection.size();
		const auto rows = series.selection.rows();
		const Bytes cells = Bytes(grid.width) * grid.height;
		if (!cells || grid.stride < 5 || first > end || series.maps.size() != n || !n ||
		    (rows.size() != 1 && rows.size() != n + 1))
			return std::unexpected(Error::layout);
		for (unsigned k = 0; k < 2; ++k)
			if (!std::isfinite(grid.origin[k]) || !(grid.scale[k] > 0) || !std::isfinite(grid.scale[k]))
				return std::unexpected(Error::layout);
		if (cells > UINT32_MAX / grid.stride || lanes.size() > UINT32_MAX / 16 || n > UINT32_MAX / 48 ||
		    rows.size() > UINT32_MAX / (n * 4))
			return std::unexpected(Error::overflow);
		if ((grid.group != 64 && grid.group != 32) || (grid.local && cells > 256))
			return std::unexpected(Error::unsupported);
		const Bytes bins = 8 + lanes.size() * 16 + Bytes(grid.padding);
		const Bytes output = bins + cells * grid.stride;
		const Bytes table_end = 32 + n * 4 * rows.size();
		const auto map_count = n + (series.final != nullptr);
		Bytes size = table_end + 48 * map_count;
		auto map_at = [&](size_t k) -> const flame::Map<float, N>&
		{
			return k < n ? series.maps[k] : *series.final;
		};
		for (size_t k = 0; k < map_count; ++k)
		{
			const auto& m = map_at(k);
			if (!m.valid() || !flame::valid_slots(m.variations.size()))
				return std::unexpected(Error::layout);
			size += 12 * m.variations.size();
			if (size > UINT32_MAX)
				return std::unexpected(Error::overflow);
		}
		if (output > UINT32_MAX || size + 12 * lanes.size() > UINT32_MAX)
			return std::unexpected(Error::overflow);
		for (auto& c : lanes)
			if (c.stopped || c.next > first || (c.previous && *c.previous >= n) ||
			    !almond::math::detail::finite(c.point.position.coordinates()) ||
			    !(c.point.color >= 0 && c.point.color <= 1 && c.point.opacity >= 0 && c.point.opacity <= 1))
				return std::unexpected(Error::layout);
		result.table_end = Word(table_end);
		result.output_words = Word(output);
		result.group = grid.group;
		result.clear_groups = Word((cells + grid.group - 1) / grid.group);
		result.groups = Word((lanes.size() + grid.group - 1) / grid.group);
		auto& w = result.words;
		w = {1,
		     Word(lanes.size()),
		     Word(n),
		     Word(rows.size()),
		     32,
		     Word(table_end),
		     Word(size),
		     Word(grid.local),
		     grid.width,
		     grid.height,
		     Word(bins),
		     grid.stride,
		     series.key.seed,
		     series.key.replicate,
		     first,
		     end,
		     series.warmup,
		     Word(series.policy == flame::FailurePolicy::restart),
		     series.final ? Word(table_end + 48 * n) : 0,
		     0};
		w.resize(32);
		auto put = [&](size_t i, float x)
		{
			w[i] = std::bit_cast<Word>(x);
		};
		auto particle = [&](size_t offset, auto p)
		{
			for (unsigned k = 0; k < N; ++k)
				put(offset + k, p.position.coordinates()[k]);
			put(offset + 4, p.color);
			put(offset + 5, p.opacity);
		};
		particle(24, series.restart);
		for (unsigned k = 0; k < 2; ++k)
		{
			put(20 + k, grid.origin[k]);
			put(22 + k, grid.scale[k]);
		}
		for (auto& row : rows)
			for (auto bin : row.bins())
				w.insert(w.end(), bin.begin(), bin.end());
		w.resize(table_end + map_count * 48);
		for (size_t k = 0; k < map_count; ++k)
		{
			const auto& m = map_at(k);
			auto i = table_end + k * 48;
			for (auto a : {&m.before, &m.after})
			{
				for (unsigned r = 0; r < N; ++r)
				{
					for (unsigned c = 0; c < N; ++c)
						put(i + r * 4 + c, a->linear(r, c));
					put(i + 16 + r, a->translation.coordinates()[r]);
				}
				i += 20;
			}
			w[i] = Word(w.size());
			w[i + 1] = Word(m.variations.size());
			put(i + 2, m.color);
			put(i + 3, m.speed);
			put(i + 4, m.opacity);
			for (const auto& v : m.variations)
			{
				auto data = pack_variation(v, N);
				w.insert(w.end(), data.begin(), data.end());
			}
		}
		for (const auto& lane : lanes)
		{
			auto i = w.size();
			w.resize(i + 12);
			w[i] = lane.id;
			w[i + 1] = lane.previous ? Word(*lane.previous) : UINT32_MAX;
			w[i + 2] = Word(lane.next);
			particle(i + 4, lane.point);
		}
		return result;
	}
} // namespace almond::math::gpu::fractals
