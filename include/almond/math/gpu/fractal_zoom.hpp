#pragma once

#include <cmath>
#include <cstring>
#include <vector>

#include "almond/math/gpu/fractals.hpp"

namespace almond::math::gpu::fractals
{
	struct ZoomInput
	{
		Word id, base, length, limit;
		Pair dz, dc;
	};
	struct ZoomOutput
	{
		Word id, decision, index;
		float trap;
		Pair z, dz;
	};
	static_assert(sizeof(ZoomInput) == 32 && sizeof(ZoomOutput) == 32 && offsetof(ZoomInput, dz) == 16 &&
	              offsetof(ZoomOutput, z) == 16);
	struct ZoomPlan
	{
		std::vector<Word> words;
		Word groups{};
		Bytes output_bytes{}, alignment{};
		[[nodiscard]] auto validate(Range in, Range out) const -> std::expected<void, Error>
		{
			Plan plan{};
			plan.count = groups;
			plan.input_bytes = words.size() * 4;
			plan.output_bytes = output_bytes;
			plan.alignment = alignment;
			if (groups && (words.size() < 4 || words[2] != words.size() || words[1] * Bytes{32} != output_bytes))
				return std::unexpected(Error::layout);
			return plan.validate(in, out, groups ? words[0] : version);
		}
	};
	inline auto prepare_zoom(std::span<const ZoomInput> samples, std::span<const Pair> table, Limits caps = {})
		-> std::expected<ZoomPlan, Error>
	{
		ZoomPlan p{};
		if (samples.empty())
			return p;
		if (!caps.fp32 || caps.bindings < 2 || caps.push_bytes < 4 || caps.max_width < 64 || !caps.alignment)
			return std::unexpected(Error::layout);
		auto n = samples.size();
		if (n > UINT32_MAX / 8 || table.size() > UINT32_MAX / 2 || 4 + n * 8 + table.size() * 2 > UINT32_MAX ||
		    (n + 63) / 64 > caps.max_groups)
			return std::unexpected(Error::overflow);
		auto words = 4 + 8 * n + 2 * table.size();
		if (words * 4 > caps.max_range || n * 32 > caps.max_range)
			return std::unexpected(Error::short_buffer);
		for (auto s : samples)
			if (!s.length || s.base >= table.size() || s.length > table.size() - s.base)
				return std::unexpected(Error::layout);
		p.words.resize(words);
		p.words[0] = version;
		p.words[1] = Word(n);
		p.words[2] = Word(words);
		p.words[3] = Word(4 + 8 * n);
		std::memcpy(p.words.data() + 4, samples.data(), samples.size_bytes());
		std::memcpy(p.words.data() + p.words[3], table.data(), table.size_bytes());
		p.output_bytes = n * 32;
		p.groups = Word((n + 63) / 64);
		p.alignment = caps.alignment;
		return p;
	}
} // namespace almond::math::gpu::fractals
