#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

namespace almond::math::gpu::fractals
{
	using Word = std::uint32_t;
	using Bytes = std::uint64_t;
	inline constexpr Word version = 1, group_size = 64;
	/// All offsets and strides in the shader are in 32-bit words. XY is real followed by imaginary.
	enum class Map : Word
	{
		mandelbrot,
		julia,
		multibrot,
		multijulia,
		tricorn,
		multicorn,
		burning_ship,
		phoenix,
		rational,
		magnet,
		sine,
		cosine,
		exponential,
		hybrid,
		newton,
		halley,
		nova,
		cubic
	};
	enum class Status : Word
	{
		budget,
		converged,
		escaped,
		periodic,
		singular,
		precision_loss,
		nonfinite,
		invalid
	};
	enum class Phase : Word
	{
		clear,
		start,
		resume,
		density
	};
	enum class Access : Word
	{
		read,
		write,
		read_write
	};
	enum class Error
	{
		version,
		unsupported,
		overflow,
		short_buffer,
		overlap,
		alignment,
		layout
	};
	struct Pair
	{
		float real, imaginary;
	};
	struct Input
	{
		Map map;
		Word id, degree, channels;
		Pair z, previous, c, weight, pole, dz, dprevious, dc;
		float threshold, tolerance;
		Word reserved[10]{};
	};
	struct State
	{
		Word id;
		Status status;
		Word index, derivative_status;
		Pair z, previous, dz, dprevious;
		float minimum, maximum, smooth, potential, residual, ratio;
		Word basin, channels, transitions, version_tag;
		Word reserved[10]{};
	};
	struct Header
	{
		Word version_tag = version, count{}, first{}, limit{};
		Word stride = 32, active_offset{}, density_offset{}, bins{};
		Word width{}, height{}, second_band{}, third_band{};
		float min_x{}, min_y{}, scale_x{}, scale_y{};
	};
	static_assert(sizeof(Header) == 64 && sizeof(Input) == 128 && sizeof(State) == 128);
	static_assert(offsetof(State, z) == 16 && offsetof(State, previous) == 24 && offsetof(State, dz) == 32 &&
	              offsetof(Input, z) == 16 && offsetof(Input, previous) == 24 && offsetof(Input, c) == 32 &&
	              offsetof(Input, dz) == 56);
	struct Limits
	{
		Word max_groups = 65535, max_width = 64, bindings = 2, push_bytes = 4;
		Bytes max_range = 1ull << 27, alignment = 16;
		bool fp32 = true, storage_atomic_add = true;
		Word shared_bytes = 16384;
	};
	struct Description
	{
		Word count, first, limit;
		Word width{}, height{}, second_band{}, third_band{};
		Word schema = version;
	};
	struct Range
	{
		Word buffer;
		Bytes offset, capacity;
	};
	struct Region
	{
		Word binding;
		Bytes offset, bytes;
		Access access;
	};
	struct Pass
	{
		Phase phase;
		Word groups;
		std::array<Region, 4> regions{};
		Word uses{};
		/// A dependency on the previous pass covers all earlier shader writes.
		bool barrier{};
	};
	struct Plan
	{
		Header header;
		Bytes input_bytes{}, output_bytes{}, alignment{};
		Region states{}, active{}, density{};
		std::array<Pass, 4> passes{};
		Word count{};
		/// Input is read-only throughout. Output is resident through the last consumer.
		[[nodiscard]] auto validate(Range input, Range output, Word schema = version) const noexcept
			-> std::expected<void, Error>
		{
			if (schema != version)
				return std::unexpected(Error::version);
			if (!count)
				return {};
			if (input.capacity < input_bytes || output.capacity < output_bytes)
				return std::unexpected(Error::short_buffer);
			if (input.offset % alignment || output.offset % alignment)
				return std::unexpected(Error::alignment);
			if (input.offset > UINT64_MAX - input_bytes || output.offset > UINT64_MAX - output_bytes)
				return std::unexpected(Error::overflow);
			if (input.buffer == output.buffer && input.offset < output.offset + output_bytes &&
			    output.offset < input.offset + input_bytes)
				return std::unexpected(Error::overlap);
			return {};
		}
		[[nodiscard]] auto compatible(const Header& h) const noexcept -> bool
		{
			return h.version_tag == version && h.count == header.count && h.stride == header.stride &&
			       h.active_offset == header.active_offset && h.density_offset == header.density_offset &&
			       h.bins == header.bins && h.width == header.width && h.height == header.height &&
			       h.first <= h.limit && (h.first < h.limit) == (header.first < header.limit) &&
			       (!h.bins || h.second_band <= h.third_band);
		}
	};

	[[nodiscard]] inline auto prepare(Description d, Limits caps = {}) -> std::expected<Plan, Error>
	{
		if (d.schema != version)
			return std::unexpected(Error::version);
		if (d.first > d.limit || (!d.width != !d.height) || d.second_band > d.third_band)
			return std::unexpected(Error::layout);
		Plan p{};
		if (!d.count)
			return p;
		if (!caps.fp32 || !caps.storage_atomic_add || caps.bindings < 2 || caps.push_bytes < 4 ||
		    caps.max_width < group_size || !std::has_single_bit(caps.alignment))
			return std::unexpected(Error::unsupported);
		const Bytes n = d.count;
		const Bytes cells = Bytes{d.width} * d.height;
		const Bytes state_words = n * 32, active_words = n + 1;
		if (cells > UINT32_MAX / 3)
			return std::unexpected(Error::overflow);
		const Bytes bins = cells * 3;
		const Bytes words = state_words + active_words + bins + 1;
		if (words > UINT32_MAX || 16 + state_words > UINT32_MAX)
			return std::unexpected(Error::overflow);
		p.input_bytes = sizeof(Header) + n * sizeof(Input);
		p.output_bytes = words * 4;
		p.alignment = std::max<Bytes>(4, caps.alignment);
		if (p.input_bytes > caps.max_range || p.output_bytes > caps.max_range)
			return std::unexpected(Error::unsupported);
		p.header = {version,
		            d.count,
		            d.first,
		            d.limit,
		            32,
		            Word(state_words),
		            Word(state_words + active_words),
		            Word(bins),
		            d.width,
		            d.height,
		            d.second_band,
		            d.third_band};
		const Region inputs{0, 0, p.input_bytes, Access::read};
		p.states = {1, 0, state_words * 4, Access::read_write};
		p.active = {1, state_words * 4, active_words * 4, Access::read_write};
		p.density = {1, p.active.offset + p.active.bytes, (bins + 1) * 4, Access::read_write};
		const auto groups = [](Bytes items)
		{
			return Word((items + group_size - 1) / group_size);
		};
		const auto width = groups(n);
		const auto reset = groups(std::max(active_words, bins + 1));
		if (std::max(width, reset) > caps.max_groups)
			return std::unexpected(Error::unsupported);
		p.passes[p.count++] = {Phase::clear, reset, {inputs, p.active, p.density}, 3, false};
		p.passes[p.count++] = {Phase::start, width, {inputs, p.states, p.active}, 3, true};
		if (d.first < d.limit)
			p.passes[p.count++] = {Phase::resume, width, {inputs, p.states, p.active}, 3, true};
		if (bins)
			p.passes[p.count++] = {Phase::density, width, {inputs, p.states, p.density}, 3, true};
		return p;
	}
} // namespace almond::math::gpu::fractals
