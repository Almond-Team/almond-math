#pragma once

#include <limits>

#include "almond/math/sampling.hpp"

namespace almond::math::sampling
{
	struct Stream
	{
		Word seed{}, replicate{};
	};
	struct Address
	{
		Word sample{}, step{}, dimension{}, retry{};
	};
	using Block = std::array<Word, 4>;

	[[nodiscard]] constexpr auto philox4x32_10(Block counter, Stream key) noexcept -> Block
	{
		for (unsigned round = 0; round < 10; ++round)
		{
			const auto x = std::uint64_t{0xd2511f53u} * counter[0];
			const auto z = std::uint64_t{0xcd9e8d57u} * counter[2];
			counter = {static_cast<Word>(z >> 32) ^ counter[1] ^ key.seed, static_cast<Word>(z),
			           static_cast<Word>(x >> 32) ^ counter[3] ^ key.replicate, static_cast<Word>(x)};
			key.seed += 0x9e3779b9u;
			key.replicate += 0xbb67ae85u;
		}
		return counter;
	}

	[[nodiscard]] constexpr auto philox_block(Stream key, Address at) noexcept -> Block
	{
		return philox4x32_10({at.sample, at.step, at.dimension / 4, at.retry}, key);
	}

	[[nodiscard]] constexpr auto philox_word(Stream key, Address at) noexcept -> Word
	{
		return philox_block(key, at)[at.dimension % 4];
	}

	[[nodiscard]] constexpr auto contains_range(Word first, std::uint64_t count) noexcept -> bool
	{
		return count <= (std::uint64_t{1} << 32) - first;
	}

	[[nodiscard]] constexpr auto open_unit_interval(Word x) noexcept -> float
	{
		return (static_cast<float>(x >> 9) + .5f) * 0x1p-23f;
	}

	enum class DrawError : Word
	{
		invalid_bound = 1,
		range_overflow = 2,
		exhausted = 3
	};

	struct IntegerDraw
	{
		Word value, attempts;
	};

	// Skip the incomplete residue classes at the start of the 32-bit range.
	[[nodiscard]] constexpr auto uniform_below(Stream key, Address at, Word bound, Word attempts) noexcept
		-> std::expected<IntegerDraw, DrawError>
	{
		if (bound == 0)
			return std::unexpected(DrawError::invalid_bound);
		if (!contains_range(at.retry, attempts))
			return std::unexpected(DrawError::range_overflow);
		const Word skip = (Word{0} - bound) % bound;
		for (Word i = 0; i < attempts; ++i)
		{
			const Word x = philox_word(key, {at.sample, at.step, at.dimension, at.retry + i});
			if (x >= skip)
				return IntegerDraw{x % bound, i + 1};
		}
		return std::unexpected(DrawError::exhausted);
	}
} // namespace almond::math::sampling
