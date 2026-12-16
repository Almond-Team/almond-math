#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <span>

#include "almond/math/core/numeric_error.hpp"

namespace almond::math::sampling
{
	using Word = std::uint32_t;
	struct Key
	{
		Word seed, sample, iteration, dimension;
	};
	[[nodiscard]] constexpr auto hash32_v1(Word x) noexcept -> Word
	{
		x = (x ^ (x >> 16)) * 0x85ebca6bu;
		x = (x ^ (x >> 13)) * 0xc2b2ae35u;
		return x ^ (x >> 16);
	}
	[[nodiscard]] constexpr auto sample_word(Key key) noexcept -> Word
	{
		Word h = 0x9e3779b9u;
		for (auto x : {key.seed, key.sample, key.iteration, key.dimension})
			h = hash32_v1(h ^ x);
		return h;
	}
	[[nodiscard]] constexpr auto unit_interval(Word x) noexcept -> float
	{
		return static_cast<float>(x >> 8) * 0x1p-24f;
	}
	[[nodiscard]] constexpr auto radical_inverse(Word index, Word base) noexcept -> std::expected<float, NumericError>
	{
		if (base < 2)
			return std::unexpected(NumericError::invalid_argument);
		double r = 0, place = 1.;
		while (index)
		{
			place /= base;
			r += place * (index % base);
			index /= base;
		}
		return std::min(static_cast<float>(r), 0x1.fffffep-1f);
	}
	[[nodiscard]] constexpr auto hammersley(Word i, Word n) noexcept
		-> std::expected<std::array<float, 2>, NumericError>
	{
		if (i >= n)
			return std::unexpected(NumericError::invalid_argument);
		return std::array{std::min(static_cast<float>(double(i) / n), 0x1.fffffep-1f), *radical_inverse(i, 2)};
	}
	[[nodiscard]] constexpr auto halton2(Word i) noexcept -> std::array<float, 2>
	{
		return {*radical_inverse(i, 2), *radical_inverse(i, 3)};
	}
	[[nodiscard]] constexpr auto halton3(Word i) noexcept -> std::array<float, 3>
	{
		return {*radical_inverse(i, 2), *radical_inverse(i, 3), *radical_inverse(i, 5)};
	}
	[[nodiscard]] constexpr auto sobol_words(Word i) noexcept -> std::array<Word, 2>
	{
		Word x = 0, y = 0, d = 0x80000000u;
		for (Word g = i ^ (i >> 1), a = d; g; g >>= 1, a >>= 1)
		{
			if (g & 1)
			{
				x ^= a;
				y ^= d;
			}
			d ^= d >> 1;
		}
		return {x, y};
	}
	[[nodiscard]] constexpr auto sobol2(Word i) noexcept -> std::array<float, 2>
	{
		auto [x, y] = sobol_words(i);
		return {unit_interval(x), unit_interval(y)};
	}
	[[nodiscard]] constexpr auto blue_address(std::array<Word, 3> shape, std::array<Word, 3> index,
	                                          std::size_t bytes) noexcept -> std::expected<std::size_t, NumericError>
	{
		auto [w, h, l] = shape;
		auto [x, y, p] = index;
		if (!w || !h || !l)
			return std::unexpected(NumericError::invalid_argument);
		if (bytes / w / h < l)
			return std::unexpected(NumericError::out_of_range);
		return x % w + std::size_t(w) * (y % h + std::size_t(h) * (p % l));
	}
	[[nodiscard]] constexpr auto blue_noise(std::span<const std::uint8_t> data, std::array<Word, 3> shape,
	                                        std::array<Word, 3> index) noexcept -> std::expected<float, NumericError>
	{
		auto i = blue_address(shape, index, data.size());
		if (!i)
			return std::unexpected(i.error());
		return (static_cast<float>(data[*i]) + .5f) / 256.f;
	}
} // namespace almond::math::sampling
