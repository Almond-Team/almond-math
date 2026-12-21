#pragma once

#include <bit>

#include "almond/math/sampling/philox.hpp"

namespace almond::math::sampling
{
	inline constexpr Word sobol_dimensions_v1 = 32;

	namespace joe_kuo
	{
		// Joe-Kuo D(6) parameters from Boost.Random 1.89.0, Copyright Justinas Vygintas Daugmaudis 2010-2018.
		// Distributed under the Boost Software License 1.0, see third_party/sobol/LICENSE_1_0.txt.
		struct Parameters
		{
			Word polynomial, packed;
		};
		// m_j occupies j bits at offset j*(j-1)/2, for j=1..7.
		inline constexpr std::array<Parameters, sobol_dimensions_v1> parameters{
			{{0u, 0u},           {3u, 1u},           {7u, 7u},           {11u, 15u},         {13u, 11u},
			 {19u, 219u},        {25u, 879u},        {37u, 17771u},      {41u, 5483u},       {47u, 20219u},
			 {55u, 1131u},       {59u, 11467u},      {61u, 32111u},      {67u, 1613407u},    {91u, 710603u},
			 {97u, 1634127u},    {103u, 171979u},    {109u, 833487u},    {115u, 2018667u},   {131u, 216522495u},
			 {137u, 145209215u}, {143u, 133275483u}, {145u, 111969903u}, {157u, 225552207u}, {167u, 67038543u},
			 {171u, 129289963u}, {185u, 145132783u}, {191u, 2721659u},   {193u, 124368255u}, {203u, 86959707u},
			 {211u, 115400559u}, {213u, 37598463u}}};
		consteval auto expand()
		{
			std::array<std::array<Word, 32>, sobol_dimensions_v1> table{};
			for (unsigned j = 0; j < 32; ++j)
				table[0][j] = 0x80000000u >> j;
			for (std::size_t d = 1; d < table.size(); ++d)
			{
				auto& row = table[d];
				auto [p, packed] = parameters[d];
				const auto degree = static_cast<unsigned>(std::bit_width(p) - 1);
				for (unsigned j = 0; j < degree; ++j)
				{
					row[j] = packed << (31 - j);
					packed >>= j + 1;
				}
				for (unsigned j = degree; j < 32; ++j)
				{
					auto v = row[j - degree];
					v ^= v >> degree;
					for (unsigned k = 1; k < degree; ++k)
						if ((p >> (degree - k)) & 1u)
							v ^= row[j - k];
					row[j] = v;
				}
			}
			return table;
		}
		inline constexpr auto directions = expand();
	} // namespace joe_kuo

	[[nodiscard]] constexpr auto sobol_word(Word sample, Word dimension) noexcept -> std::expected<Word, NumericError>
	{
		if (dimension >= sobol_dimensions_v1)
			return std::unexpected(NumericError::out_of_range);
		Word result = 0;
		for (auto bits = sample ^ (sample >> 1); bits; bits &= bits - 1)
			result ^= joe_kuo::directions[dimension][static_cast<unsigned>(std::countr_zero(bits))];
		return result;
	}

	/// Unit lower triangular binary scramble followed by a digital shift. Fixed across an entire replicate.
	[[nodiscard]] constexpr auto scrambled_sobol(Word sample, Word dimension, Stream key) noexcept
		-> std::expected<Word, NumericError>
	{
		auto word = sobol_word(sample, dimension);
		if (!word)
			return std::unexpected(word.error());
		const auto mask = philox4x32_10({dimension, 0x534f424cu, 0, 0}, key);
		auto x = *word;
		x ^= (x >> 1) & mask[0];
		x ^= (x >> 5) & mask[1];
		x ^= (x >> 11) & mask[2];
		return x ^ mask[3];
	}
} // namespace almond::math::sampling
