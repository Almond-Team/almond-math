#pragma once

#include <array>
#include <cmath>
#include <cstdint>

namespace almond::math::tests::cases
{
	/// Original 16x16 toroidal void-and-cluster rank fixture, used only in conformance tests.
	inline auto blue_tile() -> std::array<std::uint8_t, 256>
	{
		std::array<bool, 256> sites{};
		std::array<std::uint8_t, 256> ranks{};
		std::array<double, 256> energy{};
		auto update = [&](int i, bool state)
		{
			sites.at(i) = state;
			for (int j = 0; j < 256; ++j)
			{
				int x = std::abs(i % 16 - j % 16), y = std::abs(i / 16 - j / 16);
				x = std::min(x, 16 - x);
				y = std::min(y, 16 - y);
				energy.at(j) += (state ? 1. : -1.) * std::exp(-(x * x + y * y) / (2. * 1.5 * 1.5));
			}
		};
		auto choose = [&](bool cluster)
		{
			int winner = -1;
			for (int j = 0; j < 256; ++j)
				if (sites[j] == cluster &&
				    (winner < 0 || (cluster ? energy[j] > energy[winner] : energy[j] < energy[winner])))
					winner = j;
			return winner;
		};
		for (int k = 0; k < 32; ++k)
			update((k * 73 + 11) % 256, true);
		for (int k = 0; k < 1024; ++k)
		{
			int c = choose(true);
			update(c, false);
			int v = choose(false);
			update(v, true);
			if (c == v)
				break;
		}
		auto initial = sites;
		for (int rank = 31; rank >= 0; --rank)
		{
			const int c = choose(true);
			ranks[c] = static_cast<std::uint8_t>(rank);
			update(c, false);
		}
		for (int k = 0; k < 256; ++k)
			if (initial[k])
				update(k, true);
		for (int rank = 32; rank < 256; ++rank)
		{
			const int v = choose(false);
			ranks[v] = static_cast<std::uint8_t>(rank);
			update(v, true);
		}
		return ranks;
	}
} // namespace almond::math::tests::cases
