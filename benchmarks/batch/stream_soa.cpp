#include <algorithm>

#include "stream_lab.hpp"

namespace stream_lab
{
#if defined(_MSC_VER) && !defined(__clang__)
	// MSVC otherwise gates the widening multiply on AVX-512DQ.
	static constexpr auto high(Word a, Word b) noexcept -> Word
	{
		const Word lo = a & 65535u, hi = a >> 16, x = b & 65535u, y = b >> 16;
		const Word middle = hi * x + ((lo * x) >> 16);
		return hi * y + (middle >> 16) + (((middle & 65535u) + lo * y) >> 16);
	}
#endif
	void dense(PhiloxChannel channel, const Word* ids, Word* dst, std::size_t count)
	{
		constexpr std::size_t width = 32;
		alignas(64) Word x[width], y[width], z[width], t[width];
		std::size_t i = 0;
		for (; count - i >= width; i += width)
		{
			for (std::size_t j = 0; j < width; ++j)
			{
				x[j] = ids[i + j];
				y[j] = channel.step;
				z[j] = channel.dimension / 4;
				t[j] = channel.retry;
			}
			auto key = channel.key;
			for (unsigned round = 0; round < 10; ++round)
			{
				for (std::size_t j = 0; j < width; ++j)
				{
#if defined(_MSC_VER) && !defined(__clang__)
					const auto a = x[j], b = z[j];
					x[j] = high(b, 0xcd9e8d57u) ^ y[j] ^ key.seed;
					z[j] = high(a, 0xd2511f53u) ^ t[j] ^ key.replicate;
					y[j] = b * 0xcd9e8d57u;
					t[j] = a * 0xd2511f53u;
#else
					const auto a = std::uint64_t{0xd2511f53u} * x[j];
					const auto b = std::uint64_t{0xcd9e8d57u} * z[j];
					x[j] = static_cast<Word>(b >> 32) ^ y[j] ^ key.seed;
					z[j] = static_cast<Word>(a >> 32) ^ t[j] ^ key.replicate;
					y[j] = static_cast<Word>(b);
					t[j] = static_cast<Word>(a);
#endif
				}
				key.seed += 0x9e3779b9u;
				key.replicate += 0xbb67ae85u;
			}
			const Word* lanes[] = {x, y, z, t};
			std::copy_n(lanes[channel.dimension % 4], width, dst + i);
		}
		for (; i < count; ++i)
			dst[i] = channel(ids[i]);
	}
} // namespace stream_lab
