#pragma once

#include "almond/math/sampling/philox.hpp"

namespace almond::math::tests::cases
{
	struct PhiloxVector
	{
		sampling::Block counter;
		sampling::Stream key;
		sampling::Block expected;
	};
	// Random123 tests/kat_vectors, rows philox4x32 10. Counter words precede the two key words.
	inline constexpr std::array philox_vectors{
		PhiloxVector{{}, {}, {0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u}},
		PhiloxVector{{~0u, ~0u, ~0u, ~0u}, {~0u, ~0u}, {0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu}},
		PhiloxVector{{0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u},
		             {0xa4093822u, 0x299f31d0u},
		             {0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u}}};
	static_assert(
		[]
		{
			for (auto v : philox_vectors)
				if (sampling::philox4x32_10(v.counter, v.key) != v.expected)
					return false;
			return true;
		}());
} // namespace almond::math::tests::cases
