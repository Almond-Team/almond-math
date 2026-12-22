#pragma once

#include <cstddef>
#include <cstdint>

namespace almond::math::tests::orbits
{
	enum class Work
	{
		fast,
		long_orbit,
		mixed
	};
	inline constexpr unsigned count = 4097, limit = 128;
	[[nodiscard]] constexpr auto early(Work w, std::size_t i) -> bool
	{
		return w == Work::fast || (w == Work::mixed && i % 4 != 0);
	}
	[[nodiscard]] constexpr auto expected(Work w) -> std::uint64_t
	{
		std::uint64_t steps = 0;
		for (unsigned i = 0; i < count; ++i)
			steps += early(w, i) ? 2 : limit;
		return steps;
	}
} // namespace almond::math::tests::orbits
