// Optional, standalone Boost.Random control for tests/cases/sobol.hpp.
#define BOOST_ALL_NO_LIB
#include <boost/random/sobol.hpp>
#include <cstdint>
#include <iostream>

auto main() -> int
{
	boost::random::sobol_engine<std::uint32_t, 32> source(32);
	for (auto i : {1u, 2u, 3u, 4u, 7u, 19u, 0x80000000u, 0xffffffffu})
	{
		source.seed(i - 1); // Boost omits the origin.
		for (unsigned j = 0; j < 32; ++j)
		{
			const auto v = source();
			if (j == 0 || j == 1 || j == 2 || j == 3 || j == 8 || j == 16 || j == 31)
				std::cout << std::hex << v << ' ';
		}
		std::cout << '\n';
	}
}
