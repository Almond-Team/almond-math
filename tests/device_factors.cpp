#include "../src/spectral/device_factors.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		auto allowed(std::size_t n) -> bool
		{
			if (!n)
				return false;
			for (auto d : {2uz, 3uz, 5uz, 7uz})
				while (n % d == 0)
					n /= d;
			return n == 1;
		}
		auto possible(std::size_t n, std::size_t first, std::size_t next) -> bool
		{
			if (n == 1)
				return true;
			for (std::size_t d = 2; d <= first; d++)
				if (n % d == 0 && allowed(d) && possible(n / d, next, next))
					return true;
			return false;
		}
	} // namespace
	auto device_factors() -> bool
	{
		using namespace spectral::fft_detail;
		for (std::size_t n = 1; n < 8192; n++)
		{
			auto expected = 2 * n - 1;
			while (!allowed(expected))
				++expected;
			if (padding(n, expected) != expected || padding(n, expected - 1))
				return false;
		}
		if (padding(0, SIZE_MAX) || padding(SIZE_MAX, SIZE_MAX) || padding(SIZE_MAX / 2 + 1, SIZE_MAX) ||
		    padding(65537, SIZE_MAX) != 131220)
			return false;
		for (std::size_t n = 1; n <= 128; n++)
			for (std::size_t a = 2; a <= 10; a++)
				for (std::size_t b = 2; b <= 10; b++)
				{
					bool valid = possible(n, a, b);
					for (bool balanced : {false, true})
					{
						auto s = split(n, a, b, balanced);
						if (valid != s.has_value())
							return false;
						if (!s)
							continue;
						std::size_t product = 1;
						for (std::size_t k = 0; k < s->count; k++)
						{
							auto f = s->lengths[k];
							if (f > (k ? b : a) || !allowed(f))
								return false;
							product *= f;
						}
						if (product != n)
							return false;
						if (balanced && n > a)
							for (std::size_t d = 2; d <= a; d++)
								if (n % d == 0 && n / d <= b && s->count != 2)
									return false;
					}
				}
		auto s = split(1048576, 64, 32);
		return s && s->count > 2 && !split(11, 64, 64) && !split(64, 0, 64);
	}
} // namespace almond::math::tests
