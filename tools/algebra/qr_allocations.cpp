// Isolated MSVC debug CRT probe. Never install a process hook in the library or benchmark runners.
#include <crtdbg.h>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include "almond/math/linalg/least_squares.hpp"

namespace
{
	std::size_t count{}, bytes{};
	int __cdecl observe(int operation, void*, std::size_t size, int, long, const unsigned char*, int)
	{
		if (operation == _HOOK_ALLOC || operation == _HOOK_REALLOC)
		{
			++count;
			bytes += size;
		}
		return 1;
	}
} // namespace

auto main() -> int
{
	using namespace almond::math::linalg;
	Mat<3, 2, double> matrix, rhs;
	matrix(0, 0) = matrix(1, 1) = matrix(2, 0) = matrix(2, 1) = 1;
	rhs(0, 0) = 1;
	rhs(1, 0) = 2;
	rhs(2, 0) = 4;
	rhs(0, 1) = 2;
	rhs(1, 1) = -3;
	rhs(2, 1) = -1;
	const auto factors = qr(matrix).value();
	const auto old = _CrtSetAllocHook(observe);
	auto* sample = std::malloc(32);
	std::free(sample);
	_CrtSetAllocHook(old);
	if (count == 0 || bytes < 32)
		return EXIT_FAILURE;
	for (bool reuse : {false, true})
	{
		count = bytes = 0;
		double checksum = 0;
		_CrtSetAllocHook(observe);
		for (int i = 0; i < 1000; ++i)
		{
			const auto result = reuse ? least_squares(factors, rhs) : least_squares(qr(matrix).value(), rhs);
			checksum += result.value()(0, 0);
		}
		_CrtSetAllocHook(old);
		std::printf("reuse=%d allocations=%zu bytes=%zu checksum=%.12g\n", static_cast<int>(reuse), count, bytes,
		            checksum);
		if (count != 0 || checksum < 1333 || checksum > 1334)
			return EXIT_FAILURE;
	}
}
