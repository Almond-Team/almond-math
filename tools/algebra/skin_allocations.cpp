#include <cstdio>

#include "../../examples/skin_batches.hpp"
#include "../calculus/allocation_probe.hpp"
auto main() -> int
{
	using namespace almond::math::examples::skin_batches;
	auto palette = prepare(0.5f);
	for (auto n : {1u, 137u, 4096u})
	{
		Mesh mesh(n);
		calls = 0;
		for (int k = 0; k < 100; ++k)
		{
			mesh.convert();
			if (!mesh.apply(palette) || mesh.output[0] != 2.f || mesh.output.back() != float(n - 1))
				return 1;
		}
		const auto count = calls;
		std::printf("n=%u repeats=100 allocations=%zu\n", n, count);
		if (count)
			return 1;
	}
}
