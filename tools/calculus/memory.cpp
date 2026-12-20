// Standalone single-threaded probe. Never link the replacement allocator into the library.
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <new>

#include "../../examples/camera_loss.hpp"

namespace
{
	struct alignas(std::max_align_t) Block
	{
		std::size_t size;
	};
	std::size_t live{}, peak{}, calls{};
	void sample(const char* label)
	{
		std::printf("%s,%zu,%zu,%zu\n", label, calls, live, peak);
		calls = 0;
		peak = live;
	}
} // namespace
auto operator new(std::size_t size) -> void*
{
	if (size > std::numeric_limits<std::size_t>::max() - sizeof(Block))
		throw std::bad_alloc{};
	auto block = static_cast<Block*>(std::malloc(sizeof(Block) + size));
	if (!block)
		throw std::bad_alloc{};
	block->size = size;
	++calls;
	live += size;
	peak = std::max(live, peak);
	return block + 1;
}
void operator delete(void* p) noexcept
{
	if (!p)
		return;
	auto block = static_cast<Block*>(p) - 1;
	live -= block->size;
	std::free(block);
}
void operator delete(void* p, std::size_t) noexcept
{
	::operator delete(p);
}
auto operator new[](std::size_t size) -> void*
{
	return ::operator new(size);
}
void operator delete[](void* p) noexcept
{
	::operator delete(p);
}
void operator delete[](void* p, std::size_t) noexcept
{
	::operator delete(p);
}
int main()
{
	namespace loss = almond::math::examples::camera_loss;
	namespace ad = almond::math::calculus;
	std::puts("stage,allocations,live,peak");
	auto x = loss::inputs();
	sample("initial");
	auto ref = loss::analytical(x);
	sample("analytical");
	if (!(loss::error(ref, loss::forward<4>(x)) < 1.e-10))
		return 1;
	sample("jet4");
	auto plan = []()
	{
		ad::reverse::Tape<double> tape;
		auto y = loss::record(tape);
		sample("record");
		auto p = tape.freeze({y});
		sample("finalize");
		return p;
	}();
	sample("release_recording");
	for (std::size_t bytes : {0, 1 << 20})
	{
		plan.set_budget(bytes);
		std::printf("budget=%zu\n", bytes);
		if (!(loss::error(ref, loss::reverse(plan, x)) < 1.e-10))
			return 2;
		sample("run");
		for (std::size_t n : {0, 3, 26, 256, 257})
		{
			auto changed = x;
			loss::update(changed, n, 0.125);
			if (!(loss::error(loss::analytical(changed), loss::reverse(plan, changed)) < 1.e-10))
				return 3;
			std::printf("%zu-", n);
			sample("update");
			if (!(loss::error(ref, loss::reverse(plan, x)) < 1.e-10))
				return 4;
			sample("restore");
		}
	}
}
