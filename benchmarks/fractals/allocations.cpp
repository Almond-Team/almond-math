// Isolated single-threaded diagnostic. No replacement operators in the library or timed binaries.
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <new>

#include "comparison.hpp"

namespace
{
	struct Meter
	{
		size_t count{}, bytes{}, live{}, peak{};
	};
	Meter meter;
	bool track = false;
	struct Header
	{
		void* raw;
		size_t bytes;
		bool tracked;
	};
	auto allocate(size_t n, size_t alignment) -> void*
	{
		alignment = std::max(alignment, alignof(Header));
		if (n > SIZE_MAX - alignment - sizeof(Header))
			throw std::bad_alloc{};
		auto* raw = std::malloc(n + alignment + sizeof(Header));
		if (!raw)
			throw std::bad_alloc{};
		const auto start = reinterpret_cast<std::uintptr_t>(raw) + sizeof(Header);
		auto* ptr = reinterpret_cast<void*>((start + alignment - 1) & ~(alignment - 1));
		::new (static_cast<std::byte*>(ptr) - sizeof(Header)) Header{raw, n, track};
		if (track)
		{
			++meter.count;
			meter.bytes += n;
			meter.live += n;
			meter.peak = std::max(meter.peak, meter.live);
		}
		return ptr;
	}
	void release(void* ptr) noexcept
	{
		if (!ptr)
			return;
		const auto& h = *reinterpret_cast<const Header*>(static_cast<std::byte*>(ptr) - sizeof(Header));
		if (h.tracked)
			meter.live -= h.bytes;
		std::free(h.raw);
	}
} // namespace
auto operator new(size_t n) -> void*
{
	return allocate(n, alignof(std::max_align_t));
}
auto operator new(size_t n, std::align_val_t align) -> void*
{
	return allocate(n, size_t(align));
}
void operator delete(void* ptr) noexcept
{
	release(ptr);
}
void operator delete(void* ptr, size_t) noexcept
{
	release(ptr);
}
void operator delete(void* ptr, std::align_val_t) noexcept
{
	release(ptr);
}
void operator delete(void* ptr, size_t, std::align_val_t) noexcept
{
	release(ptr);
}
auto operator new[](size_t n) -> void*
{
	return allocate(n, alignof(std::max_align_t));
}
auto operator new[](size_t n, std::align_val_t align) -> void*
{
	return allocate(n, size_t(align));
}
void operator delete[](void* ptr) noexcept
{
	release(ptr);
}
void operator delete[](void* ptr, size_t) noexcept
{
	release(ptr);
}
void operator delete[](void* ptr, std::align_val_t) noexcept
{
	release(ptr);
}
void operator delete[](void* ptr, size_t, std::align_val_t) noexcept
{
	release(ptr);
}
int main()
{
	using namespace paired_orbit;
	std::puts("case,setup_allocs,setup_bytes,setup_peak,warm_live,allocations,bytes,peak_live,retained,fixture_bytes,"
	          "seeds_bytes,prefix_bytes");
	for (unsigned i = 0; i < names.size(); ++i)
	{
		meter = {};
		track = true;
		{
			Fixture f(static_cast<Mode>(i));
			const auto setup = meter;
			f.check();
			const auto live = meter.live;
			meter = {0, 0, live, live};
			const auto value = f.evaluate();
			const auto observed = meter;
			track = false;
			if (!std::isfinite(value))
				return 1;
			std::printf("%s,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n", names[i], setup.count, setup.bytes,
			            setup.peak, live, observed.count, observed.bytes, observed.peak, observed.live, sizeof(f),
			            sizeof(f.data), f.prefix.lanes.capacity() * sizeof(f.prefix.lanes[0]));
		}
		if (meter.live != 0)
			return 2;
	}
}
