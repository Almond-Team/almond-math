#pragma once

// Include in one translation unit of the standalone, single-threaded graph probe only.
// Track requested C++ allocation sizes. The header, alignment padding, CRT overhead,
// stack and allocations bypassing these replacement operators are outside the counts.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>

namespace probe
{
	enum class Origin : std::size_t
	{
		off,
		builder,
		plan,
		context,
		operation,
		reader,
		count
	};

	struct Counters
	{
		std::size_t allocations{}, aligned{}, requested{}, frees{}, peak{}, user_allocations{}, user_bytes{};
		std::size_t operations{}, copies{}, moves{};
	};

	// Keep live allocations across stages, including releases outside the measured call.
	inline std::array<std::size_t, static_cast<std::size_t>(Origin::count)> retained{};
	inline std::size_t live{};
	inline Counters stage{};
	inline Origin origin{};

	inline auto bytes(Origin category) noexcept -> std::size_t&
	{
		return retained[static_cast<std::size_t>(category)];
	}

	struct Scope
	{
		Origin previous;
		explicit Scope(Origin category) noexcept : previous{origin}
		{
			origin = category;
		}
		~Scope()
		{
			origin = previous;
		}
		Scope(const Scope&) = delete;
		auto operator=(const Scope&) -> Scope& = delete;
	};

	struct Block
	{
		void* base;
		std::size_t size;
		Origin category;
	};

	inline auto allocate(std::size_t n, std::size_t alignment, bool aligned) -> void*
	{
		alignment = std::max(alignment, alignof(Block));
		constexpr auto limit = std::numeric_limits<std::size_t>::max() - sizeof(Block);
		if (alignment > limit || n > limit - alignment)
			throw std::bad_alloc{};
		void* base = std::malloc(n + alignment + sizeof(Block));
		if (!base)
			throw std::bad_alloc{};
		const auto address =
			(reinterpret_cast<std::uintptr_t>(base) + sizeof(Block) + alignment - 1) & ~(alignment - 1);
		::new (reinterpret_cast<void*>(address - sizeof(Block))) Block{base, n, origin};
		if (origin != Origin::off)
		{
			++stage.allocations;
			stage.aligned += aligned ? 1u : 0u;
			stage.requested += n;
			bytes(origin) += n;
			live += n;
			stage.peak = std::max(stage.peak, live);
			if (origin == Origin::operation)
			{
				++stage.user_allocations;
				stage.user_bytes += n;
			}
		}
		return reinterpret_cast<void*>(address);
	}

	inline void release(void* p) noexcept
	{
		if (!p)
			return;
		const auto* block = reinterpret_cast<const Block*>(reinterpret_cast<std::uintptr_t>(p) - sizeof(Block));
		if (block->category != Origin::off)
		{
			bytes(block->category) -= block->size;
			live -= block->size;
			if (origin != Origin::off)
				++stage.frees;
		}
		std::free(block->base);
	}
} // namespace probe

void* operator new(std::size_t n)
{
	return probe::allocate(n, __STDCPP_DEFAULT_NEW_ALIGNMENT__, false);
}
void* operator new[](std::size_t n)
{
	return ::operator new(n);
}
void* operator new(std::size_t n, std::align_val_t a)
{
	return probe::allocate(n, static_cast<std::size_t>(a), true);
}
void* operator new[](std::size_t n, std::align_val_t a)
{
	return ::operator new(n, a);
}
void operator delete(void* p) noexcept
{
	probe::release(p);
}
void operator delete[](void* p) noexcept
{
	probe::release(p);
}
void operator delete(void* p, std::size_t) noexcept
{
	probe::release(p);
}
void operator delete[](void* p, std::size_t) noexcept
{
	probe::release(p);
}
void operator delete(void* p, std::align_val_t) noexcept
{
	probe::release(p);
}
void operator delete[](void* p, std::align_val_t) noexcept
{
	probe::release(p);
}
void operator delete(void* p, std::size_t, std::align_val_t) noexcept
{
	probe::release(p);
}
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept
{
	probe::release(p);
}
