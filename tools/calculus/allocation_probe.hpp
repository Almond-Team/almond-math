#pragma once
// Only include in one translation unit of an isolated single-threaded measurement tool.
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <new>
namespace
{
	struct alignas(std::max_align_t) Block
	{
		std::size_t size;
	};
	std::size_t live{}, peak{}, calls{};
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
