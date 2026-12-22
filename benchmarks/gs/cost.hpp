#pragma once
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <memory_resource>

namespace gs_bench
{
	struct Work
	{
		std::size_t rows{}, operations{}, read_bytes{}, written_bytes{};
	};
	struct Meter final : std::pmr::memory_resource
	{
		std::size_t calls{}, live{}, peak{}, allocated{};

	private:
		void* do_allocate(size_t size, size_t align) override
		{
			auto* p = std::pmr::new_delete_resource()->allocate(size, align);
			calls++;
			allocated += size;
			live += size;
			peak = std::max(peak, live);
			return p;
		}
		void do_deallocate(void* p, size_t size, size_t align) override
		{
			std::pmr::new_delete_resource()->deallocate(p, size, align);
			live -= size;
		}
		bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override
		{
			return this == &other;
		}
	};
	template <class Op>
	auto elapsed_ns(Op op)
	{
		auto start = std::chrono::steady_clock::now();
		op();
		return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
	}
} // namespace gs_bench
