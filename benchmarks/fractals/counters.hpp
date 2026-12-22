#pragma once
#include <algorithm>
#include <cstddef>
#include <memory_resource>
namespace almond::math::measure
{
	struct Counters
	{
		std::size_t allocations{}, requested{}, peak{}, copies{}, steps{};
	};
	// Single-threaded stage counter for buffers that explicitly use this resource.
	// Peak includes the bytes retained when a stage starts.
	class Resource final : public std::pmr::memory_resource
	{
	public:
		Counters stage{};
		void next() noexcept
		{
			stage = {};
			stage.peak = live_;
		}
		[[nodiscard]] auto live() const noexcept -> std::size_t
		{
			return live_;
		}

	private:
		std::size_t live_{};
		auto do_allocate(std::size_t bytes, std::size_t align) -> void* override
		{
			auto* p = std::pmr::new_delete_resource()->allocate(bytes, align);
			++stage.allocations;
			stage.requested += bytes;
			live_ += bytes;
			stage.peak = std::max(live_, stage.peak);
			return p;
		}
		void do_deallocate(void* p, std::size_t bytes, std::size_t align) override
		{
			live_ -= bytes;
			std::pmr::new_delete_resource()->deallocate(p, bytes, align);
		}
		auto do_is_equal(const std::pmr::memory_resource& other) const noexcept -> bool override
		{
			return this == &other;
		}
	};
} // namespace almond::math::measure
