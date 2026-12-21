#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <memory_resource>
#include <span>

namespace almond::math::tests::numerical
{
	inline constexpr std::array<double, 4> samples{-2., -1., 1., 2.};
	inline constexpr std::array<float, 3> cancellation{0x1p24f, 1.f, -0x1p24f};

	struct Counts
	{
		std::size_t calls{}, additions{}, multiplications{}, divisions{}, allocations{}, bytes{}, live{}, peak{};
	};

	/// Account only for allocations routed to this resource, including simultaneously live blocks.
	class Workspace final : public std::pmr::memory_resource
	{
	public:
		explicit Workspace(Counts& counts,
		                   std::pmr::memory_resource* upstream = std::pmr::new_delete_resource()) noexcept
			: counts_(counts), upstream_(upstream)
		{}

	private:
		auto do_allocate(std::size_t bytes, std::size_t alignment) -> void* override
		{
			auto* p = upstream_->allocate(bytes, alignment);
			++counts_.allocations;
			counts_.bytes += bytes;
			counts_.live += bytes;
			counts_.peak = std::max(counts_.peak, counts_.live);
			return p;
		}
		void do_deallocate(void* p, std::size_t bytes, std::size_t alignment) override
		{
			upstream_->deallocate(p, bytes, alignment);
			counts_.live -= bytes;
		}
		auto do_is_equal(const std::pmr::memory_resource& other) const noexcept -> bool override
		{
			return this == &other;
		}
		Counts& counts_;
		std::pmr::memory_resource* upstream_;
	};

	/// The timed specialization has neither a counter parameter nor a branch on a runtime switch.
	struct Unobserved {};
	template <class Observer = Unobserved>
	requires(std::same_as<Observer, Unobserved> || std::same_as<Observer, Counts*>)
	constexpr auto squared_norm(std::span<const double> input, Observer observer = {}) noexcept -> double
	{
		double sum{};
		for (double value : input)
		{
			if constexpr (std::same_as<Observer, Counts*>)
			{
				++observer->calls;
				++observer->multiplications;
				++observer->additions;
			}
			sum += value * value;
		}
		return sum;
	}

	inline auto observe() -> Counts
	{
		Counts counts{};
		Workspace workspace{counts};
		std::pmr::polymorphic_allocator<double> allocator{&workspace};
		auto* data = allocator.allocate(samples.size());
		std::ranges::copy(samples, data);
		const auto value = squared_norm({data, samples.size()}, &counts);
		allocator.deallocate(data, samples.size());
		return value == 10. ? counts : Counts{};
	}
	inline auto valid(Counts c) noexcept -> bool
	{
		return c.calls == 4 && c.additions == 4 && c.multiplications == 4 && c.divisions == 0 && c.allocations == 1 &&
		       c.bytes == 4 * sizeof(double) && c.peak == c.bytes && c.live == 0;
	}
} // namespace almond::math::tests::numerical
