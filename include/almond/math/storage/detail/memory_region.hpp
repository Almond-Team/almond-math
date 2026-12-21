#pragma once
#include <cstddef>
#include <cstdint>

#include "almond/math/storage/strided_span.hpp"

namespace almond::math::storage::detail
{
	struct Region
	{
		std::uintptr_t address{};
		std::size_t step{};
		std::size_t bytes{};
		std::size_t count{};
		auto operator==(const Region&) const noexcept -> bool = default;
	};

	inline auto address(const void* ptr) noexcept -> std::uintptr_t
	{
		// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
		return reinterpret_cast<std::uintptr_t>(ptr);
	}

	template <typename T>
	[[nodiscard]] auto address_region(StridedSpan<T> span) noexcept -> Region
	{
		if (span.empty())
			return {};
		return {address(span.data()), span.size() == 1 ? 0 : span.stride() * sizeof(T), sizeof(T), span.size()};
	}

	// Input ranges arise exclusively from bounded views. A singleton never advances its stride.
	[[nodiscard]] inline auto intersects(const Region& lhs, const Region& rhs) noexcept -> bool
	{
		if (lhs.count == 0 || rhs.count == 0)
		{
			return false;
		}
		const auto lhs_last = lhs.address + ((lhs.count - 1) * lhs.step) + (lhs.bytes - 1);
		const auto rhs_last = rhs.address + ((rhs.count - 1) * rhs.step) + (rhs.bytes - 1);
		if (lhs_last < rhs.address || rhs_last < lhs.address)
		{
			return false;
		}
		// With a common period, disjoint byte ranges modulo the stride cannot meet.
		if (lhs.step != 0 && lhs.step == rhs.step)
		{
			const auto gap = lhs.address < rhs.address ? rhs.address - lhs.address : lhs.address - rhs.address;
			const auto delta = gap % lhs.step;
			const auto earlier = lhs.address < rhs.address ? lhs.bytes : rhs.bytes;
			const auto later = lhs.address < rhs.address ? rhs.bytes : lhs.bytes;
			if (delta >= earlier && lhs.step - delta >= later)
				return false;
		}
		// Compare actual object intervals, allowing disjoint strided views of the same allocation.
		std::size_t left = 0;
		std::size_t right = 0;
		while (left < lhs.count && right < rhs.count)
		{
			const auto first = lhs.address + (left * lhs.step);
			const auto second = rhs.address + (right * rhs.step);
			if ((first + lhs.bytes - 1) < second)
			{
				++left;
			}
			else if ((second + rhs.bytes - 1) < first)
			{
				++right;
			}
			else
			{
				return true;
			}
		}
		return false;
	}
} // namespace almond::math::storage::detail
