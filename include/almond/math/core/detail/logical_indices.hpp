#pragma once

#include "almond/math/core/shape.hpp"

namespace almond::math::detail
{
	template <bool Reverse, std::size_t Rank>
	[[nodiscard]] constexpr auto advance_index(Index<Rank>& index, const Index<Rank>& extents) noexcept -> bool
	{
		for (auto axis = Rank; axis != 0; --axis)
		{
			auto& coordinate = index.at(axis - 1);
			const auto last = extents.at(axis - 1) - 1;
			if constexpr (Reverse)
			{
				if (coordinate != 0)
				{
					--coordinate;
					return true;
				}
				coordinate = last;
			}
			else
			{
				if (coordinate != last)
				{
					++coordinate;
					return true;
				}
				coordinate = 0;
			}
		}
		return false;
	}

	/// Visits lexicographic coordinates up to the first rejection by the visitor.
	template <bool Reverse = false, std::size_t Rank, typename Visitor>
	constexpr void visit_indices(const Index<Rank>& extents, Visitor visitor)
	{
		Index<Rank> index{};
		for (std::size_t axis = 0; axis < Rank; ++axis)
		{
			const auto extent = extents.at(axis);
			if (extent == 0)
			{
				return;
			}
			if constexpr (Reverse)
			{
				index.at(axis) = extent - 1;
			}
		}
		do
		{
			if (!visitor(index))
			{
				return;
			}
		}
		while (advance_index<Reverse>(index, extents));
	}
} // namespace almond::math::detail
