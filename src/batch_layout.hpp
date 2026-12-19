#pragma once
#include <algorithm>

#include "almond/math/batch/detail/kernel.hpp"
namespace almond::math::batch::detail
{
	enum class Layout
	{
		conflict,
		objects,
		strided,
		dense,
		in_place
	};
	// Call after size and empty checks. Every address is derived from a checked view.
	template <class T>
	auto classify_layout(const ReadBuffer<T>& input, const WriteBuffer<T>& output, bool exact_in_place) noexcept
		-> Layout
	{
		const auto& destination = output.memory;
		const auto unit = [](std::size_t step)
		{
			return step == 1;
		};
		const bool objects = input.read_object || output.write_object;
		if (!objects && std::ranges::all_of(input.strides, unit) && std::ranges::all_of(output.strides, unit))
		{
			// All six checked spans have the same size, step and element type.
			// Compare starts without forming a one-past address.
			const auto bytes = input.size * sizeof(T);
			const auto intersects = [bytes](const MemoryRegion& a, const MemoryRegion& b)
			{
				return (a.address < b.address ? b.address - a.address : a.address - b.address) < bytes;
			};
			const auto& [x, y, z] = destination;
			if (intersects(x, y) || intersects(y, z) || intersects(x, z))
				return Layout::conflict;
			if (exact_in_place && input.channels[0] == output.channels[0] && input.channels[1] == output.channels[1] &&
			    input.channels[2] == output.channels[2])
				return Layout::in_place;
			for (const auto& source : input.memory)
				if (intersects(source, x) || intersects(source, y) || intersects(source, z))
					return Layout::conflict;
			return Layout::dense;
		}
		for (std::size_t first = 0; first < destination.size(); ++first)
		{
			for (auto second = first + 1; second < destination.size(); ++second)
			{
				if (overlaps(destination.at(first), destination.at(second)))
				{
					return Layout::conflict;
				}
			}
		}
		const bool in_place = exact_in_place && input.memory == destination;
		if (!in_place)
		{
			for (const auto& source : input.memory)
			{
				for (const auto& target : destination)
				{
					if (overlaps(source, target))
					{
						return Layout::conflict;
					}
				}
			}
		}

		return objects ? Layout::objects : Layout::strided;
	}
} // namespace almond::math::batch::detail
