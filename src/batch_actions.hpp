#pragma once
#include "almond/math/batch/prepared.hpp"
namespace almond::math::batch::detail
{
	template <typename T>
	auto region(std::span<T> view) noexcept
	{
		return address_region(*StridedSpan<T>::make(view, view.size()));
	}
	template <typename T, std::size_t N>
	auto validate(const ReadBuffer<T, N>& in, const WriteBuffer<T, N>& out, std::span<LaneStatus> status,
	              bool same_frame, std::span<const MemoryRegion> extra = {}) noexcept -> std::expected<void, BatchError>
	{
		if (in.size != out.size || out.size != status.size())
			return std::unexpected(BatchError{BatchErrorKind::size_mismatch});
		const auto s = region(status);
		const auto conflict = std::unexpected(BatchError{BatchErrorKind::overlap});
		const bool identical = same_frame && in.memory == out.memory;
		for (const auto& r : extra)
			if (overlaps(s, r))
				return conflict;
		for (std::size_t i = 0; i < N; ++i)
		{
			const auto& dest = out.memory.at(i);
			if (overlaps(s, dest) || overlaps(s, in.memory.at(i)))
				return conflict;
			for (const auto& r : extra)
				if (overlaps(dest, r))
					return conflict;
			for (std::size_t j = 0; j < N; ++j)
			{
				if (j < i && overlaps(dest, out.memory.at(j)))
					return conflict;
				if (!identical && overlaps(dest, in.memory.at(j)))
					return conflict;
			}
		}
		return {};
	}
	template <typename T, std::size_t N>
	auto load_item(const ReadBuffer<T, N>& input, std::size_t i) noexcept
	{
		if (input.read_object)
			return input.read_object(input.context, i);
		std::array<T, N> x{};
		for (std::size_t j = 0; j < N; ++j)
			x.at(j) = input.channels.at(j)[i * input.strides.at(j)];
		return x;
	}
	template <typename T, std::size_t N>
	void store_item(const WriteBuffer<T, N>& output, std::size_t i, const std::array<T, N>& x) noexcept
	{
		if (output.write_object)
			return output.write_object(output.context, i, x);
		for (std::size_t j = 0; j < N; ++j)
			output.channels.at(j)[i * output.strides.at(j)] = x.at(j);
	}
	inline auto valid_values(const auto& values) noexcept -> bool
	{
		return std::ranges::all_of(values,
		                           [](auto x)
		                           {
									   return std::isfinite(x);
								   });
	}
} // namespace almond::math::batch::detail
