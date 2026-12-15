#include <algorithm>
#include <cstddef>

#include "almond/math/batch/detail/kernel.hpp"

namespace almond::math::batch::detail
{
	auto overlaps(const MemoryRegion& lhs, const MemoryRegion& rhs) noexcept -> bool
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

	namespace
	{
		template <typename T>
		auto transformed(const AffineCoefficients<T>& map, T x, T y, T z) noexcept -> std::array<T, 3>
		{
			const auto& a = map.linear;
			const auto& t = map.translation;
			return {
				(a.at(0) * x) + (a.at(3) * y) + (a.at(6) * z) + t.at(0),
				(a.at(1) * x) + (a.at(4) * y) + (a.at(7) * z) + t.at(1),
				(a.at(2) * x) + (a.at(5) * y) + (a.at(8) * z) + t.at(2),
			};
		}

		template <bool Contiguous, typename T>
		void transform_channels(const ReadBuffer<T>& input, const WriteBuffer<T>& output,
		                        const AffineCoefficients<T>& map) noexcept
		{
			const auto [src_x, src_y, src_z] = input.channels;
			const auto [dst_x, dst_y, dst_z] = output.channels;
			const auto [sx, sy, sz] = input.strides;
			const auto [dx, dy, dz] = output.strides;
			// All source and destination positions were checked when constructing the strided views.
			// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access,cppcoreguidelines-pro-bounds-pointer-arithmetic)
			for (std::size_t index = 0; index < input.size; ++index)
			{
				const auto [x, y, z] =
					transformed(map, src_x[Contiguous ? index : index * sx], src_y[Contiguous ? index : index * sy],
					            src_z[Contiguous ? index : index * sz]);
				dst_x[Contiguous ? index : index * dx] = x;
				dst_y[Contiguous ? index : index * dy] = y;
				dst_z[Contiguous ? index : index * dz] = z;
			}
			// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access,cppcoreguidelines-pro-bounds-pointer-arithmetic)
		}

		template <typename T>
		void transform_objects(const ReadBuffer<T>& input, const WriteBuffer<T>& output,
		                       const AffineCoefficients<T>& map) noexcept
		{
			// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access,cppcoreguidelines-pro-bounds-pointer-arithmetic)
			for (std::size_t index = 0; index < input.size; ++index)
			{
				const auto [x, y, z] = input.read_object != nullptr ?
				                           input.read_object(input.context, index) :
				                           std::array{input.channels.at(0)[index * input.strides.at(0)],
				                                      input.channels.at(1)[index * input.strides.at(1)],
				                                      input.channels.at(2)[index * input.strides.at(2)]};
				const auto result = transformed(map, x, y, z);
				if (output.write_object != nullptr)
				{
					output.write_object(output.context, index, result);
				}
				else
				{
					for (std::size_t axis = 0; axis < result.size(); ++axis)
					{
						output.channels.at(axis)[index * output.strides.at(axis)] = result.at(axis);
					}
				}
			}
			// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access,cppcoreguidelines-pro-bounds-pointer-arithmetic)
		}
	} // namespace

	template <almond::math::detail::SupportedCoefficient T>
	auto execute(const ReadBuffer<T>& input, const WriteBuffer<T>& output, const AffineCoefficients<T>& transform,
	             bool exact_in_place) noexcept -> std::expected<void, BatchError>
	{
		if (input.size != output.size)
		{
			return std::unexpected(BatchError{BatchErrorKind::size_mismatch});
		}
		if (input.size == 0)
		{
			return {};
		}
		const auto& destination = output.memory;
		for (std::size_t first = 0; first < destination.size(); ++first)
		{
			for (auto second = first + 1; second < destination.size(); ++second)
			{
				if (overlaps(destination.at(first), destination.at(second)))
				{
					return std::unexpected(BatchError{BatchErrorKind::overlap});
				}
			}
		}
		if (!(exact_in_place && input.memory == destination))
		{
			for (const auto& source : input.memory)
			{
				for (const auto& target : destination)
				{
					if (overlaps(source, target))
					{
						return std::unexpected(BatchError{BatchErrorKind::overlap});
					}
				}
			}
		}
		if (input.read_object != nullptr || output.write_object != nullptr)
		{
			transform_objects(input, output, transform);
		}
		else
		{
			const auto unit = [](std::size_t stride)
			{
				return stride == 1;
			};
			if (std::ranges::all_of(input.strides, unit) && std::ranges::all_of(output.strides, unit))
			{
				transform_channels<true>(input, output, transform);
			}
			else
			{
				transform_channels<false>(input, output, transform);
			}
		}
		return {};
	}

	template auto execute(const ReadBuffer<float>&, const WriteBuffer<float>&, const AffineCoefficients<float>&,
	                      bool) noexcept -> std::expected<void, BatchError>;
	template auto execute(const ReadBuffer<double>&, const WriteBuffer<double>&, const AffineCoefficients<double>&,
	                      bool) noexcept -> std::expected<void, BatchError>;
} // namespace almond::math::batch::detail
