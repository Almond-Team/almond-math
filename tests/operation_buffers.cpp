#include <array>
#include <limits>

#include "almond/math/storage/operation_buffers.hpp"

namespace almond::math::tests
{
	auto operation_buffers() -> bool
	{
		using namespace storage;
		constexpr auto exact = Placement::allow_exact;
		constexpr auto separate = Placement::separate;
		constexpr auto limit = std::numeric_limits<std::size_t>::max();
		static_assert(!Workspace::for_elements<double>(limit));
		const auto work = *Workspace::for_elements<double>(2);
		alignas(double) std::array<std::byte, 17> scratch{};
		std::array<float, 16> data{};
		auto all = std::span{data};
		const auto empty = *StridedSpan<float>::make(all, 0, limit);
		const auto odd = *StridedSpan<float>::make(all.subspan(1), 8, 2);
		const auto even = *StridedSpan<float>::make(all, 8, 2);
		const auto src = *StridedSpan<const float>::make(std::span<const float>{data}, 8, 2);
		if (!validate_buffers(src, odd, separate, work, scratch) || !validate_buffers(src, even, exact) ||
		    validate_buffers(src, even, separate) || !validate_buffers(empty, empty, separate, work) ||
		    validate_buffers(empty, odd, separate) || StridedSpan<float>::make(all, 2, limit) ||
		    MatrixView<float>::make(all, 3, 5, 0, 1) || TensorView<float, 2>::make(all, {2, 3}, {limit, 1}))
			return false;
		if (validate_buffers(src, odd, separate, work, std::span{scratch}.first(15)) ||
		    validate_buffers(src, odd, separate, work, std::span{scratch}.subspan(1)) ||
		    validate_buffers(src, odd, separate, work, std::as_writable_bytes(all)) ||
		    validate_buffers(src, odd, separate, Workspace{1, 3}, scratch))
			return false;

		const auto input = *MatrixView<const float>::make(std::span<const float>{data}, 2, 3, 8, 2);
		const auto bands = *TensorView<float, 2>::make(all.subspan(1), {2, 3}, {8, 2});
		const auto partial = *TensorView<float, 2>::make(all.subspan(2), {2, 3}, {8, 2});
		const auto same = *TensorView<float, 2>::make(all, {2, 3}, {8, 2});
		if (!validate_buffers(input, bands, separate) || !validate_buffers(input, same, exact) ||
		    validate_buffers(input, *TensorView<float, 2>::make(all, {2, 3}, {1, 2}), exact))
			return false;
		const auto before = data;
		auto execute = [&](auto output)
		{
			const auto checked = validate_buffers(input, output, exact);
			if (checked)
				output.at({0, 0}) = 1;
			return checked;
		};
		return execute(partial) == std::unexpected(BufferError::overlap) && data == before && execute(bands) &&
		       data.at(1) == 1;
	}
} // namespace almond::math::tests
