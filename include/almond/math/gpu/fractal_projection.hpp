#pragma once

#include <bit>
#include <cstdint>

#include "almond/math/geometry/rectangular_frame.hpp"

namespace almond::math::gpu::fractals
{
	enum class AxisOperation : std::uint32_t
	{
		project,
		embed
	};
	enum class Major
	{
		row,
		column
	};

	/// One shared frame, followed by records of one ID and eight binary32 components.
	struct AxisMap
	{
		static constexpr std::uint32_t header = 112, input = 9, output = 10;
		std::array<std::uint32_t, header> words{};

		template <std::size_t N, std::size_t K, class A, class B>
		requires(N <= 8)
		static auto pack(const geometry::RectangularFrame<float, N, K, A, B>& frame, AxisOperation op, Major major,
		                 bool point = true) -> AxisMap
		{
			AxisMap result;
			auto& w = result.words;
			w.fill(0x7fc0abcd);
			w[0] = 1;
			const bool embed = op == AxisOperation::embed;
			w[1] = static_cast<std::uint32_t>(embed ? frame.ambient() : frame.local());
			w[2] = static_cast<std::uint32_t>(embed ? frame.local() : frame.ambient());
			w[3] = major == Major::row ? 12 : 1;
			w[4] = major == Major::row ? 1 : 12;
			w[5] = static_cast<std::uint32_t>(op);
			w[6] = input;
			w[7] = output;
			for (std::size_t i = 0; i < frame.ambient(); ++i)
				w[8 + i] = std::bit_cast<std::uint32_t>(point ? frame.origin().coordinates()[i] : 0.f);
			for (unsigned r = 0; r < w[1]; ++r)
				for (unsigned c = 0; c < w[2]; ++c)
					w[16 + r * w[3] + c * w[4]] =
						std::bit_cast<std::uint32_t>(embed ? frame.embedding()(r, c) : frame.projection()(r, c));
			return result;
		}
		[[nodiscard]] auto fits(std::size_t count, std::size_t src, std::size_t dst) const -> bool
		{
			return count <= (UINT32_MAX - header) / input && count <= UINT32_MAX / output &&
			       src >= header + count * input && dst >= count * output;
		}
	};
} // namespace almond::math::gpu::fractals
