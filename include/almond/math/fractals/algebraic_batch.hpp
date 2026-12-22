#pragma once

#include "almond/math/fractals/algebraic.hpp"
#include "almond/math/storage/operation_buffers.hpp"

namespace almond::math::fractals
{
	template <class N>
	struct Directed
	{
		N value, direction;
		friend constexpr auto operator==(const Directed&, const Directed&) -> bool = default;
	};
	/// Propagate a direction of the initial state, holding the parameters fixed.
	template <class N, class Lane>
	requires(std::same_as<Lane, N> || std::same_as<Lane, Directed<N>>)
	[[nodiscard]] auto step_batch(const AlgebraicMap<N>& map, StridedSpan<const Lane> input, StridedSpan<Lane> output)
		-> std::expected<void, storage::BufferError>
	{
		if (auto ok = storage::validate_buffers(input, output, storage::Placement::allow_exact); !ok)
			return ok;
		// Select the common kernel once per block so the inner loop is branch free.
		if (map.order == ProductOrder::square)
		{
			const auto constant = map.c;
			for (std::size_t i = 0; i < input.size(); ++i)
			{
				const auto x = input[i];
				if constexpr (std::same_as<Lane, N>)
					output[i] = x * x + constant;
				else
					output[i] = {x.value * x.value + constant, x.value * x.direction + x.direction * x.value};
			}
			return {};
		}
		for (std::size_t i = 0; i < input.size(); ++i)
		{
			const auto x = input[i];
			if constexpr (std::same_as<Lane, N>)
				output[i] = map(x);
			else
				output[i] = {map(x.value), map.directional(x.value, x.direction)};
		}
		return {};
	}
} // namespace almond::math::fractals
