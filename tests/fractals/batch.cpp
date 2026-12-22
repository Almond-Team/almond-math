#include <array>
#include <future>

#include "almond/math/dynamics/batch.hpp"
#include "cases.hpp"

namespace almond::math::tests
{
	auto fractal_batch() -> bool
	{
		using namespace dynamics;
		using Input = Sample<int>;
		using Result = Sample<Orbit<int>>;
		constexpr std::size_t n = 137;
		std::array<Input, n> samples{};
		for (std::size_t i = 0; i < n; ++i)
			samples[i] = {1000 - i, static_cast<int>(i % 4)};
		const auto input = StridedSpan<const Input>::make(std::span{std::as_const(samples)}, n).value();
		const auto run = [&](Schedule policy)
		{
			std::array<Result, n + 2> buffer{};
			std::array<std::size_t, n + 2> storage{};
			const auto slots = std::span{storage}.subspan(1, n);
			const auto output = StridedSpan<Result>::make(std::span{buffer}.subspan(1, n), n).value();
			unsigned calls = 0;
			const Recurrence map{[](int x, int, StepIndex)
			                     {
									 return x;
								 },
			                     [&](int x, int, StepIndex) -> Checked<int>
			                     {
									 ++calls;
									 if (x == 1)
										 return std::unexpected(Fault::singular);
									 return x == 2 ? 4 : x;
								 }};
			const auto inspect = [](int x, StepIndex)
			{
				return Criteria{x == 4, x == 0};
			};
			if (!trace_batch(StridedSpan<const Input>::make(std::span<const Input>{}, 0).value(),
			                 StridedSpan<Result>::make(std::span<Result>{}, 0).value(), {}, policy, map, 0, 40,
			                 inspect))
				return false;
			const auto small = trace_batch(input, output, slots.first(n - 1), policy, map, 0, 40, inspect);
			if (small || small.error() != almond::math::storage::BufferError::insufficient_workspace || calls ||
			    buffer[1].id || buffer[n].id)
				return false;
			for (int pass = 0; pass < 2; ++pass)
			{
				calls = 0;
				if (!trace_batch(input, output, slots, policy, map, 0, 40, inspect))
					return false;
				const auto actual = calls;
				calls = 0;
				for (std::size_t i = 0; i < n; ++i)
				{
					const auto expected = trace(map, input[i].value, 0, 40, inspect);
					const auto& result = output[i].value;
					if (output[i].id != input[i].id || result.stop != expected.stop || result.last != expected.last ||
					    result.index != expected.index || result.transitions != expected.transitions)
						return false;
				}
				if (actual != calls)
					return false;
			}
			return !storage.front() && !storage.back() && !buffer.front().id && !buffer.back().id;
		};
		auto parallel = std::async(std::launch::async, run, Schedule::masked);
		return run(Schedule::compact) && parallel.get();
	}
} // namespace almond::math::tests
