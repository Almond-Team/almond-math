#include <array>

#include "almond/math/interop/multiprecision.hpp"
#include "almond/math/numeric/checked_range.hpp"
#include "cases/numerical_cost.hpp"

namespace
{
	using namespace almond::math;
	using namespace multiprecision;
	using namespace numeric;
	auto squares()
	{
		const BigInt high = BigInt{1} << 200;
		const std::array<BigInt, 5> input{high, 0, high + 1, 0, high + 2};
		const auto view = StridedSpan<const BigInt>::make(std::span{input}, 3, 2);
		return try_transform_values<BigInt>(*view,
		                                    [](const BigInt& n)
		                                    {
												return n * n;
											});
	}
} // namespace
auto precision_ranges() -> bool
{
	for (unsigned i = 0; i < 256; ++i)
	{
		const auto result = squares();
		const BigInt largest = (BigInt{1} << 200) + 2;
		if (!result || result->view().size() != 3 || result->view().front() != (BigInt{1} << 400) ||
		    result->view().back() != largest * largest)
			return false;
	}
	const std::array<Rational, 2> input{Rational{1, 2}, Rational{1, 3}};
	const auto values = *StridedSpan<const Rational>::make(std::span{input}, 2);
	int calls{};
	const auto sum = [&](const Rational& x)
	{
		++calls;
		return x + x;
	};
	if (try_transform_values<Rational>(values, sum, {1}).error() != RangeError::budget ||
	    try_transform_values<Rational>(values, sum, {2, sizeof(Rational)}).error() != RangeError::budget || calls)
		return false;
	if (try_transform_values<Rational>(values, sum, {}, *std::pmr::null_memory_resource()).error() !=
	        RangeError::allocation ||
	    calls)
		return false;
	tests::numerical::Counts count;
	tests::numerical::Workspace workspace{count};
	const auto fail = try_transform_values<Rational>(
		values,
		[&](const Rational& x) -> Rational
		{
			if (++calls == 2)
				throw std::bad_alloc{};
			return x;
		},
		{}, workspace);
	if (fail || fail.error() != RangeError::allocation || count.live != 0 || calls != 2)
		return false;
	const auto ok = try_transform_values<Rational>(values, sum);
	if (!ok || ok->view().back() != Rational{2, 3} || calls != 4)
		return false;
	const auto empty = *StridedSpan<const Rational>::make(std::span{input}, 0);
	const auto none = try_transform_values<Rational>(empty, sum, {0, 0}, *std::pmr::null_memory_resource());
	if (!none || !none->view().empty() || calls != 4)
		return false;
	{
		auto result = try_transform_values<Rational>(values, sum, {}, workspace);
		if (!result || count.live != 2 * sizeof(Rational))
			return false;
		auto moved = std::move(*result);
		if (moved.view().front() != 1 || !result->view().empty())
			return false;
	}
	return count.live == 0 && count.allocations == 2;
}
