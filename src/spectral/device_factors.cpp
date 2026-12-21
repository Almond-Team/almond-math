// This file is part of VkFFT
//
// Copyright (C) 2021 - present Dmitrii Tolmachev <dtolm96@gmail.com>
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

// Adapted from VkFFT v1.3.4. See third_party/vkfft-scheduler/NOTICE.md for line ranges and changes.
#include "device_factors.hpp"
namespace almond::math::spectral::fft_detail
{
	namespace
	{
		constexpr std::array<std::size_t, 4> primes{7, 5, 3, 2};
		// Visit complementary factors without a scan proportional to sqrt(n).
		void factors(std::size_t axis, std::size_t a, std::size_t b, std::size_t cap, std::size_t stride, Split& best,
		             std::size_t& distance)
		{
			const auto p = primes[axis];
			while (a <= cap)
			{
				if (axis + 1 < primes.size())
					factors(axis + 1, a, b, cap, stride, best, distance);
				else if (a > 1 && b > 1 && b <= stride)
				{
					const auto gap = a > b ? a - b : b - a;
					if (gap < distance || (gap == distance && a > best.lengths[0]))
					{
						distance = gap;
						best.lengths[0] = a;
						best.lengths[1] = b;
						best.count = 2;
					}
				}
				if (b % p)
					break;
				b /= p;
				a *= p;
			}
		}
	} // namespace
	auto smooth(std::size_t n) noexcept -> bool
	{
		if (!n)
			return false;
		for (auto p : primes)
			while (n % p == 0)
				n /= p;
		return n == 1;
	}
	auto padding(std::size_t n, std::size_t limit) noexcept -> std::expected<std::size_t, NumericError>
	{
		if (!n)
			return std::unexpected(NumericError::zero_length);
		if (n > limit / 2 + limit % 2)
			return std::unexpected(NumericError::out_of_range);
		auto m = n + (n - 1);
		for (unsigned i = 0; i < 64; i++)
		{
			if (smooth(m))
				return m;
			if (m == limit)
				return std::unexpected(NumericError::out_of_range);
			++m;
		}
		auto candidate = next_smooth(m);
		if (!candidate || *candidate > limit)
			return std::unexpected(NumericError::out_of_range);
		return *candidate;
	}
	auto split(std::size_t n, std::size_t contiguous, std::size_t strided, bool balanced) noexcept
		-> std::expected<Split, NumericError>
	{
		if (!smooth(n) || !contiguous)
			return std::unexpected(NumericError::invalid_argument);
		Split result{};
		if (n <= contiguous)
		{
			result.lengths[0] = n;
			result.count = 1;
			return result;
		}
		if (strided < 2)
			return std::unexpected(NumericError::unavailable);
		if (balanced)
		{
			std::size_t gap = std::numeric_limits<std::size_t>::max();
			factors(0, 1, n, contiguous, strided, result, gap);
			if (result.count)
				return result;
		}
		std::size_t first = 1;
		for (auto p : primes)
			if (p > strided)
				while (n % p == 0)
				{
					if (first > contiguous / p)
						return std::unexpected(NumericError::unavailable);
					first *= p;
					n /= p;
				}
		while (n > 1)
		{
			const auto cap = result.count ? strided : contiguous;
			std::size_t group = result.count ? 1 : first;
			for (auto p : primes)
				while (n % p == 0 && group <= cap / p)
				{
					group *= p;
					n /= p;
				}
			if (group == 1)
				return std::unexpected(NumericError::unavailable);
			result.lengths[result.count++] = group;
		}
		return result;
	}
} // namespace almond::math::spectral::fft_detail
