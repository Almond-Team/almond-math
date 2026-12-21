#include "almond/math/spectral/fft/layout.hpp"
#include "device_factors.hpp"
namespace almond::math::spectral::fft_detail
{
	namespace
	{
		constexpr std::array<std::size_t, 4> primes{7, 5, 3, 2};
		void candidate(std::size_t axis, std::size_t product, std::size_t minimum, std::size_t& best) noexcept
		{
			const auto factor = primes[axis];
			while (product < best)
			{
				if (product >= minimum)
				{
					best = product;
					return;
				}
				if (axis + 1 < primes.size())
					candidate(axis + 1, product, minimum, best);
				if (product > (best - 1) / factor)
					return;
				product *= factor;
			}
		}
	} // namespace
	auto convolution_length(std::size_t n) noexcept -> std::expected<std::size_t, NumericError>
	{
		if (!n)
			return std::unexpected(NumericError::zero_length);
		auto remainder = n;
		for (auto p : primes)
			while (remainder % p == 0)
				remainder /= p;
		if (remainder == 1)
			return 0;
		if (n > SIZE_MAX / 2)
			return std::unexpected(NumericError::out_of_range);
		return next_smooth(n + (n - 1));
	}
	auto next_smooth(std::size_t minimum) noexcept -> std::expected<std::size_t, NumericError>
	{
		std::size_t best = SIZE_MAX;
		candidate(0, 1, minimum, best);
		if (best == SIZE_MAX)
			return std::unexpected(NumericError::out_of_range);
		return best;
	}
} // namespace almond::math::spectral::fft_detail
