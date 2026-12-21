#include <numbers>

#include "almond/math/spectral/fft/detail/line.hpp"
namespace almond::math::spectral::fft_detail
{
	namespace
	{
		template <class T>
		using C = numbers::Complex<T>;
		template <class T>
		auto cis(double angle) -> C<T>
		{
			return {T(std::cos(angle)), T(std::sin(angle))};
		}
		/// Natural-order decimation in time. Transform each residue class, then combine one column at a time.
		template <class T, bool Inverse>
		struct Smooth
		{
			const C<T>* roots;
			std::size_t period;
			auto root(std::size_t i) const noexcept -> C<T>
			{
				if constexpr (Inverse)
					return numbers::conjugate(roots[i]);
				else
					return roots[i];
			}
			template <std::size_t Radix>
			void split(const C<T>* x, std::size_t stride, C<T>* y, std::size_t n) const noexcept
			{
				const auto cols = n / Radix;
				if (cols > 1)
					for (std::size_t j = 0; j < Radix; j++)
						run(x + j * stride, stride * Radix, y + j * cols, cols);
				for (std::size_t k = 0; k < cols; k++)
				{
					std::array<C<T>, Radix> a;
					auto step = k * (period / n);
					for (std::size_t j = 0; j < Radix; j++)
					{
						const auto value = cols > 1 ? y[j * cols + k] : x[j * stride];
						a[j] = j && k ? value * root(j * step) : value;
					}
					if constexpr (Radix == 2)
					{
						y[k] = a[0] + a[1];
						y[k + cols] = a[0] - a[1];
					}
					else if constexpr (Radix == 8)
					{
						auto four = [](C<T> p, C<T> q, C<T> r, C<T> s)
						{
							const auto u = p + r, v = q + s, w = p - r, t = (q - s) * C<T>{0, Inverse ? T(1) : T(-1)};
							return std::array{u + v, w + t, u - v, w - t};
						};
						auto even = four(a[0], a[2], a[4], a[6]);
						auto odd = four(a[1], a[3], a[5], a[7]);
						for (std::size_t j = 0; j < 4; j++)
						{
							auto t = j ? odd[j] * root(j * (period / 8)) : odd[j];
							y[k + j * cols] = even[j] + t;
							y[k + (j + 4) * cols] = even[j] - t;
						}
					}
					else
					{
						for (std::size_t row = 0; row < Radix; row++)
						{
							auto sum = a[0];
							for (std::size_t j = 1; j < Radix; j++)
								sum = sum + (row ? a[j] * root((j * row % Radix) * (period / Radix)) : a[j]);
							y[k + row * cols] = sum;
						}
					}
				}
			}
			void run(const C<T>* x, std::size_t stride, C<T>* y, std::size_t n) const noexcept
			{
				if (n == 1)
				{
					*y = *x;
					return;
				}
				if (n % 8 == 0)
					split<8>(x, stride, y, n);
				else if (n % 2 == 0)
					split<2>(x, stride, y, n);
				else if (n % 3 == 0)
					split<3>(x, stride, y, n);
				else if (n % 5 == 0)
					split<5>(x, stride, y, n);
				else
					split<7>(x, stride, y, n);
			}
		};
	} // namespace
	template <Precision T>
	Line<T>::Line(std::size_t n, std::size_t m, Direction direction, std::pmr::memory_resource& memory)
		: inverse_(direction == Direction::inverse), roots_(m ? m : n, &memory), chirp_(&memory), kernel_(&memory)
	{
		const auto count = roots_.size();
		for (std::size_t j = 0; j < count; j++)
			roots_[j] = cis<T>(-2 * std::numbers::pi * double(j) / double(count));
		if (!m)
			return;
		chirp_.resize(n);
		kernel_.resize(m);
		std::pmr::vector<C> padded(m, &memory);
		// Consecutive squares differ by 2*j+1. Layout bounds 4*n, even when j*j cannot be represented.
		const auto theta = (inverse_ ? 1. : -1.) * std::numbers::pi / double(n);
		std::size_t phase = 0;
		for (std::size_t j = 0; j < n; j++)
		{
			chirp_[j] = cis<T>(theta * double(phase));
			padded[j] = numbers::conjugate(chirp_[j]);
			if (j)
				padded[m - j] = padded[j];
			phase += 2 * j + 1;
			if (phase >= 2 * n)
				phase -= 2 * n;
		}
		Smooth<T, false>{roots_.data(), m}.run(padded.data(), 1, kernel_.data(), m);
	}
	template <Precision T>
	void Line<T>::apply(const C* input, C* output, C* scratch) const noexcept
	{
		const auto m = roots_.size();
		const Smooth<T, false> forward{roots_.data(), m};
		const Smooth<T, true> inverse{roots_.data(), m};
		if (kernel_.empty())
		{
			if (inverse_)
				inverse.run(input, 1, output, m);
			else
				forward.run(input, 1, output, m);
			return;
		}
		auto* spectrum = scratch + m;
		for (std::size_t j = 0; j < chirp_.size(); j++)
			scratch[j] = input[j] * chirp_[j];
		std::fill(scratch + chirp_.size(), spectrum, C{});
		forward.run(scratch, 1, spectrum, m);
		for (std::size_t j = 0; j < m; j++)
			spectrum[j] = spectrum[j] * kernel_[j];
		inverse.run(spectrum, 1, scratch, m);
		const auto reciprocal = T(1) / T(m);
		for (std::size_t j = 0; j < chirp_.size(); j++)
			output[j] = scratch[j] * chirp_[j] * reciprocal;
	}
	template class Line<float>;
	template class Line<double>;
} // namespace almond::math::spectral::fft_detail
