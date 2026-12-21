#include "almond/math/spectral/fft/plan.hpp"
#include "cases/fourier.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace cases::fourier;
		template <Precision T>
		auto complex_signals() -> bool
		{
			for (auto n : {1uz,  2uz,  3uz,  4uz,  5uz,  7uz,  8uz,  9uz,  11uz,  14uz,  15uz, 16uz,
			               20uz, 21uz, 22uz, 30uz, 40uz, 56uz, 64uz, 70uz, 105uz, 120uz, 257uz})
			{
				for (auto sign : signs)
					for (auto norm : norms)
					{
						auto plan = Plan<T>::make(n, {Transform::c2c, sign, norm}).value();
						auto x = signal<T>(n, sign);
						std::vector<C<T>> y(n), direct(n), work(plan.scratch_size());
						if (!dft<T>(x, direct, sign, norm) || !plan.execute(x, y, work))
							return false;
						for (std::size_t k = 0; k < n; k++)
							if (!close(y[k], direct[k], std::same_as<T, float> ? 5.e-5 : 2.e-12))
								return false;
					}
			}
			return true;
		}
	} // namespace
	auto complex_fft() -> bool
	{
		using namespace cases::fourier;
		using P = Plan<double>;
		if (!complex_signals<double>() || !complex_signals<float>())
			return false;
		const auto m = fft_detail::convolution_length(257);
		if (m != 525 || fft_detail::convolution_length(SIZE_MAX) || P::make(SIZE_MAX) ||
		    P::make(257, {}, (3 * 257 + 2 * 525) * sizeof(C<double>) - 1))
			return false;
		constexpr auto n = 65537uz;
		auto forward = P::make(n).value();
		auto back = P::make(n, {.direction = Direction::inverse}).value();
		auto x = signal<double>(n, Direction::forward);
		std::vector<C<double>> work(forward.scratch_size()), y(n), restored(n);
		if (!forward.convolution_size(0) || *forward.convolution_size(0) < 2 * n - 1 ||
		    forward.execute(x, y, std::span{work}.first(work.size() - 1)) || y != restored ||
		    !forward.execute(x, y, work) || !back.execute(y, restored, work))
			return false;
		for (std::size_t i = 0; i < n; i++)
			if (!close(restored[i], x[i], 1e-11))
				return false;
		for (auto k : {0uz, 1uz, 16uz, 127uz, n - 1})
		{
			C<double> exact{};
			for (std::size_t j = 0; j < n; j++)
			{
				double t = -2 * std::numbers::pi * double((j * k) % n) / double(n);
				exact = exact + x[j] * C<double>{std::cos(t), std::sin(t)};
			}
			if (!close(y[k], exact, 1e-9))
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
