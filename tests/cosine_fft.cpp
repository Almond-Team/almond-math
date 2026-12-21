#include <numbers>

#include "almond/math/spectral/fft/dct.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace spectral;
		template <Precision T>
		auto check_cosine() -> bool
		{
			using P = CosinePlan<T>;
			if (P::make(1, Cosine::type_i) || P::make(0, Cosine::type_iii) || P::make(SIZE_MAX, Cosine::type_ii))
				return false;
			for (auto n : {1uz, 2uz, 3uz, 4uz, 11uz, 32uz, 127uz})
				for (auto kind : {Cosine::type_i, Cosine::type_ii, Cosine::type_iii})
				{
					if (n == 1 && kind == Cosine::type_i)
						continue;
					auto p = P::make(n, kind).value();
					auto q = P::make(n, kind == Cosine::type_i  ? kind :
					                    kind == Cosine::type_ii ? Cosine::type_iii :
					                                              Cosine::type_ii)
					             .value();
					std::vector<numbers::Complex<T>> work(p.scratch_size());
					std::vector<T> x(n), y(n);
					for (std::size_t i = 0; i < n; i++)
						x[i] = T(std::sin(.4 * double(i)) + .8);
					if (p.execute(x, y, std::span{work}.first(work.size() - 1)) || !p.execute(x, y, work))
						return false;
					const double tol = std::same_as<T, double> ? 1e-10 : 1e-4;
					for (std::size_t k = 0; k < n; k++)
					{
						double sum = 0;
						for (std::size_t i = 0; i < n; i++)
						{
							double w = 2, t = 0;
							if (kind == Cosine::type_i)
							{
								if (i == 0 || i == n - 1)
									w = 1;
								t = double(i * k) / double(n - 1);
							}
							else if (kind == Cosine::type_ii)
								t = (double(i) + .5) * double(k) / double(n);
							else
							{
								if (!i)
									w = 1;
								t = double(i) * (double(k) + .5) / double(n);
							}
							sum += w * double(x[i]) * std::cos(std::numbers::pi * t);
						}
						if (!(std::abs(sum - y[k]) < tol))
							return false;
					}
					if (!q.execute(y, y, work))
						return false;
					for (std::size_t k = 0; k < n; k++)
						if (!(std::abs(y[k] / T(p.pair_scale()) - x[k]) < tol))
							return false;
				}
			return true;
		}
	} // namespace
	auto cosine_fft() -> bool
	{
		return check_cosine<float>() && check_cosine<double>();
	}
} // namespace almond::math::tests
