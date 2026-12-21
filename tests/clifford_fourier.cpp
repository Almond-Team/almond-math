#include "almond/math/calculus.hpp"
#include "almond/math/experimental/clifford/fourier/transform.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	auto clifford_fourier() -> bool
	{
		namespace cf = experimental::clifford;
		cf::Value I{};
		I[7] = 1;
		if (ga::geometric_product(I, I)[0] != -1)
			return false;
		for (unsigned i = 0; i < 8; i++)
		{
			cf::Value v{};
			v[i] = 1;
			auto left = ga::geometric_product(I, v), right = ga::geometric_product(v, I);
			for (unsigned j = 0; j < 8; j++)
				if (left[j] != right[j] || cf::unpack(cf::pack(v))[j] != v[j])
					return false;
		}
		cf::Image impulse(4);
		ga::ega3::Vector<double> e2{{0, 1, 0}};
		impulse[1] = ga::to_dense(e2);
		if (cf::pack(e2)[2].real != 1 || std::abs(cf::Plan::make(4)->direct(impulse).value()[1][5] - 1) > 1.e-14)
			return false;
		for (auto norm : {spectral::Normalization::forward, spectral::Normalization::backward,
		                  spectral::Normalization::ortho, spectral::Normalization::none})
		{
			auto f = cf::Plan::make(7, 5, spectral::Direction::forward, norm).value(),
				 g = cf::Plan::make(7, 5, spectral::Direction::inverse, norm).value();
			cf::Image x(35), y(35), z(35);
			for (unsigned i = 0; i < 35; i++)
				for (unsigned k = 0; k < 8; k++)
					x[i][k] = std::cos(.123 * (i + 3 * k));
			std::vector<cf::Pair> work(std::max(f.scratch_size(), g.scratch_size()));
			f.execute(x, y, work).value();
			g.execute(y, z, work).value();
			auto ref = f.direct(x).value();
			double in = 0, out = 0;
			for (unsigned i = 0; i < 35; i++)
				for (unsigned k = 0; k < 8; k++)
				{
					in += x[i][k] * x[i][k];
					out += y[i][k] * y[i][k];
					if (std::abs(y[i][k] - ref[i][k]) > 1.e-11 ||
					    std::abs(z[i][k] - x[i][k] * (norm == spectral::Normalization::none ? 35 : 1)) > 1.e-11)
						return false;
				}
			double scale =
				spectral::normalization_factor({spectral::Transform::c2c, spectral::Direction::forward, norm}, 35);
			if (std::abs(out - 35 * in * scale * scale) > 1.e-9)
				return false;
		}
		constexpr double period = 2 * std::numbers::pi;
		for (unsigned axis : {0u, 1u})
		{
			auto w = axis ? 1u : 16u, h = axis ? 16u : 1u;
			auto f = cf::Plan::make(w, h).value(), g = cf::Plan::make(w, h, spectral::Direction::inverse).value();
			cf::Image a(16), b(16);
			std::vector<cf::Pair> work(std::max(f.scratch_size(), g.scratch_size()));
			for (unsigned j = 0; j < 16; j++)
			{
				a[j][1] = std::sin(period * j / 16);
				a[j][2] = std::cos(period * j / 8);
				a[j][4] = j % 2 ? -1 : 1;
			}
			f.execute(a, b, work, cf::Derivative{axis, period, cf::Nyquist::zero}).value();
			g.execute(b, a, work).value();
			for (unsigned j = 0; j < 16; j++)
			{
				double t = period * j / 16;
				using D = calculus::Jet<double>;
				if (std::abs(a[j][4]) > 1e-12 || std::abs(a[j][1] - std::cos(t)) > 1e-12 ||
				    std::abs(a[j][2] + 2 * std::sin(2 * t)) > 1e-12 ||
				    std::abs(a[j][1] - numeric::sin(D{t, 1}).imaginary) > 1.e-12 ||
				    std::abs(a[j][2] - numeric::cos(D{2 * t, 2}).imaginary) > 1.e-12)
					return false;
			}
		}
		return true;
	}
} // namespace almond::math::tests
