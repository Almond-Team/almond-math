#include "cases/polarized.hpp"
#include "harmonic_cases.hpp"
namespace almond::math::tests
{
	auto psh_projection() -> bool
	{
		using namespace cases::polarized;
		using C = psh::Coefficients<3>;
		using B = psh::Basis<3>;
		using K = psh::Channel;
		static_assert(psh::Coefficients<1>::size == 8 && C::size == 56 && C::index(K::linear_imaginary, 3, 3) == 55 &&
		              !C::index(K::linear_real, 1, 1) && !C::index(K::circular, 4, 0));
		const auto north = frame(1, 0);
		auto low = psh::Basis<1>::make(north).value();
		psh::Coefficients<1> no_linear{};
		if (!low.accumulate(no_linear, Light{north, 0., 1., -1.}, 2) || no_linear.data != psh::Coefficients<1>{}.data ||
		    low.evaluate(no_linear)->q != 0 || low.evaluate(no_linear)->u != 0)
			return false;
		for (double z : {-1., -.6, 0., .61, 1.})
			for (double phi : {0., .35, 1.57})
			{
				auto f = frame(z, phi);
				auto modes = psh::spin_detail::modes<8>(f);
				for (int l = 2; l <= 8; l++)
					for (int m = -l; m <= l; m++)
					{
						auto d = modes[std::size_t(l * l + l + m - 4)] - reference(l, m, z, phi);
						if (std::hypot(d.real, d.imaginary) > 1e-12)
							return false;
					}
			}
		for (unsigned j = 0; j < C::size; j++)
		{
			C src{}, out{};
			src.data[j] = 1;
			if (!integrate(
					[&](F f, double w)
					{
						auto b = B::make(f).value();
						auto g = f.twist(.57).value();
						auto other = B::make(g).value();
						auto y = b.evaluate(src).value();
						auto changed = change_frame(y, g).value();
						auto rotated = other.evaluate(src).value();
						if (std::hypot(changed.q - rotated.q, changed.u - rotated.u) > 1e-13 ||
						    b.accumulate(out, rotated, w) || b.accumulate(out, y, -w))
							return false;
						return other.accumulate(out, changed, w).has_value();
					}))
				return false;
			for (unsigned k = 0; k < C::size; k++)
				if (std::abs(src.data[k] - out.data[k]) > 1e-13)
					return false;
		}
		return true;
	}
} // namespace almond::math::tests
