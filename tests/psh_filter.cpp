#include "almond/math/linalg/quaternion.hpp"
#include "almond/math/spectral/psh/filter.hpp"
#include "cases/polarized.hpp"
#include "harmonic_cases.hpp"
namespace almond::math::tests
{
	auto psh_filter() -> bool
	{
		using namespace cases::polarized;
		using C = psh::Coefficients<3>;
		using B = psh::Basis<3>;
		auto kernel = [](double z)
		{
			auto k = (1 + z) * (1 + z) * .25 * (1 + .5 * z);
			return psh::Response{1 + z, .25 * z, psh::Complex{.6 * k, -.8 * k}};
		};
		psh::Zonal<3> filter;
		if (filter.add(1.1, 1, kernel(1)) || filter.add(0, 1, {NAN, 0, {}}))
			return false;
		for (auto [z, w] : calculus::quadrature::rule5<double>)
			if (!filter.add(z, w, kernel(z)))
				return false;
		const auto q = linalg::UnitQuat<double>::from_axis_angle(linalg::make_vec(2., -.3, 1.), .86).value();
		auto r = lie::SO<3, double>::from_matrix(linalg::to_matrix(q)).value();
		auto inv = lie::inverse(r).value();
		auto plan = sh::Rotation::make(3, r).value();
		for (unsigned source : {0u, 1u, 2u})
		{
			C x{};
			if (source == 0)
				x.data[32] = 1;
			else
				for (unsigned i = 0; i < (source == 1 ? 16u : 56u); i++)
					x.data[i] = std::sin(.13 * (1 + i));
			auto rot = psh::rotate(plan, x).value();
			auto filtered = filter.apply(x).value();
			for (auto target : {frame(1, 0), frame(.32, .45), frame(-.64, .8)})
			{
				auto back = F::make(inv.apply(target.a()), inv.apply(target.b()), D{inv.apply(target.d())}).value();
				auto expected = B::make(back)->evaluate(x).value();
				auto value = B::make(target)->evaluate(rot).value();
				auto error = [](Light a, Light b)
				{
					return std::abs(a.i - b.i) + std::abs(a.v - b.v) + std::hypot(a.q - b.q, a.u - b.u);
				};
				if (error(expected, value) > 2e-13)
					return false;
				Light direct{target};
				if (!integrate(
						[&](F f, double w)
						{
							auto k = kernel(linalg::dot(f.d(), target.d()));
							auto y = transport(B::make(f)->evaluate(x).value(), target);
							if (!y)
								return false;
							direct.i += w * y->i * k.intensity;
							direct.v += w * y->v * k.circular;
							auto p = psh::Complex{y->q, y->u} * k.linear * w;
							direct.q += p.real;
							direct.u += p.imaginary;
							return true;
						}))
					return false;
				auto actual = B::make(target)->evaluate(filtered).value();
				if (error(direct, actual) > 1e-12 || (source == 1 && (actual.q != 0 || actual.u != 0 || actual.v != 0)))
					return false;
			}
		}
		// A physical point sample becomes a signed finite-band kernel after projection.
		C truncated{};
		auto north = frame(1, 0);
		if (!B::make(north)->accumulate(truncated, Light{north, 1., 1.}, 1))
			return false;
		auto south = B::make(frame(-1, 0))->evaluate(truncated).value();
		return south.i < 0 && !diagnose(south)->physical && diagnose(*limit_polarization(south))->physical;
	}
} // namespace almond::math::tests
