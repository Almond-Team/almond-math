#include <cstdio>
#include <numbers>

#include "almond/math/gs.hpp"
#include "reference.hpp"

template <class P>
concept Activatable = requires(P p) { almond::math::gs::activate(p); };
static_assert(!Activatable<almond::math::gs::Physical<>>);
bool gs_baseline_tests()
{
	using namespace gs_reference;
	using namespace almond::math;
	const auto input = [](size_t n)
	{
		return cases[n].input;
	};
	const auto [t, d, r, unused] = input(4);
	std::array<double, 9> reference{input(0)[0] / (1. - input(0)[1] / input(0)[2]),
	                                std::exp(-1. / (input(1)[0] + input(1)[1])),
	                                input(2)[0] * input(2)[1],
	                                input(3)[2] * std::exp(-input(3)[0] * input(3)[1]),
	                                std::exp(-.5 * (t * t - 2 * r * d * t + d * d) / (1 - r * r)),
	                                input(5)[0] * input(5)[1],
	                                gs::sigmoid(input(6)[0]),
	                                input(7)[0] / std::sqrt(4 * std::numbers::pi),
	                                input(8)[0] * input(8)[1]};
	for (size_t i = 0; i < reference.size(); ++i)
	{
		const auto& c = cases[i];
		if (!matches(c, c.id, reference[i]) || !matches(c, c.id, float(reference[i])) ||
		    matches(c, c.id, reference[i] + .01) || matches(c, c.id, reference[i], Status::unavailable) ||
		    matches(c, "bad", reference[i]))
			return false;
	}
	gs::Parameters<double> p;
	p.quaternion = {2, 0, 0, 0};
	p.log_scale[1] = std::log(2.);
	auto a = gs::activate(p);
	if (!a || a->alpha != .5 || a->geometry_value().factor(1, 1) != 2.)
		return false;
	auto x = gs::parameterize(*a, gs::QuaternionOrder::xyzw);
	if (!x || x->quaternion[3] != 1 || gs::activate(*x)->scale[1] != 2)
		return false;
	a->alpha = 1;
	if (gs::parameterize(*a))
		return false;
	p.logit = 10000;
	if (gs::activate(p)->alpha != 1)
		return false;
	p.logit = -10000;
	if (gs::activate(p)->alpha != 0)
		return false;
	p.logit = input(9)[0];
	if (!matches(cases[9], "GSERR", 0., gs::activate(p) ? Status::ok : Status::invalid))
		return false;
	p.logit = 0;
	p.log_scale[0] = 10000;
	if (gs::activate(p))
		return false;
	p.log_scale[0] = 0;
	p.quaternion = {};
	return !gs::activate(p);
}
#ifdef ALMOND_GS_CONSUMER
int main()
{
	std::printf("GS cases %zu hash %llx\n", gs_reference::cases.size(),
	            static_cast<unsigned long long>(gs_reference::checksum()));
	return gs_baseline_tests() ? 0 : 1;
}
#endif
