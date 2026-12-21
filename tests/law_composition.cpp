#include "almond/math/probability/composition.hpp"

namespace almond::math::tests
{
	auto law_composition() -> bool
	{
		using namespace probability;
		constexpr Support x{1, 1}, y{2, 1};
		const auto first = *Uniform::make(x, 0, 4);
		const auto second = *Uniform::make(x, 2, 4);
		const auto mix = *Mixture<Uniform>::make(first, second, .5);
		if (mix.pdf(1).value() != .125 || mix.pdf(3).value() != .375 || mix.cdf(2) != .25 ||
		    mix.pdf(5).status() != WeightStatus::outside || mix.quantile(0) != 0. || mix.quantile(1) != 4. ||
		    std::abs(*mix.quantile(.625) - 3) > 1e-14 || Mixture<Uniform>::make(first, *Uniform::make(y, 0, 4), .5))
			return false;
		using Interval = Truncated<Uniform>;
		const auto restricted = *Interval::make(y, first, 1, 3);
		if (restricted.retained_mass() != .5 || Interval::make(y, first, -1, 0) || Interval::make(y, first, 4, 8))
			return false;
		const auto image = *AffineLaw<Interval>::make(y, restricted, 2);
		const auto reflected = *AffineLaw<Interval>::make(y, restricted, -2, 8);
		if (image.pdf(2).value() != .25 || image.pdf(6).value() != .25 || image.pdf(7).value() != 0 ||
		    reflected.quantile(0) != 2. || reflected.cdf(3) != .25 || AffineLaw<Interval>::make(y, restricted, 0))
			return false;
		unsigned overlap = 0;
		for (unsigned i = 0; i < 4096; ++i)
		{
			const auto v = image.sample({13, 0}, {i});
			const auto z = mix.sample({13, 1}, {i});
			if (!v || !z || v->value < 2 || v->value > 6 || v->weight.value() != .25 ||
			    z->weight.value() != (z->value >= 2 ? .375 : .125))
				return false;
			overlap += z->value >= 2;
		}
		return overlap > 2800 && overlap < 3300;
	}
} // namespace almond::math::tests
