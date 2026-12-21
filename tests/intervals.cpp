#include <limits>

#include "almond/math/numbers/interval.hpp"
#include "almond/math/numbers/interval_arithmetic.hpp"

namespace
{
	using namespace almond::math::numbers;
	template <class T>
	auto sets() -> bool
	{
		using I = Interval<T>;
		const auto a = *I::make(-2, 1), b = *I::make(1, 4), empty = I{}, whole = I::whole();
		const auto joined = a.hull(b);
		const auto inf = std::numeric_limits<T>::infinity();
		const auto ray = *I::make(-inf, 4);
		const auto maximum = std::numeric_limits<T>::max();
		return a.intersection(b) == *I::point(1) && a.overlaps(b) && a.intersection(b).singleton() &&
		       joined.midpoint() == 1 && joined.radius() == 3 && joined.width() == 6 && empty.hull(a) == a &&
		       a.intersection(whole) == a && !whole.overlaps(empty) && !empty.width() && !empty.radius() &&
		       !empty.midpoint() && !a.intersection(*I::point(3)).midpoint() && !I::make(1, 0) &&
		       !I::make(std::numeric_limits<T>::quiet_NaN(), 1) && !I::point(inf) && !ray.bounded() &&
		       !ray.midpoint() && ray.width() == inf && ray.contains(4) && !ray.contains(-inf) &&
		       ray.intersection(b) == b && !whole.contains(inf) && I::make(-maximum, maximum)->radius() == maximum;
	}
	template <class T>
	auto arithmetic() -> bool
	{
		using namespace almond::math::interval;
		using I = Interval<T>;
		const auto tiny = std::numeric_limits<T>::denorm_min();
		const auto overflow = multiply(*I::point(std::numeric_limits<T>::max()), *I::point(2));
		const auto small = multiply(*I::point(tiny), *I::point(T(.5)));
		return overflow && overflow->upper() == std::numeric_limits<T>::infinity() && small && small->lower() == 0 &&
		       small->upper() == tiny && multiply(I::whole(), *I::point(-T{})) == *I::point(0) &&
		       add(I{}, I::whole())->empty() && subtract(I::whole(), I::whole()) == I::whole();
	}

	template <class T>
	auto quotients() -> bool
	{
		using namespace almond::math::interval;
		using I = Interval<T>;
		const auto a = *I::make(1, 2), b = *I::make(-1, 1), zero = *I::point(0);
		const auto inf = std::numeric_limits<T>::infinity();
		const auto split = divide_split(a, b), single = divide_split(a, *I::make(-2, 0)), none = divide_split(a, zero);
		const auto negative = divide(a, *I::make(-4, -2));
		const auto z = divide_split(zero, b);
		const auto ray = divide_split(a, *I::make(0, inf));
		return !divide(a, b) && !divide(zero, zero) && split && split->count == 2 &&
		       split->parts[0] == *I::make(-inf, -1) && split->parts[1] == *I::make(1, inf) && single &&
		       single->count == 1 && single->parts[0].upper() < 0 && none && !none->has_nonzero_divisors &&
		       none->count == 0 && negative && negative->contains(-1) && negative->contains(T(-.25)) && z &&
		       z->count == 1 && z->parts[0] == zero && ray && ray->parts[0] == *I::make(0, inf);
	}
	template <class T>
	auto powers() -> bool
	{
		using namespace almond::math::interval;
		using I = Interval<T>;
		const auto a = *I::make(-2, 1);
		auto s = square(a);
		auto odd = powi(a, 3);
		auto even = powi(a, 4);
		auto r = sqrt(*I::make(0, 4));
		return s && s->lower() == 0 && s->contains(4) && odd && odd->contains(-8) && odd->contains(1) && even &&
		       even->lower() == 0 && even->contains(16) && !powi(a, -1) && !sqrt(*I::make(-1, 4)) && r &&
		       r->lower() == 0 && r->contains(2) && absolute(I::whole())->lower() == 0 &&
		       powi(*I::point(1), std::numeric_limits<int>::min()) == *I::point(1);
	}

	template <class T>
	auto comparisons() -> bool
	{
		using namespace almond::math::interval;
		using I = Interval<T>;
		static_assert(!std::convertible_to<Certainty, bool> && !std::convertible_to<Sign, bool> &&
		              !std::totally_ordered<I>);
		const auto zero = *I::point(0), a = *I::make(-1, 1), b = *I::make(1, 2);
		const auto less = compare(a, Relation::less, zero);
		return possibly(less) && !certainly(less) && sign(a) == Sign::unknown && sign(zero) == Sign::zero &&
		       sign(b) == Sign::positive && sign(*I::make(-2, -1)) == Sign::negative && sign(I{}) == Sign::empty &&
		       compare(a, Relation::less_equal, b) == Certainty::certain &&
		       compare(a, Relation::equal, b) == Certainty::possible &&
		       compare(a, Relation::not_equal, a) == Certainty::possible &&
		       compare(a, Relation::greater, b) == Certainty::never &&
		       compare(b, Relation::greater_equal, a) == Certainty::certain &&
		       compare(zero, Relation::not_equal, zero) == Certainty::never &&
		       compare(a, Relation::less, I{}) == Certainty::empty;
	}

	auto environment() -> bool
	{
#if defined(_M_X64) || defined(__SSE2__)
		using namespace almond::math::interval;
		using I = Interval<double>;
		const auto one = *I::point(1);
		const auto rejected = [&]
		{
			const auto result = multiply(one, one);
			return !result && result.error() == almond::math::NumericError::unavailable && !sqrt(one) &&
			       sign(one) == Sign::unavailable;
		};
		const auto saved = _mm_getcsr();
		for (unsigned mode : {1u << 6, 1u << 15, 1u << 13})
		{
			_mm_setcsr(saved | mode);
			const bool ok = rejected();
			_mm_setcsr(saved);
			if (!ok)
				return false;
		}
		std::fenv_t original;
		if (std::fegetenv(&original) != 0)
			return false;
		const bool downward = std::fesetround(FE_DOWNWARD) == 0 && rejected();
		if (std::fesetenv(&original) != 0 || !downward || !supported())
			return false;
		const double x = 1. + 0x1p-27, y = 1. - 0x1p-27;
		const auto product = multiply(*I::point(x), *I::point(y));
		if (!product)
			return false;
		const auto residual = subtract(*product, one);
		return residual && residual->contains(0.) && residual->contains(-0x1p-54) && std::fma(x, y, -1.) == -0x1p-54;
#else
		return !almond::math::interval::supported();
#endif
	}
} // namespace
auto intervals() -> bool
{
	return sets<float>() && sets<double>() && arithmetic<float>() && arithmetic<double>() && quotients<float>() &&
	       quotients<double>() && powers<float>() && powers<double>() && comparisons<float>() &&
	       comparisons<double>() && environment();
}
