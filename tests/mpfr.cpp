#include <array>

#include "almond/math/interop/mpfr.hpp"
#include "almond/math/numbers/interval_arithmetic.hpp"
#include "almond/math/numeric/checked_range.hpp"

auto directed_precision() -> bool
{
	using namespace almond::math::mpfr;
	const auto default_bits = mpfr_get_default_prec();
	for (double x : {std::numeric_limits<double>::denorm_min(), 0.125, 2., 4., std::numeric_limits<double>::max()})
	{
		using I = almond::math::numbers::Interval<double>;
		const auto enclosure = almond::math::interval::sqrt(*I::point(x));
		const Real input{{53}, x};
		if (!enclosure || enclosure->lower() > sqrt({53, Rounding::down}, input).to_double() ||
		    enclosure->upper() < sqrt({53, Rounding::up}, input).to_double())
			return false;
	}
	const auto default_rounding = mpfr_get_default_rounding_mode();
	const Precision high{256};
	const Real one{high, 1.}, two{high, 2.}, three{high, 3.};
	const auto sample = [&](Precision p)
	{
		return std::array{divide(p, one, three), sqrt(p, two), exp(p, one), log(p, two), sin(p, one), cos(p, one)};
	};
	const auto low = sample({53, Rounding::down}), up = sample({53, Rounding::up});
	const auto lower = sample({128, Rounding::down}), upper = sample({128, Rounding::up});
	const auto center = sample(high);
	const auto view = almond::math::StridedSpan<const Real>::make(std::span{center}, 3, 2);
	auto roots = almond::math::numeric::try_transform_values<Real>(*view,
	                                                               [&](const Real& v)
	                                                               {
																	   return sqrt(high, v);
																   });
	if (!roots || roots->view().size() != 3 || !(roots->view().back() == sqrt(high, center[4])))
		return false;
	if (!(multiply(high, lower[0], three) < one) || !(one < multiply(high, upper[0], three)))
		return false;
	for (std::size_t i = 0; i < low.size(); ++i)
	{
		if (low[i].bits() != 53 || upper[i].bits() != 128 ||
		    !(low[i] < lower[i] && lower[i] < center[i] && center[i] < upper[i] && upper[i] < up[i]))
			return false;
		Real adjacent = lower[i];
		if (!(subtract(high, upper[i], adjacent) < subtract(high, up[i], low[i])))
			return false;
		const Real copy{adjacent};
		Real moved{std::move(adjacent)};
		adjacent = up[i];
		if (!(copy == moved) || !(adjacent == up[i]) || adjacent.bits() != 53)
			return false;
	}
	try
	{
		const Real invalid{Precision{0}};
		return false;
	}
	catch (const std::invalid_argument&)
	{}
	return sample({53, Rounding::up}) == up && sample({53, Rounding::down}) == low &&
	       mpfr_get_default_prec() == default_bits && mpfr_get_default_rounding_mode() == default_rounding &&
	       add(high, one, two) == three;
}
