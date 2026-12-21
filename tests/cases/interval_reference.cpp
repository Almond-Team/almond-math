#include <boost/numeric/interval.hpp>
#include <cfenv>
#include <cmath>

#include "almond/math/interop/multiprecision.hpp"
#include "almond/math/numbers/interval_arithmetic.hpp"
#include "interval_reference.hpp"

namespace almond::math::tests::ranges
{
	namespace
	{
		namespace lib = boost::numeric::interval_lib;
		using Reference = boost::numeric::interval<
			double, lib::policies<lib::save_state<lib::rounded_arith_std<double>>, lib::checking_base<double>>>;
		using I = numbers::Interval<double>;
		struct Restore
		{
			std::fenv_t saved{};
			bool valid = std::fegetenv(&saved) == 0;
			~Restore()
			{
				if (valid)
					std::fesetenv(&saved);
			}
		};
	} // namespace

	auto samples() -> Inputs
	{
		Inputs values;
		for (std::size_t i = 0; i < values.size(); ++i)
		{
			const double x = 1. + std::ldexp(double(i + 1), -27);
			const double y = 1. - std::ldexp(double(i + 1), -27);
			values[i] = {x, y, -1. + std::ldexp(double((i + 1) * (i + 1)) + double(int(i % 17) - 8), -54)};
		}
		return values;
	}

	auto evaluate(Method method, const Inputs& inputs, Outputs& out) -> bool
	{
		Restore restore;
		if (!restore.valid)
			return false;
		for (std::size_t i = 0; i < inputs.size(); ++i)
		{
			const auto [x, y, c] = inputs[i];
			if (method == Method::almond)
			{
				const auto term = interval::multiply(*I::point(x), *I::point(y));
				if (!term)
					return false;
				const auto value = interval::add(*term, *I::point(c));
				if (!value)
					return false;
				out[i] = {value->lower(), value->upper()};
			}
			else
			{
				const Reference value = Reference(x) * Reference(y) + Reference(c);
				out[i] = {value.lower(), value.upper()};
			}
		}
		return true;
	}

	auto verify() -> bool
	{
		using namespace multiprecision;
		Restore restore;
		if (!restore.valid)
			return false;
		const auto input = samples();
		for (auto method : {Method::almond, Method::boost_interval})
		{
			Outputs result{};
			const auto previous = std::fegetround(), flags = std::fetestexcept(FE_ALL_EXCEPT);
			if (!evaluate(method, input, result) || previous != std::fegetround() ||
			    flags != std::fetestexcept(FE_ALL_EXCEPT))
				return false;
			for (std::size_t i = 0; i < count; ++i)
			{
				const auto [x, y, c] = input[i];
				const Rational exact = *from_binary(x) * *from_binary(y) + *from_binary(c);
				if (!std::isfinite(result[i].lo) || !std::isfinite(result[i].hi) ||
				    *from_binary(result[i].lo) > exact || *from_binary(result[i].hi) < exact)
					return false;
			}
		}
		Outputs result{};
		return std::fesetround(FE_DOWNWARD) == 0 && evaluate(Method::boost_interval, input, result) &&
		       std::fegetround() == FE_DOWNWARD && !evaluate(Method::almond, input, result) &&
		       std::fegetround() == FE_DOWNWARD;
	}
} // namespace almond::math::tests::ranges
