#include <algorithm>
#include <limits>

#include "cases/differentiation.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		template <typename T>
		auto validate_cases() -> bool
		{
			using namespace cases;
			constexpr CameraSample<T> sample;
			const DerivativeResult expected{{"projection", "jvp", 0, 1, {0, 1, 2}}, "ok", sample.jvp[1]};
			auto rejects = [&](auto modify, Mismatch mismatch)
			{
				auto result = expected;
				modify(result);
				return compare_derivative<T>(expected, result) == mismatch;
			};
			return compare_derivative<T>(expected, expected) == Mismatch::none &&
			       rejects(
					   [](auto& r)
					   {
						   r.status = "domain";
					   },
					   Mismatch::status) &&
			       rejects(
					   [](auto& r)
					   {
						   ++r.key.sample;
					   },
					   Mismatch::key) &&
			       rejects(
					   [](auto& r)
					   {
						   ++r.key.component;
					   },
					   Mismatch::key) &&
			       rejects(
					   [](auto& r)
					   {
						   std::ranges::reverse(r.key.variables);
					   },
					   Mismatch::key) &&
			       rejects(
					   [](auto& r)
					   {
						   r.value.reset();
					   },
					   Mismatch::availability) &&
			       rejects(
					   [](auto& r)
					   {
						   r.value = std::numeric_limits<T>::quiet_NaN();
					   },
					   Mismatch::non_finite) &&
			       rejects(
					   [](auto& r)
					   {
						   r.value = 0;
					   },
					   Mismatch::tolerance);
		}
	} // namespace
	auto differentiation_cases() -> bool
	{
		return validate_cases<float>() && validate_cases<double>();
	}
} // namespace almond::math::tests
