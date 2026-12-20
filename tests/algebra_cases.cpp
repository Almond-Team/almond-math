#include <array>
#include <limits>
#include <span>

#include "cases/algebra.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		template <typename T>
		auto validate() -> bool
		{
			using namespace cases;
			const std::array expected{AlgebraCase<T>{"Row sums of [1,2,3] and [4,5,6] on (7,8,9)",
			                                         {1, 2, 3, 4, 5, 6, 7, 8, 9},
			                                         {"map", "ok", {50, 122}}},
			                          AlgebraCase<T>{"Zero determinant", {1, 2, 2, 4}, {"inverse", "singular", {}}}};
			const std::array actual{AlgebraObservation<T>{"inverse", "singular", {}},
			                        AlgebraObservation<T>{"map", "ok", {50, 122}}};
			auto rejects = [&](auto change)
			{
				auto copy = actual;
				change(copy);
				return !verify_algebra<T>(expected, copy);
			};
			return verify_algebra<T>(expected, actual) && !verify_algebra<T>(expected, std::span{actual}.first(1)) &&
			       rejects(
					   [](auto& r)
					   {
						   r[0] = r[1];
					   }) &&
			       rejects(
					   [](auto& r)
					   {
						   r[0].status = "ok";
					   }) &&
			       rejects(
					   [](auto& r)
					   {
						   r[1].components.pop_back();
					   }) &&
			       rejects(
					   [](auto& r)
					   {
						   r[1].components.front() += 1;
					   }) &&
			       rejects(
					   [](auto& r)
					   {
						   r[1].components.back() = std::numeric_limits<T>::infinity();
					   }) &&
			       rejects(
					   [](auto& r)
					   {
						   r[1].components.back() = std::numeric_limits<T>::quiet_NaN();
					   });
		}
	} // namespace
	auto algebra_cases() -> bool
	{
		return validate<float>() && validate<double>();
	}
} // namespace almond::math::tests
