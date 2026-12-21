#include <array>

#include "cases/algebra.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		template <class T>
		bool verify()
		{
			using namespace cases;
			const std::array expected{AlgebraCase<T>{"positive square, integral of x dy", {1}, {"stokes", "ok", {1}}}};
			std::array actual{AlgebraObservation<T>{"stokes", "ok", {1}}};
			if (!verify_algebra<T>(expected, actual) || verify_algebra<T>(expected, {}))
				return false;
			for (T wrong : {T{-1}, T{1} + 128 * std::numeric_limits<T>::epsilon()})
			{
				actual[0].components[0] = wrong;
				if (verify_algebra<T>(expected, actual))
					return false;
			}
			actual[0].components[0] = 1;
			actual[0].status = "iteration-limit";
			return !verify_algebra<T>(expected, actual);
		}
	} // namespace
	bool geometry_report()
	{
		return verify<float>() && verify<double>();
	}
} // namespace almond::math::tests
