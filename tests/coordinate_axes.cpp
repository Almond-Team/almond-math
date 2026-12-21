#include "almond/math/coordinates/axis.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace coordinates;
		template <class X>
		concept Add = requires(X x) { x + x; };
		template <class X>
		concept Swapped = requires { X::make(Azimuth::Value<double>{1}, Radius::Value<double>{2}); };
		template <class A, class B>
		concept DomainPair = requires { typename Domain<void, A, B>; };
		using C = Coordinates<Polar<>>;
		static_assert(!Add<C> && !Swapped<C> && !DomainPair<Azimuth, SignedAzimuth>);
	} // namespace
	bool coordinate_axes()
	{
		constexpr auto half = std::numbers::pi / 2;
		auto p = C::make({2}, {-half});
		return p && p->get<Radius>().value == 2 && p->get<Azimuth>().value == 3 * half && !C::make({-1}, {1}) &&
		       !C::make({0}, {NAN}) && inclination<double>({0})->value == half && !inclination<double>({2});
	}
} // namespace almond::math::tests
