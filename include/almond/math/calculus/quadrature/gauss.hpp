#pragma once
#include <array>
#include <utility>
namespace almond::math::calculus::quadrature
{
	template <class T>
	constexpr auto rule2 =
		std::array<std::pair<T, T>, 2>{{{T(-.5773502691896257645), 1}, {T(.5773502691896257645), 1}}};
	/// Interior Gauss-Legendre pairs avoid evaluating singular coordinate endpoints.
	template <class T>
	constexpr auto rule3 = std::array<std::pair<T, T>, 3>{
		{{T(-.774596669241483377), T(5) / 9}, {0, T(8) / 9}, {T(.774596669241483377), T(5) / 9}}};
	template <class T>
	constexpr auto rule5 = std::array<std::pair<T, T>, 5>{{{T(-.906179845938663993), T(.236926885056189088)},
	                                                       {T(-.538469310105683091), T(.478628670499366468)},
	                                                       {0, T(128) / 225},
	                                                       {T(.538469310105683091), T(.478628670499366468)},
	                                                       {T(.906179845938663993), T(.236926885056189088)}}};

} // namespace almond::math::calculus::quadrature
