#include <array>

#include "almond/math/geometry/aabb.hpp"
#include "almond/math/interop/multiprecision.hpp"
#include "almond/math/linalg/matrix_ops.hpp"
#include "almond/math/numbers/interval_arithmetic.hpp"

namespace
{
	using namespace almond::math;
	using namespace interval;
	using namespace multiprecision;
	template <class T>
	auto encloses(const Result<T>& result, const Rational& exact) -> bool
	{
		if (!result || result->empty())
			return false;
		return (std::isinf(result->lower()) || *from_binary(result->lower()) <= exact) &&
		       (std::isinf(result->upper()) || *from_binary(result->upper()) >= exact);
	}
	template <class T>
	auto corners() -> bool
	{
		using I = Interval<T>;
		const auto high = std::numeric_limits<T>::max(), tiny = std::numeric_limits<T>::denorm_min();
		const std::array ranges{*I::make(-T(.3), T(.1)), *I::make(T(.4), T(.9)), *I::make(-high, high),
		                        *I::point(high),         *I::point(2),           *I::point(T(.5)),
		                        *I::point(tiny),         *I::make(-tiny, tiny),  *I::point(-T{})};
		for (auto a : ranges)
		{
			for (T x : {a.lower(), a.upper()})
			{
				const auto v = *from_binary(x);
				if (!encloses(interval::square(a), v * v) || !encloses(interval::powi(a, 3), v * v * v) ||
				    !encloses(interval::powi(a, 4), v * v * v * v) || !encloses(interval::absolute(a), abs(v)))
					return false;
				if (!a.contains(0) && !encloses(interval::powi(a, -2), Rational{1} / (v * v)))
					return false;
			}
			for (auto b : ranges)
			{
				const auto plus = add(a, b), minus = subtract(a, b), times = multiply(a, b);
				for (T x : {a.lower(), a.upper()})
					for (T y : {b.lower(), b.upper()})
					{
						const auto u = *from_binary(x), v = *from_binary(y);
						if (!b.contains(0) && !encloses(interval::divide(a, b), u / v))
							return false;
						if (!encloses(plus, u + v) || !encloses(minus, u - v) || !encloses(times, u * v))
							return false;
					}
			}
		}
		return true;
	}

	template <class T>
	auto affine_bounds() -> bool
	{
		namespace g = almond::math::geometry;
		using P = g::Point<T>;
		using B = g::Aabb<T>;
		const auto point = [](T x, T y, T z)
		{
			return P{linalg::make_vec(x, y, z)};
		};
		const auto low = point(-1, 0, 0), high = point(2, 3, 1);
		const auto box = *B::make(low, high);
		g::Affine<T> map{};
		map.linear(0, 0) = -2;
		map.linear(0, 1) = 1;
		map.linear(1, 1) = T(-.3);
		map.linear(1, 2) = T(.7);
		map.translation = g::Displacement<T>{linalg::make_vec(T(.5), T(.1), T{})};
		const auto image = g::transform_bounds(map, box);
		if (!image || image->minimum().coordinates()[0] > -3.5 || image->maximum().coordinates()[0] < 5.5)
			return false;
		for (unsigned mask = 0; mask < 8; ++mask)
			for (unsigned row = 0; row < 3; ++row)
			{
				Rational exact = *from_binary(map.translation.coordinates()[row]);
				for (unsigned k = 0; k < 3; ++k)
				{
					const auto x = (mask & (1u << k)) ? high.coordinates()[k] : low.coordinates()[k];
					exact += *from_binary(x) * *from_binary(map.linear(row, k));
				}
				if (*from_binary(image->minimum().coordinates()[row]) > exact ||
				    *from_binary(image->maximum().coordinates()[row]) < exact)
					return false;
			}
		const auto edge = point(std::numeric_limits<T>::max(), 0, 0);
		const auto single = *B::make(edge, edge);
		const auto overflow = g::transform_bounds(map, single);
		if (overflow || overflow.error() != NumericError::out_of_range)
			return false;
		map.linear = linalg::identity<VectorSpace<3>, T>();
		map.translation = {};
		const auto kept = g::transform_bounds(map, single);
		const auto direction = *g::UnitDirection<T>::make(g::Direction<T>{linalg::make_vec(T{1}, T{}, T{})});
		const auto hit = g::intersect(*g::Ray<T>::make(point(-2, 0, 0), direction), box);
		return kept && g::contains(*kept, edge) && hit && *hit && (*hit)->begin == 1 && (*hit)->end == 4;
	}
} // namespace
auto interval_exact() -> bool
{
	return corners<float>() && corners<double>() && affine_bounds<float>() && affine_bounds<double>();
}
