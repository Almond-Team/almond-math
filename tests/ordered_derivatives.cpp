#include "almond/math/coordinates/atlas.hpp"
#include "almond/math/ga/calculus.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool ordered_derivatives()
	{
		using namespace ga;
		using namespace coordinates;
		auto op = calculus::on_chart(cartesian<3>());
		using V = decltype(op)::V;
		using A = Ega3<>;
		auto x = *decltype(op)::Point::make({1}, {0}, {0});
		auto sparse = []<class T>(const Element<V, T>& u)
		{
			return SparseMV<A, T, 2>{{u[0]}};
		};
		auto dense = []<class T>(const Element<V, T>& u)
		{
			DenseMV<A, T> out;
			out[2] = u[0];
			return out;
		};
		auto product = []<class T>(const Element<V, T>& u)
		{
			return geometric_product(SparseMV<A, T, 2>{{coefficient_traits<T>::one()}}, SparseMV<A, T, 1>{{u[0]}});
		};
		auto bivec = []<class T>(const Element<V, T>& u)
		{
			return SparseMV<A, T, 3>{{u[0]}};
		};
		auto left = geometric_derivative(op, sparse, x).value();
		auto right = geometric_derivative<Side::right>(op, sparse, x).value();
		auto d = geometric_derivative(op, dense, x).value();
		auto b = geometric_derivative(op, bivec, x).value();
		if (left.coefficient(3) != 1 || right.coefficient(3) != -1 || d[3] != 1 || grade<1>(b).coefficient(2) != 1 ||
		    grade<3>(b).coefficient(7) != 0 || geometric_derivative<Side::right>(op, bivec, x)->coefficient(2) != -1 ||
		    directional(op, product, x, x.components())->coefficient(3) != -1 ||
		    geometric_derivative(op, product, x)->coefficient(2) != -1)
			return false;
		auto pol = calculus::on_chart(polar<>());
		auto p = *decltype(pol)::Point::make({2}, {1});
		auto radial = []<class S, class B>(const Element<S, B>&)
		{
			return calculus::local::direction<B, S>(0);
		};
		auto fixed = []<class S, class B>(const Element<S, B>& u)
		{
			using std::cos;
			using std::sin;
			Element<S, B> v;
			v[0] = cos(u[1]);
			v[1] = -sin(u[1]);
			return v;
		};
		auto check = [&](auto field, double a)
		{
			auto moving = moving_vector<Basis::orthonormal>(pol, field);
			auto r = geometric_derivative(
						 pol,
						 [&]<class S, class B>(const Element<S, B>& y)
						 {
							 auto v = moving(y);
							 return SparseMV<Ega2<>, B, 1, 2>{{v[0], v[1]}};
						 },
						 p)
			             .value();
			return std::abs(r.coefficient(0) - a) < 1e-10 && std::abs(r.coefficient(3)) < 1e-10;
		};
		auto c = spherical<>();
		auto patch = restrict_axes<1, 2>(c, *decltype(c)::Arguments::make({1}, {1}, {1}));
		auto surf = calculus::on_chart(patch);
		auto u = *decltype(surf)::Point::make({1}, {1});
		auto parts = surface_derivative(surf, moving_vector(surf, radial), u, radial(u.components())).value();
		return check(radial, .5) && check(fixed, 0) && linalg::length(parts.tangential) < 1e-10 &&
		       linalg::length(parts.normal + patch.formula(u.components())) < 1e-10 &&
		       linalg::length(parts.ambient - parts.normal - parts.tangential) < 1e-10;
	}
} // namespace almond::math::tests
