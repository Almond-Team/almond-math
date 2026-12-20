
#include "almond/math/ga/differential.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		auto ega_field() -> bool
		{
			const auto p = linalg::make_vec(2., 3., 5.);
			auto v = [](const auto& x)
			{
				return linalg::make_vec(x[0] * x[0] - x[1], x[0], x[1] * x[2]);
			};
			auto f = [](const auto& x)
			{
				return x[0] * x[1] * x[2];
			};
			auto z = [](const auto& x)
			{
				return linalg::make_vec(x[2], x[0] - x[0], x[1] - x[1]);
			};
			calculus::Nabla<VectorSpace<3>, double> n;
			auto d = ga::ega3::geometric_derivative(v, p);
			static_assert(decltype(d)::support == std::array<std::size_t, 4>{0, 3, 5, 6});
			auto dz = ga::ega3::geometric_derivative(z, p);
			auto g = ga::ega3::geometric_derivative(f, p);
			auto grad = n.gradient(f, p), curl = n.curl(v, p);
			for (std::size_t i = 0; i < 3; ++i)
				if (grad[i] != g.coefficients()[i])
					return false;
			return d.coefficients() == std::array<double, 4>{7, 2, 0, 5} && d.coefficient(0) == n.divergence(v, p) &&
			       d.coefficient(6) == curl[0] && -d.coefficient(5) == curl[1] && d.coefficient(3) == curl[2] &&
			       dz.coefficient(5) == -1 && n.curl(z, p)[1] == 1;
		}
		template <typename Model, std::size_t Mask, typename T>
		auto compare(T g, T h) -> bool
		{
			using M = ga::SparseMV<Model, T, 1, Mask>;
			M a{{1, 2}}, b{{2, -3}}, u{{4, -1}}, v{{-2, 1}};
			auto value = ga::geometric_product(a, b);
			auto j = ga::product_jvp(a, b, u, v);
			static_assert(decltype(j)::support == std::array<std::size_t, 2>{0, 1 + Mask});
			auto [l, r] = ga::product_vjp(a, b, {{3, -2}});
			auto pairing = 4 * l.weights[0] - l.weights[1] - 2 * r.weights[0] + r.weights[1];
			return value.coefficient(0) == 2 * g - 6 * h && value.coefficient(1 + Mask) == -7 &&
			       j.coefficient(0) == 6 * g + 5 * h && j.coefficient(1 + Mask) == -5 && l.weights[0] == 6 * g + 6 &&
			       l.weights[1] == -9 * h + 4 && r.weights[0] == 3 * g + 4 && r.weights[1] == 6 * h - 2 &&
			       pairing == 3 * j.coefficient(0) - 2 * j.coefficient(1 + Mask);
		}
		auto products() -> bool
		{
			using E0 = ga::SparseMV<ga::Pga3<>, double, 1>;
			using E1 = ga::SparseMV<ga::Pga3<>, double, 2>;
			E0 a{{2}}, d{{4}};
			E1 b{{3}};
			auto zero = ga::product_jvp(a, d, d, a);
			auto [u, v] = ga::product_vjp(a, d, {});
			auto [l, r] = ga::product_vjp(a, b, {{1}});
			return zero.support.empty() && ga::geometric_product(a, d).coefficient(0) == 0 && u.weights[0] == 0 &&
			       v.weights[0] == 0 && l.weights[0] == 3 && r.weights[0] == 2 &&
			       ga::geometric_product(a, b).coefficient(3) == 6 && compare<ga::Ega3<>, 2, float>(1, 1) &&
			       compare<ga::Pga3<>, 2, float>(0, 1) && compare<ga::Cga3<>, 16, float>(1, -1) &&
			       compare<ga::Ega3<>, 2, double>(1, 1) && compare<ga::Pga3<>, 2, double>(0, 1) &&
			       compare<ga::Cga3<>, 16, double>(1, -1);
		}
	} // namespace
	auto ga_differential() -> bool
	{
		return products() && ega_field();
	}
} // namespace almond::math::tests
