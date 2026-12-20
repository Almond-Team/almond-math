#include "almond/math/lie/adjoint.hpp"
#include "almond/math/lie/algebra.hpp"
#include "almond/math/lie/spin.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace lie;
		template <typename T>
		constexpr T eps = 256 * std::numeric_limits<T>::epsilon();
		template <typename F, typename T>
		auto generators(std::size_t count, std::size_t positive = 0) -> bool
		{
			using X = Tangent<F, T>;
			if (count != dimension<F> || X::basis(count))
				return false;
			if (count == 0 && !vee<F>(hat(X{})))
				return false;
			for (std::size_t i = 0; i < count; ++i)
			{
				auto x = *X::basis(i);
				auto m = hat(x);
				auto y = vee<F>(m);
				if (!y)
					return false;
				for (std::size_t j = 0; j < count; ++j)
					if (std::abs(x[j] - (*y)[j]) > eps<T>)
						return false;
				if constexpr (std::same_as<F, Linear<F::n, true>>)
				{
					T trace{};
					for (std::size_t j = 0; j < F::n; ++j)
						trace += m(j, j);
					if (trace != 0)
						return false;
				}
				if (positive)
					for (std::size_t j = 0; j < F::n; ++j)
						for (std::size_t k = 0; k < F::n; ++k)
							if (m(j, k) * (j < positive ? 1 : -1) + m(k, j) * (k < positive ? 1 : -1) != 0)
								return false;
			}
			return true;
		}
		template <typename T>
		auto coordinates() -> bool
		{
			auto invalid = linalg::identity<VectorSpace<3>, T>();
			if (vee<Linear<3, true>>(invalid) || vee<Motion<2>>(invalid) || vee<Orthogonal<2, 1>>(invalid))
				return false;
			auto x = *Tangent<Motion<3>, T>::basis(2);
			x[5] = 3;
			auto m = hat(x);
			return m(1, 0) == 1 && m(0, 1) == -1 && m(2, 3) == 3 && generators<Rotation<2>, T>(1, 2) &&
			       generators<Rotation<3>, T>(3, 3) && generators<Rotation<4>, T>(6, 4) &&
			       generators<Motion<2>, T>(3) && generators<Motion<3>, T>(6) && generators<Similarity<2>, T>(4) &&
			       generators<Similarity<3>, T>(7) && generators<Similarity<5>, T>(16) && generators<Linear<3>, T>(9) &&
			       generators<Linear<3, true>, T>(8) && generators<Linear<1, true>, T>(0) &&
			       generators<Orthogonal<1, 0>, T>(0) && generators<Orthogonal<2, 1>, T>(3, 2) &&
			       generators<Orthogonal<3, 1, true>, T>(6, 3) && generators<Orthogonal<4, 1>, T>(10, 4);
		}
		template <typename T>
		auto spin_algebra() -> bool
		{
			const auto x = *Tangent<Cover<2>, T>::basis(0);
			if (differential(x).imaginary != T{0.5} || hat(x)(1, 0) != 1 || bivector(x)[0] != T{-0.5})
				return false;
			for (std::size_t i = 0; i < 3; ++i)
			{
				auto v = *Tangent<Cover<3>, T>::basis(i);
				auto m = differential(v);
				auto sum = m + linalg::hermitian_adjoint(m);
				if (m(0, 0) + m(1, 1) != numbers::Complex<T>{} || (*spin_generator(bivector(v)))[i] != 1)
					return false;
				for (std::size_t j = 0; j < 2; ++j)
					for (std::size_t k = 0; k < 2; ++k)
						if (sum(j, k) != numbers::Complex<T>{})
							return false;
			}
			using X = Tangent<Cover<4>, T>;
			for (std::size_t i = 0; i < 3; ++i)
				for (std::size_t j = 3; j < 6; ++j)
				{
					auto a = hat(*X::basis(i)), b = hat(*X::basis(j));
					if (linalg::frobenius_norm(linalg::compose(a, b) - linalg::compose(b, a)) != 0)
						return false;
				}
			auto v = *X::basis(1) + *X::basis(3);
			auto [a, b] = differential(v);
			linalg::Quat<T> q{1, 2, -3, 4};
			auto result = a * q - q * b;
			return generators<Cover<2>, T>(1, 2) && generators<Cover<3>, T>(3, 3) && generators<Cover<4>, T>(6, 4) &&
			       linalg::length(linalg::apply(hat(v), q.coefficients()) - result.coefficients()) < eps<T> &&
			       linalg::frobenius_norm(hat(*spin_generator(bivector(v))) - hat(v)) < eps<T>;
		}
		template <typename F, typename T>
		auto laws(const Group<F, T>& g) -> bool
		{
			Tangent<F, T> x, y, z;
			Cotangent<F, T> mu;
			for (std::size_t i = 0; i < x.size; ++i)
			{
				x[i] = static_cast<T>(i + 1);
				y[i] = static_cast<T>(i % 3);
				z[i] = static_cast<T>(i % 2);
				mu[i] = static_cast<T>(i % 5);
			}
			const auto a = ad(x, y), b = ad(y, z), c = ad(z, x);
			if (!a || !b || !c)
				return false;
			auto jacobi = *bracket(*a, z) + *bracket(*b, x) + *bracket(*c, y);
			auto u = adjoint(g, x), v = adjoint(g, y);
			auto dual = coadjoint(g, mu);
			if (!dual || !u || !v || std::abs(pair(*dual, *u) - pair(mu, x)) > eps<T>)
				return false;
			auto expected = linalg::compose(hat(x), hat(y)) - linalg::compose(hat(y), hat(x));
			return linalg::frobenius_norm(hat(jacobi)) < eps<T> &&
			       linalg::frobenius_norm(hat(*a) - expected) < eps<T> &&
			       linalg::frobenius_norm(hat(*adjoint(g, *a)) - hat(*bracket(*u, *v))) < eps<T> &&
			       linalg::length(linalg::apply(*adjoint_matrix(g), x.data) - u->data) < eps<T>;
		}
		template <typename T>
		auto transport() -> bool
		{
			auto m = SE<3, T>::identity().matrix();
			m(0, 3) = 2;
			m(1, 3) = 3;
			auto h = SE<3, T>::from_matrix(m);
			Tangent<Motion<3>, T> v;
			v[2] = v[5] = 1;
			auto moved = adjoint(*h, v);
			auto s = SL<3, T>::identity().matrix();
			s(1, 0) = 2;
			auto g = SL<3, T>::from_matrix(s);
			return moved && (*moved)[3] == 3 && (*moved)[4] == -2 && (*moved)[5] == 1 && laws(*h) && laws(*g) &&
			       laws(Spin<4, T>::identity()) && laws(Sim<2, T>::identity()) && laws(O<2, 1, T>::identity());
		}
	} // namespace
	auto lie_algebras() -> bool
	{
		return transport<float>() && transport<double>() && spin_algebra<float>() && spin_algebra<double>() &&
		       coordinates<float>() && coordinates<double>();
	}
} // namespace almond::math::tests
