#include "almond/math/lie/exp.hpp"
#include "almond/math/lie/jacobian.hpp"
#include "almond/math/lie/matrix_functions.hpp"
#include "almond/math/lie/path.hpp"
#include "almond/math/lie/sim_exp.hpp"
#include "almond/math/lie/small_jacobian.hpp"
#include "almond/math/lie/uncertainty.hpp"
#include "almond/math/lie/update.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace lie;
		template <typename T>
		constexpr T eps = 512 * std::numeric_limits<T>::epsilon();
		template <typename F, typename T>
		auto small() -> bool
		{
			using X = Tangent<F, T>;
			for (std::size_t i = 0; i <= X::size; ++i)
			{
				auto x = X::basis(i).value_or(X{}) * T{0.125};
				auto g = matrix_exp(x);
				if (!g)
					return false;
				auto y = matrix_log(*g);
				if (!y || linalg::frobenius_norm(hat(*y) - hat(x)) > eps<T>)
					return false;
			}
			return true;
		}
		template <typename T>
		auto matrix_functions() -> bool
		{
			auto m = SL<2, T>::identity().matrix();
			m(0, 0) = -2;
			m(1, 1) = T{-0.5};
			auto bad = matrix_log(*SL<2, T>::from_matrix(m));
			if (bad || bad.error() != NumericError::branch_cut)
				return false;
			auto off = matrix_log(*SOMap<1, 1, T>::from_matrix(-SL<2, T>::identity().matrix()));
			if (off || off.error() != NumericError::wrong_component)
				return false;
			m = SL<2, T>::identity().matrix();
			m(0, 1) = T{0.5};
			auto h = *SL<2, T>::from_matrix(m);
			if (!matrix_log(h) || matrix_log(h, 1).error() != NumericError::no_convergence)
				return false;
			return small<Rotation<2>, T>() && small<Rotation<3>, T>() && small<Rotation<4>, T>() &&
			       small<Motion<2>, T>() && small<Motion<3>, T>() && small<Cover<2>, T>() && small<Cover<3>, T>() &&
			       small<Cover<4>, T>() && small<Similarity<2>, T>() && small<Similarity<3>, T>() &&
			       small<Similarity<5>, T>() && small<Linear<3>, T>() && small<Linear<3, true>, T>() &&
			       small<Linear<1, true>, T>() && small<Orthogonal<1, 0>, T>() && small<Orthogonal<1, 1>, T>() &&
			       small<Orthogonal<2, 1, true>, T>() && small<Orthogonal<3, 1, true>, T>() &&
			       small<Orthogonal<4, 1>, T>();
		}
		template <typename T>
		auto rotations() -> bool
		{
			const auto pi = std::numbers::pi_v<T>;
			const auto h = std::sqrt(std::numeric_limits<T>::epsilon());
			auto trial = [&]<typename F>()
			{
				using X = Tangent<F, T>;
				for (auto x : {T{}, h, T{0.25}})
				{
					auto v = *X::basis(0) * x;
					if constexpr (F::affine)
						v[X::size - 1] = 1;
					auto a = lie::exp(v), b = matrix_exp(v);
					if (!a || !b || series::norm_one(a->matrix() - b->matrix()) > eps<T>)
						return false;
					auto y = lie::log(*a);
					if (!y || series::norm_one(hat(v) - hat(*y)) > eps<T>)
						return false;
				}
				return true;
			};
			if (!(trial.template operator()<Rotation<2>>() && trial.template operator()<Rotation<3>>() &&
			      trial.template operator()<Rotation<4>>() && trial.template operator()<Motion<2>>() &&
			      trial.template operator()<Motion<3>>() && trial.template operator()<Cover<2>>() &&
			      trial.template operator()<Cover<3>>() && trial.template operator()<Cover<4>>()))
				return false;
			const auto axis = *Tangent<Rotation<3>, T>::basis(2);
			auto exact = lie::exp(axis * pi), left = lie::exp(axis * (pi - h)), right = lie::exp(axis * (pi + h));
			if (lie::log(*exact) || (*lie::log(*left))[2] <= 0 || (*lie::log(*right))[2] >= 0)
				return false;
			auto old = linalg::log_rotation(*linalg::UnitQuat<T>::from_quat({0, 0, 0, -1}));
			if (std::abs(std::abs(old[2]) - pi) > eps<T>)
				return false;
			auto minus = []<std::size_t N>(T angle)
			{
				auto g = lie::exp(*Tangent<Cover<N>, T>::basis(0) * angle);
				return g && !lie::log(*g);
			};
			return minus.template operator()<2>(2 * pi) && minus.template operator()<3>(2 * pi) &&
			       minus.template operator()<4>(pi);
		}
		template <typename T>
		auto similarities() -> bool
		{
			auto test = []<std::size_t N>()
			{
				using X = Tangent<Similarity<N>, T>;
				for (T a : {T{}, std::numeric_limits<T>::epsilon(), T{0.25}})
					for (T s : {T{}, std::numeric_limits<T>::epsilon(), T{-0.5}})
					{
						X x;
						x[0] = a;
						x[x.size - N - 1] = 1;
						x[x.size - 1] = s;
						auto g = lie::exp(x), m = matrix_exp(x);
						if (!g || !m || series::norm_one(g->matrix() - m->matrix()) > eps<T>)
							return false;
						if (a == 0 && std::abs(g->translation()[0] - (s == 0 ? 1 : std::expm1(s) / s)) > eps<T>)
							return false;
						auto v = lie::log(*g);
						if (!v || series::norm_one(hat(x) - hat(*v)) > eps<T>)
							return false;
					}
				return true;
			};
			return test.template operator()<2>() && test.template operator()<3>() && test.template operator()<5>();
		}
		using World = geometry::frame::World;
		using View = geometry::frame::View;
		template <typename G, typename X>
		concept Right = requires(G g, X x) { lie::plus<Side::right>(g, x); };
		static_assert(!Right<SE<3, float, World, View>, Tangent<Motion<3>, float, View>>);
		template <typename T>
		auto updates() -> bool
		{
			using G = SE<3, T, World, View>;
			typename G::Matrix m;
			m(1, 0) = m(2, 2) = m(3, 3) = 1;
			m(0, 1) = -1;
			m(1, 3) = 2;
			auto g = G::from_matrix(m);
			Tangent<Motion<3>, T, World> x;
			x[0] = T{0.125};
			x[4] = T{0.25};
			x[5] = -1;
			auto y = transport<Side::right>(*g, x);
			if (!y)
				return false;
			auto a = lie::plus<Side::right>(*g, x), b = lie::plus<Side::left>(*g, *y);
			if (!a || !b ||
			    series::norm_one(linalg::compose(linalg::transpose(a->matrix()), a->matrix() - b->matrix())) > eps<T>)
				return false;
			auto u = lie::minus<Side::right>(*a, *g);
			auto v = lie::minus<Side::left>(*a, *g);
			return u && v && series::norm_one(hat(x - *u)) < eps<T> && series::norm_one(hat(*y - *v)) < eps<T> &&
			       series::norm_one(hat(*transport<Side::left>(*g, *y) - x)) < eps<T>;
		}
		template <typename T>
		auto jacobians() -> bool
		{
			static_assert(sizeof(Jacobian<Linear<8>, T>) == sizeof(T) * 3 * 8 * 8);
			auto test = []<typename F>()
			{
				Tangent<F, T> x, u;
				Cotangent<F, T> y;
				for (std::size_t i = 0; i < x.size; ++i)
				{
					x[i] = static_cast<T>(i % 3) * T{0.015625};
					u[i] = static_cast<T>(i % 4);
					y[i] = static_cast<T>(i % 5);
				}
				auto g = lie::exp(x);
				if (!g)
					return false;
				auto side = [&]<Side S>()
				{
					auto j = Jacobian<F, T>::make(x, S);
					if (!j)
						return false;
					auto v = j->apply(u);
					auto w = j->transpose(y);
					if (!v || !w || std::abs(pair(y, *v) - pair(*w, u)) > eps<T> * 32)
						return false;
					auto a = j->solve(*v);
					auto b = j->solve_transpose(*w);
					if (!a || !b)
						return false;
					const auto h = std::cbrt(std::numeric_limits<T>::epsilon()) / 4;
					auto high = lie::minus<S>(*lie::exp(x + u * h), *g), low = lie::minus<S>(*lie::exp(x - u * h), *g);
					if (!high || !low)
						return false;
					auto difference = (*high - *low) * (1 / (2 * h));
					for (std::size_t i = 0; i < x.size; ++i)
						if (std::abs((*a)[i] - u[i]) > eps<T> || std::abs((*b)[i] - y[i]) > eps<T> ||
						    std::abs(difference[i] - (*v)[i]) > 128 * h * h + eps<T>)
							return false;
					return true;
				};
				return side.template operator()<Side::left>() && side.template operator()<Side::right>();
			};
			return test.template operator()<Linear<4>>() && test.template operator()<Linear<3, true>>() &&
			       test.template operator()<Motion<3>>() && test.template operator()<Cover<4>>();
		}
		template <typename T>
		auto full_jacobians() -> bool
		{
			auto test = []<typename F>()
			{
				Tangent<F, T> x;
				Cotangent<F, T> y;
				for (std::size_t i = 0; i < x.size; ++i)
				{
					x[i] = static_cast<T>(i + 1) * T{0.125};
					y[i] = static_cast<T>(i);
				}
				auto j = SmallJacobian<F, T>::make(x, Side::right), k = SmallJacobian<F, T>::make(-x, Side::left);
				auto m = Jacobian<F, T>::make(x, Side::right);
				if (!j || !k || !m || series::norm_one(j->matrix() - k->matrix()) > eps<T>)
					return false;
				for (std::size_t i = 0; i < x.size; ++i)
				{
					auto e = *Tangent<F, T>::basis(i);
					auto v = j->apply(e);
					auto reference = m->apply(e);
					if (!reference || linalg::length((v - *reference).data) > eps<T> ||
					    std::abs(pair(y, v) - pair(j->transpose(y), e)) > eps<T> ||
					    linalg::length((*j->solve(v) - e).data) > eps<T>)
						return false;
				}
				auto b = j->solve_transpose(j->transpose(y));
				return b && std::abs((*b)[0]) < eps<T>;
			};
			Tangent<Motion<3>, T> v;
			v[5] = 2;
			auto j = SmallJacobian<Motion<3>, T>::make(v, Side::left);
			if (!j || j->matrix()(4, 0) != 1 || j->matrix()(3, 1) != -1 || j->matrix()(1, 3) != 0)
				return false;
			auto a = *Tangent<Rotation<3>, T>::basis(2) * std::numbers::pi_v<T>;
			using J = SmallJacobian<Rotation<3>, T>;
			if (!J::make(a, Side::left)->solve(a) || J::make(a * T{2}, Side::left)->solve(a))
				return false;
			return test.template operator()<Rotation<2>>() && test.template operator()<Rotation<3>>() &&
			       test.template operator()<Rotation<4>>() && test.template operator()<Motion<2>>() &&
			       test.template operator()<Motion<3>>() && test.template operator()<Cover<2>>() &&
			       test.template operator()<Cover<3>>() && test.template operator()<Cover<4>>() &&
			       test.template operator()<Similarity<2>>() && test.template operator()<Similarity<3>>();
		}
		template <typename T>
		auto uncertainty() -> bool
		{
			using F = Motion<3>;
			Covariance<F, T, World, Side::right> c;
			Information<F, T, World, Side::right> h;
			Tangent<F, T, World> x;
			for (std::size_t i = 0; i < 6; ++i)
			{
				c.value(i, i) = static_cast<T>(i + 1);
				h.value(i, i) = 1 / c.value(i, i);
				x[i] = static_cast<T>(i);
			}
			typename SE<3, T, World, View>::Matrix m;
			m(1, 0) = m(2, 2) = m(3, 3) = 1;
			m(0, 1) = -1;
			m(0, 3) = 2;
			auto g = SE<3, T, World, View>::from_matrix(m);
			auto sigma = transport(*g, c);
			auto info = transport(*g, h);
			if (!sigma || !info ||
			    series::norm_one(linalg::compose(sigma->value, info->value) -
			                     linalg::identity<Coordinates<F, View>, T>()) > eps<T>)
				return false;
			auto y = adjoint(*g, x);
			auto before = linalg::pair(linalg::apply(h.value, x.data), x.data);
			auto after = linalg::pair(linalg::apply(info->value, y->data), y->data);
			if (std::abs(before - after) > eps<T> * 8)
				return false;
			c.value(0, 0) = 0;
			auto singular = transport(*g, c);
			return singular && !linalg::try_inverse(singular->value) &&
			       linalg::frobenius_norm(transport(*g, *singular)->value - c.value) < eps<T>;
		}
		template <typename T>
		auto paths() -> bool
		{
			using G = SE<3, T>;
			auto translation = [](T v)
			{
				auto m = G::identity().matrix();
				m(1, 3) = v;
				return *G::from_matrix(m);
			};
			std::array keys{translation(0), translation(2), translation(4), translation(10)};
			if (cubic(keys, 0)->translation()[1] != 0 || cubic(keys, 1)->translation()[1] != 10 ||
			    std::abs(cubic(keys, T{0.5})->translation()[1] - T{3.5}) > eps<T>)
				return false;
			using S = Spin<4, T>;
			using U = linalg::UnitQuat<T>;
			S anti{spin::Spin4<T>{*U::from_quat({-1, 0, 0, 0}), U::identity()}};
			auto id = S::identity();
			if (cubic(std::array{id, anti, id, id}, T{0.5}) || !interpolate(id, anti, T{1}))
				return false;
			S end{spin::Spin4<T>{*U::from_quat({-4, 3, 0, 0}), U::identity()}};
			auto previous = id;
			for (unsigned i = 1; i <= 16; ++i)
			{
				auto g = interpolate(id, end, static_cast<T>(i) / 16);
				if (!g || spin::alignment(g->representative(), previous.representative()) < T{1.9})
					return false;
				previous = *g;
			}
			auto m = SL<2, T>::identity().matrix();
			m(0, 0) = -2;
			m(1, 1) = T{-0.5};
			return previous.representative().left.raw() == end.representative().left.raw() &&
			       !interpolate(SL<2, T>::identity(), *SL<2, T>::from_matrix(m), T{0.5});
		}
	} // namespace
	auto lie_calculus() -> bool
	{
		return paths<float>() && paths<double>() && uncertainty<float>() && uncertainty<double>() &&
		       full_jacobians<float>() && full_jacobians<double>() && jacobians<float>() && jacobians<double>() &&
		       updates<float>() && updates<double>() && similarities<float>() && similarities<double>() &&
		       rotations<float>() && rotations<double>() && matrix_functions<float>() && matrix_functions<double>();
	}
} // namespace almond::math::tests
