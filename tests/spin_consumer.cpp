#include "almond/math/geometry/section.hpp"
#include "almond/math/linalg/givens.hpp"
#include "almond/math/numbers/split_matrix.hpp"
#include "almond/math/spin/lift.hpp"
#include "almond/math/spin/module.hpp"
#include "almond/math/spin/spin2.hpp"
#include "almond/math/spin/spin3.hpp"
#include "almond/math/spin/spin4.hpp"
#include "cases/tesseract.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace spin;
		template <typename T>
		concept SelfProduct = requires(T v) { v * v; };
		static_assert(!SelfProduct<Spinor<Module::pauli>>);
		static_assert(!std::same_as<Spinor<Module::left>, Spinor<Module::right>>);
		static_assert(std::same_as<Number<numbers::QuaternionAlgebra<-1>>, linalg::Quat<float>>);
		static_assert(std::same_as<Spinor<Module::phase>::coefficient_type, numbers::Complex<float>>);
		template <typename T>
		constexpr T eps = 128 * std::numeric_limits<T>::epsilon();
		template <typename T>
		auto modules() -> bool
		{
			const linalg::Quat<T> q{0, 0, -1, 0};
			auto s = Spin3<T>{*linalg::UnitQuat<T>::from_quat(q)};
			return s.raw() == q && s.opposite().raw() == -q && s.raw().coefficients()[2] == -1;
		}
		template <typename T>
		auto split() -> bool
		{
			using namespace numbers;
			using Q = SplitQuat<T>;
			using C = SplitComplex<T>;
			const std::array basis{Q{1, 0, 0, 0}, Q{0, 1, 0, 0}, Q{0, 0, 1, 0}, Q{0, 0, 0, 1}};
			for (auto a : basis)
				for (auto b : basis)
				{
					auto m = split_matrix(a), n = split_matrix(b);
					if (*split_quat_from(m) != a ||
					    linalg::frobenius_norm(linalg::compose(m, n) - split_matrix(a * b)) > eps<T> ||
					    linalg::frobenius_norm(m + n - split_matrix(a + b)) > eps<T> ||
					    linalg::determinant(m) != quadratic_form(a))
						return false;
				}
			C a{T{1.25}, T{0.75}}, b{1, 1};
			auto m = split_matrix(a), g = linalg::identity<VectorSpace<2>, T>();
			g(1, 1) = -1;
			auto q = split_matrix(Q{a.real, 0, a.imaginary, 0});
			return *split_complex_from(m) == a && !split_complex_from(g) &&
			       std::abs(linalg::determinant(m) - 1) < eps<T> && linalg::determinant(q) == 1 &&
			       linalg::determinant(split_matrix(b)) == 0 && linalg::determinant(split_matrix(Q{1, 0, 1, 0})) == 0 &&
			       linalg::frobenius_norm(linalg::compose(m, split_matrix(b)) - split_matrix(a * b)) == 0 &&
			       linalg::frobenius_norm(linalg::compose(linalg::transpose(m), linalg::compose(g, m)) - g) == 0;
		}
		template <typename T>
		auto phase() -> bool
		{
			const T angle = std::acos(T{});
			auto s = Spin2<T>::rotation(angle);
			const auto e = linalg::make_vec(T{1}, T{});
			Spinor<Module::phase, T> psi;
			psi[0] = {1, 0};
			auto r = s->rotor();
			ga::SparseMV<ga::Ega2<>, T, 1> axis{{1}};
			auto acted = ga::geometric_product(ga::geometric_product(r, axis), ga::reverse(r));
			auto givens = linalg::Givens<VectorSpace<2>, T>::make(0, 1, angle);
			return s->apply(psi)[0] == s->raw() && s->opposite().apply(psi)[0] == -s->raw() &&
			       std::abs(s->raw().real - std::sqrt(T{0.5})) < eps<T> &&
			       std::abs(acted.coefficient(2) - 1) < eps<T> && std::abs(s->opposite().apply(e)[1] - 1) < eps<T> &&
			       linalg::frobenius_norm(givens->matrix() - s->matrix()) < eps<T> && !Spin2<T>::make({2, 0});
		}
		template <typename T>
		auto pauli() -> bool
		{
			using C = numbers::Complex<T>;
			using U = linalg::UnitQuat<T>;
			Spin3<T> j{*U::from_quat({0, 0, 1, 0})}, p{*U::from_quat({1, 2, -3, 4})};
			Spinor<Module::pauli, T> psi;
			psi[0] = {1, 0};
			auto i = linalg::make_vec(T{1}, T{}, T{});
			if (spin::apply(j, psi)[1] != C{1, 0} || spin::apply(j.opposite(), psi)[1] != C{-1, 0} ||
			    spin::apply(j, i)[0] != -1 || spin::apply(j.opposite(), i)[0] != -1)
				return false;
			auto a = su2(p);
			auto unit = linalg::compose(linalg::hermitian_adjoint(a), a);
			auto mul = linalg::compose(a, su2(j));
			auto expected = su2(spin::compose(p, j));
			auto small = [](C v)
			{
				return std::hypot(v.real, v.imaginary) < eps<T>;
			};
			for (std::size_t row = 0; row < 2; ++row)
				for (std::size_t col = 0; col < 2; ++col)
					if (!small(unit(row, col) - C{row == col ? T{1} : T{}}) ||
					    !small(mul(row, col) - expected(row, col)))
						return false;
			if (!small(a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0) - C{1}) || from_su2(su2(j.opposite()))->raw() != -j.raw())
				return false;
			a(1, 1) = {2, 0};
			return !from_su2(a);
		}
		template <typename T>
		auto double_rotation() -> bool
		{
			using S = Spin4<T>;
			using U = typename S::Unit;
			using V = VectorSpace<4>;
			using G = linalg::Givens<V, T>;
			auto i = *U::from_quat({0, 1, 0, 0}), j = *U::from_quat({0, 0, 1, 0});
			S pair{i, j};
			auto one = linalg::make_vec(T{1}, T{}, T{}, T{});
			Spinor<Module::left, T> l;
			l[0] = {1, 0};
			Spinor<Module::right, T> r;
			r[0] = {1, 0};
			if (pair.apply(one)[3] != -1 || pair.apply(l)[0] != numbers::Complex<T>{0, 1} ||
			    pair.apply(r)[1] != numbers::Complex<T>{1, 0})
				return false;
			if (S::from_rotor(Even4<T>{{1, 1, 0, 0, 0, 0, 0, 0}}))
				return false;
			const auto half = std::acos(T{});
			for (auto beta : {half, 2 * half})
			{
				auto matrix = G::compose_sequence(std::array{*G::make(0, 1, half), *G::make(2, 3, beta)});
				auto g = S::lift(matrix, canonical_lift);
				if (!g || linalg::frobenius_norm(g->matrix() - matrix) > eps<T> ||
				    std::abs(g->left.raw().real() - std::abs(std::cos((half + beta) / 2))) > eps<T>)
					return false;
				auto rotor = g->rotor();
				auto back = S::from_rotor(rotor);
				if (!back || linalg::frobenius_norm(back->matrix() - matrix) > eps<T>)
					return false;
				auto check = [&]<std::size_t K>()
				{
					for (std::size_t k = 0; k < exterior::PowerSpace<V, K>::size; ++k)
					{
						auto v = *exterior::basis_element<V, K, T>(k);
						auto x = ga::embed_exterior<ga::Ega4<>>(v);
						auto result = ga::geometric_product(ga::geometric_product(rotor, x), ga::reverse(rotor));
						auto reference = ga::to_dense(ga::embed_exterior<ga::Ega4<>>(exterior::pushforward(matrix, v)));
						for (std::size_t m = 0; m < 16; ++m)
							if (std::abs(result.coefficient(m) - reference[m]) > eps<T>)
								return false;
					}
					return true;
				};
				if (!check.template operator()<1>() || !check.template operator()<2>())
					return false;
			}
			auto reflected = linalg::identity<V, T>();
			reflected(0, 0) = -1;
			return !S::lift(reflected, canonical_lift);
		}
		template <typename T>
		auto lifting() -> bool
		{
			auto a = Spin2<T>::identity();
			auto b = Spin3<T>::identity();
			auto c = Spin4<T>::identity();
			for (std::size_t i = 0; i <= 64; ++i)
			{
				auto rotation = [&]<std::size_t N>()
				{
					return linalg::Givens<VectorSpace<N>, T>::make(0, 1, static_cast<T>(i) * std::acos(T{-1}) / 16)
					    ->matrix();
				};
				auto next2 = lift(rotation.template operator()<2>(), a);
				auto next3 = lift(rotation.template operator()<3>(), b);
				auto next4 = lift(rotation.template operator()<4>(), c);
				if (!next2 || !next3 || !next4)
					return false;
				a = *next2;
				b = *next3;
				c = *next4;
				if (i == 32 || i == 64)
				{
					const T sign = i == 32 ? T{-1} : T{1};
					if (std::abs(a.raw().real - sign) > eps<T> || std::abs(b.raw().real() - sign) > eps<T> ||
					    std::abs(c.left.raw().real() - sign) > eps<T> || std::abs(c.right.raw().real() - sign) > eps<T>)
						return false;
				}
			}
			using U = linalg::UnitQuat<T>;
			auto plus = *U::from_quat({T{4}, T{3}, 0, 0}), minus = *U::from_quat({T{-4}, T{3}, 0, 0});
			auto id = Spin4<T>::identity();
			Spin4<T> tie{plus, minus}, end{minus, plus};
			if (lift(tie.matrix(), id) || !interpolate(id, end, T{0.5}) ||
			    interpolate(id, end, 1)->left.raw() != minus.raw() ||
			    interpolate(id, end, 0)->right.raw() != id.right.raw())
				return false;
			Spin4<T> antipode{*U::from_quat({-1, 0, 0, 0}), id.right};
			if (interpolate(id, antipode, T{0.5}))
				return false;
			auto v = linalg::make_vec(T{1}, T{}, T{}, T{});
			auto flip = end;
			flip.left = *U::from_quat(-flip.left.raw());
			return linalg::length(end.apply(v) + flip.apply(v)) < eps<T> &&
			       linalg::length(end.apply(v) - end.opposite().apply(v)) < eps<T> &&
			       alignment(end, end.opposite()) < T{-1};
		}
		template <typename T>
		auto rotating_slice() -> bool
		{
			Tesseract<T> cube;
			auto m = linalg::Givens<VectorSpace<4>, T>::make(0, 3, static_cast<T>(0.3))->matrix();
			auto pair = Spin4<T>::lift(m, canonical_lift);
			auto rotor = pair->rotor();
			for (auto& p : cube.vertices)
			{
				const auto& v = p.coordinates();
				auto value = pair->apply(v);
				ga::Homogeneous<ga::Ega4<>, 1, T> x{{v[0], v[1], v[2], v[3]}};
				auto r = ga::geometric_product(ga::geometric_product(rotor, x), ga::reverse(rotor));
				if (linalg::length(value - linalg::apply(m, v)) > eps<T>)
					return false;
				for (std::size_t j = 0; j < 4; ++j)
					if (std::abs(value[j] - r.coefficient(std::size_t{1} << j)) > eps<T>)
						return false;
				p = typename Tesseract<T>::Position{value};
			}
			auto cut = section(*cube.slice(0), cube.vertices, cube.edges);
			if (!cut || cut->count != 8)
				return false;
			for (std::size_t j = 0; j < 8; ++j)
				if (std::abs(std::abs(cut->vertices[j].coordinates[0]) - 1 / m(0, 0)) > eps<T>)
					return false;
			return true;
		}
	} // namespace
	auto spin_consumer() -> bool
	{
		return rotating_slice<float>() && rotating_slice<double>() && lifting<float>() && lifting<double>() &&
		       double_rotation<float>() && double_rotation<double>() && pauli<float>() && pauli<double>() &&
		       phase<float>() && phase<double>() && split<float>() && split<double>() && modules<float>() &&
		       modules<double>();
	}
} // namespace almond::math::tests
