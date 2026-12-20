#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <type_traits>

#include "almond/math/exterior/blade.hpp"
#include "almond/math/exterior/contraction.hpp"
#include "almond/math/exterior/duality.hpp"
#include "almond/math/exterior/map.hpp"
#include "almond/math/exterior/power.hpp"
#include "almond/math/linalg/givens.hpp"
#include "almond/math/tensor/power.hpp"
#include "almond/math/tensor/symmetry.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		template <typename T, std::size_t N>
		auto planes() -> bool
		{
			using Space = VectorSpace<N>;
			using G = linalg::Givens<Space, T>;
			const auto angle = std::numbers::pi_v<T> / 2;
			const auto a = G::make(0, 1, angle);
			const auto b = G::make(1, 2, angle);
			const auto c = G::make(2, 3, angle);
			if (!a || !b || !c || G::make(1, 1, angle) || G::make(0, N, angle) ||
			    G::make(0, 1, std::numeric_limits<T>::infinity()))
				return false;
			constexpr T eps = 32 * std::numeric_limits<T>::epsilon();
			Element<Space, T> e;
			e[0] = 1;
			const auto rotated = a->apply(e);
			const auto ab = G::compose_sequence(std::array{*a, *b});
			const auto ba = G::compose_sequence(std::array{*b, *a});
			auto independent = G::compose_sequence(std::array{*a, *c}) - G::compose_sequence(std::array{*c, *a});
			return std::abs(rotated[1] - 1) < eps && std::abs(rotated[0]) < eps && a->generator()(1, 0) == 1 &&
			       std::abs(a->inverse().apply(rotated)[0] - 1) < eps &&
			       std::abs(G::make(0, 1, -angle)->apply(e)[1] + 1) < eps &&
			       std::abs(G::make(1, 0, angle)->apply(e)[1] + 1) < eps && std::abs(ab(2, 0) - 1) < eps &&
			       std::abs(ba(1, 0) - 1) < eps && linalg::frobenius_norm(independent) < eps &&
			       std::abs(linalg::determinant(ab) - 1) < eps &&
			       linalg::frobenius_norm(ab - linalg::compose(b->matrix(), a->matrix())) < eps &&
			       std::abs(ab(N - 1, N - 1) - 1) < eps;
		}

		namespace ext = exterior;
		using Four = VectorSpace<4>;
		using TensorSquare = tensor::Power<Four, 2>;
		using ExteriorSquare = ext::KVector<Four, 2>;
		static_assert(TensorSquare::shape_type::size == 16 && ExteriorSquare::shape_type::size == 6);
		static_assert(!std::is_assignable_v<TensorSquare&, ExteriorSquare>);
		static_assert(!std::is_assignable_v<ExteriorSquare&, TensorSquare>);
		static_assert(ext::PowerSpace<Four, 2>::size == 6);
		static_assert(std::same_as<ext::Form<Four, 2>, Element<dual_t<ext::PowerSpace<Four, 2>>, float>>);
		static_assert(ext::axes<Four, 2>(2) == Index<2>{1, 2} && ext::axes<Four, 2>(3) == Index<2>{0, 3});
		static_assert(!ext::axes<Four, 2>(6));
		static_assert(ext::axes<VectorSpace<70>, 2>(2414) == Index<2>{68, 69});
		constexpr auto products() -> bool
		{
			const auto e1 = *ext::basis_element<Four, 1, float>(0);
			const auto e2 = *ext::basis_element<Four, 1, float>(1);
			const auto e34 = *ext::basis_element<Four, 2, float>(5);
			const auto unit = *ext::basis_element<Four, 0, float>(0);
			const auto e12 = ext::wedge(e1, e2);
			const auto top = ext::wedge(e12, e34);
			const auto zero = ext::wedge(top, e1);
			static_assert(decltype(zero)::size == 0 && decltype(zero)::degree == 5);
			tensor::Value<float, Four, Four> t;
			t(0, 1) = 1;
			return e12[0] == 1 && tensor::alternate(t)(0, 1) == 0.5F && ext::wedge(e2, e1)[0] == -1 &&
			       ext::wedge(e1, e1)[0] == 0 && top[0] == 1 && ext::wedge(unit, top)[0] == 1 &&
			       ext::wedge(e12 + e34, e12 + e34)[0] == 2;
		}
		static_assert(products());
		template <typename T>
		auto contractions() -> bool
		{
			using V = VectorSpace<3>;
			const auto e1 = *ext::basis_element<V, 1, T>(0);
			const auto e12 = *ext::basis_element<V, 2, T>(0);
			const auto dx = *ext::basis_element<dual_t<V>, 1, T>(0);
			if (ext::reverse(e12)[0] != -1 || ext::grade_involution(e12)[0] != 1 ||
			    ext::grade_involution(e1)[0] != -1 || ext::left_contract(dx, e12)[1] != 1 ||
			    ext::right_contract(e12, dx)[1] != -1)
				return false;
			const auto metric = linalg::Metric<V, T>::make(linalg::identity<V, T>()).value();
			linalg::Mat<3, 2, T> a;
			a(0, 0) = 1;
			a(1, 0) = 2;
			a(2, 0) = 3;
			a(0, 1) = 3;
			a(1, 1) = 2;
			a(2, 1) = 1;
			const auto blade = ext::wedge(ext::vector(linalg::column(a, 0)), ext::vector(linalg::column(a, 1)));
			const auto gram = ext::gram_determinant(metric, a);
			const auto eps = T{128} * std::numeric_limits<T>::epsilon();
			if (std::abs(gram / T{96} - 1) > eps || ext::squared_norm(metric, blade) != 96)
				return false;
			auto g = linalg::identity<V, T>();
			g(0, 1) = g(1, 0) = 1;
			g(1, 1) = 2;
			const auto weighted = linalg::Metric<V, T>::make(g).value();
			const auto lowered = ext::left_contract(weighted, e1, e12);
			return lowered[0] == -1 && lowered[1] == 1 && ext::right_contract(weighted, e12, e1)[0] == 1 &&
			       std::abs(ext::gram_determinant(weighted, a) - ext::squared_norm(weighted, blade)) < eps * T{512};
		}
		template <typename T>
		auto stars() -> bool
		{
			using V = VectorSpace<3>;
			const auto dx = *ext::basis_element<dual_t<V>, 1, T>(0);
			const auto xy = *ext::basis_element<dual_t<V>, 2, T>(0);
			auto matrix = linalg::identity<V, T>();
			const auto euclidean = linalg::Metric<V, T>::make(matrix).value();
			if (ext::hodge_star(euclidean, xy)->at({2}) != 1 ||
			    ext::hodge_star(euclidean, xy, ext::Orientation::negative)->at({2}) != -1)
				return false;
			matrix(2, 2) = -1;
			const auto lorentz = linalg::Metric<V, T>::make(matrix).value();
			auto star = ext::hodge_star(lorentz, dx);
			if (!star || ext::hodge_star(lorentz, *star)->at({0}) != -1 ||
			    ext::inverse_hodge_star(lorentz, *star)->at({0}) != 1)
				return false;
			matrix(2, 2) = 0;
			const auto singular = linalg::Metric<V, T>::make(matrix).value();
			if (ext::hodge_star(singular, dx) || ext::inverse_complement(ext::complement(dx))[0] != 1)
				return false;
			using Plane = VectorSpace<2>;
			const auto e = *ext::basis_element<dual_t<Plane>, 1, T>(0);
			if (ext::complement(ext::complement(e))[0] != -1 || ext::inverse_complement(ext::complement(e))[0] != 1)
				return false;
			linalg::Mat2<T> g;
			g(0, 0) = g(0, 1) = g(1, 0) = 1;
			g(1, 1) = 2;
			const auto skew = linalg::Metric<Plane, T>::make(g).value();
			const auto s = ext::hodge_star(skew, e);
			const auto eps = T{64} * std::numeric_limits<T>::epsilon();
			return s && std::abs((*s)[0] - 1) < eps && std::abs((*s)[1] - 2) < eps &&
			       std::abs(ext::hodge_star(skew, *s)->at({0}) + 1) < eps;
		}
		template <typename T>
		auto induced_maps() -> bool
		{
			using namespace linalg;
			using V = VectorSpace<3>;
			Mat<3, 2, T> a;
			a(0, 0) = 1;
			a(2, 1) = 2;
			const auto xz = *ext::basis_element<dual_t<V>, 2, T>(1);
			if (ext::pullback(a, xz)[0] != 2)
				return false;
			const auto xy = *ext::basis_element<V, 2, T>(0);
			const auto xyz = *ext::basis_element<V, 3, T>(0);
			const auto lost = ext::pushforward(transpose(a), xyz);
			static_assert(decltype(lost)::size == 0);
			Mat3<T> d;
			d(0, 0) = 2;
			d(1, 1) = 3;
			if (ext::induced<0>(d)(0, 0) != 1 || ext::induced<1>(d)(1, 1) != 3 || ext::induced<2>(d)(0, 0) != 6 ||
			    ext::induced<2>(d)(1, 1) != 0 || ext::induced<3>(d)(0, 0) != 0 || ext::pushforward(d, xy)[0] != 6)
				return false;
			Mat<4, 3, T> b;
			for (std::size_t i = 0; i < 4; ++i)
				for (std::size_t j = 0; j < 3; ++j)
					b(i, j) = static_cast<T>(i * 4 + j + 1);
			const auto ab = compose(b, a);
			const auto combined = ext::induced<2>(ab);
			if (frobenius_norm(combined - compose(ext::induced<2>(b), ext::induced<2>(a))) != 0)
				return false;
			for (std::size_t j = 1, slot = 0; j < 4; ++j)
				for (std::size_t i = 0; i < j; ++i, ++slot)
					if (combined(slot, 0) != ab(i, 0) * ab(j, 1) - ab(i, 1) * ab(j, 0))
						return false;
			using G = Givens<Four, T>;
			const auto quarter = std::numbers::pi_v<T> / 2;
			const auto rotation = G::compose_sequence(std::array{*G::make(0, 1, quarter), *G::make(2, 3, quarter)});
			const auto w = ext::pushforward(rotation, *ext::basis_element<Four, 2, T>(1));
			const auto eps = T{32} * std::numeric_limits<T>::epsilon();
			return std::abs(w[4] - 1) < eps && std::abs(ext::induced<4>(rotation)(0, 0) - determinant(rotation)) < eps;
		}
		template <typename T>
		auto simple_blades() -> bool
		{
			using Plane = ext::Blade<Four, 2, T>;
			const auto xy = *ext::basis_element<Four, 2, T>(0);
			const auto zw = *ext::basis_element<Four, 2, T>(5);
			if (Plane::make({}) || Plane::make(xy + zw))
				return false;
			using Six = VectorSpace<6>;
			const auto odd = *ext::basis_element<Six, 3, T>(0) + *ext::basis_element<Six, 3, T>(19);
			if (ext::wedge(odd, odd)[0] != 0 || ext::Blade<Six, 3, T>::make(odd))
				return false;
			const auto scalar = ext::Blade<Four, 0, T>::make(*ext::basis_element<Four, 0, T>(0) * T{-3});
			if (!scalar || !scalar->factors().empty() || scalar->expand().at({}) != -3)
				return false;
			const auto top = ext::Blade<Four, 4, T>::make(*ext::basis_element<Four, 4, T>(0) * T{-2});
			if (!top || top->expand()[0] != -2)
				return false;
			ext::KVector<Four, 1, T> x, y;
			x[0] = 1;
			x[1] = 2;
			x[3] = -1;
			y[1] = 1;
			y[2] = 3;
			y[3] = 4;
			const auto b = ext::wedge(x, y) * T{-3};
			const auto checked = Plane::make(b);
			if (!checked)
				return false;
			const auto recovered = checked->expand();
			for (std::size_t i = 0; i < 6; ++i)
				if (std::abs(recovered[i] - b[i]) > std::numeric_limits<T>::epsilon() * 1024)
					return false;
			return true;
		}
	} // namespace
	auto exterior_algebra() -> bool
	{
		return simple_blades<float>() && simple_blades<double>() && induced_maps<float>() && induced_maps<double>() &&
		       stars<float>() && stars<double>() && contractions<float>() && contractions<double>() &&
		       planes<float, 4>() && planes<double, 4>() && planes<float, 5>() && planes<double, 5>();
	}
} // namespace almond::math::tests
