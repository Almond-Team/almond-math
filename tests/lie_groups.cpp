#include "almond/math/ga/cga3/action.hpp"
#include "almond/math/lie/group.hpp"
#include "almond/math/lie/linear.hpp"
#include "almond/math/lie/motion.hpp"
#include "almond/math/lie/orthogonal.hpp"
#include "almond/math/lie/similarity.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		namespace lg = lie;
		using A = geometry::frame::Object;
		using B = geometry::frame::World;
		using C = geometry::frame::View;
		template <typename G, typename H>
		concept Composable = requires(G g, H h) { lg::compose(g, h); };
		template <typename G>
		concept Endomorphism = requires { G::identity(); };
		using AB = lg::SO<3, float, A, B>;
		using BC = lg::SO<3, float, B, C>;
		static_assert(!Endomorphism<AB> && Composable<BC, AB> && !Composable<AB, BC>);
		template <typename T>
		constexpr T eps = 256 * std::numeric_limits<T>::epsilon();
		template <typename T>
		auto frames() -> bool
		{
			using G = lg::SO<3, T, A, B>;
			using H = lg::SO<3, T, B, C>;
			typename G::Matrix g;
			typename H::Matrix h;
			g(1, 0) = g(2, 2) = h(2, 1) = h(0, 0) = 1;
			g(0, 1) = h(1, 2) = -1;
			auto a = G::from_matrix(g);
			auto b = H::from_matrix(h);
			auto x = linalg::make_vec<T, A>(T{1}, T{2}, T{3});
			auto product = lg::compose(*b, *a);
			if (!product || linalg::length(product->apply(x) - b->apply(a->apply(x))) > eps<T> ||
			    linalg::length(lg::inverse(*product)->apply(product->apply(x)) - x) > eps<T>)
				return false;
			g(2, 2) = T{1.125};
			if (G::from_matrix(g) || !lg::project_rotation(g))
				return false;
			g(2, 2) = -1;
			if (G::from_matrix(g))
				return false;
			g(2, 2) = std::numeric_limits<T>::quiet_NaN();
			return !G::from_matrix(g);
		}
		template <typename T>
		auto motion() -> bool
		{
			const auto check = []<std::size_t N>()
			{
				using V = VectorSpace<N>;
				using S = lg::Spin<N, T>;
				using R = lg::SO<N, T>;
				auto m = linalg::identity<V, T>();
				m(0, 0) = m(1, 1) = 0;
				m(1, 0) = 1;
				m(0, 1) = -1;
				if constexpr (N == 4)
					m(2, 2) = m(3, 3) = -1;
				auto s = S::from_matrix(m, spin::canonical_lift);
				auto g = R::from_matrix(m);
				if (!s || !g || !lg::compose(S::identity(), *s))
					return false;
				for (std::size_t j = 0; j < N; ++j)
				{
					auto x = linalg::column(linalg::identity<V, T>(), j);
					if (linalg::length(g->apply(x) - s->apply(x)) > eps<T> ||
					    linalg::length(lg::inverse(*s)->apply(s->apply(x)) - x) > eps<T> ||
					    linalg::length(lg::inverse(*g)->apply(g->apply(x)) - x) > eps<T>)
						return false;
				}
				if constexpr (N < 4)
				{
					auto h = lg::from_affine<lg::Motion<N>>(geometry::Affine<T, void, void, N>{
						m, geometry::Displacement<T, void, N>{linalg::column(m, 0)}});
					if (!h || h->apply(geometry::Point<T, void, N>{}).coordinates()[1] != 1 ||
					    h->apply(geometry::Direction<T, void, N>{}).coordinates()[1] != 0 ||
					    lg::inverse(*h)->translation()[0] != -1)
						return false;
				}
				return true;
			};
			auto t = linalg::make_vec(T{1}, T{2}, T{3});
			geometry::Rigid<T> pose{*linalg::UnitQuat<T>::from_axis_angle(t, T{1}), geometry::Displacement<T>{t}};
			auto g = lg::from_rigid(pose);
			geometry::Point<T> p{t};
			return g && lg::to_rigid(*g) &&
			       linalg::length((g->apply(p) - geometry::transform_point(pose, p)).coordinates()) < eps<T> &&
			       check.template operator()<2>() && check.template operator()<3>() && check.template operator()<4>();
		}
		template <typename T>
		auto similarity() -> bool
		{
			auto test = []<std::size_t N>()
			{
				using G = lg::Sim<N, T>;
				using P = geometry::Point<T, void, N>;
				using D = geometry::Direction<T, void, N>;
				auto m = G::identity().matrix();
				m(0, N) = 1;
				auto a = G::from_matrix(m);
				m(0, N) = 0;
				m(1, N) = 1;
				for (std::size_t i = 0; i < N; ++i)
					m(i, i) = 3;
				auto b = G::from_matrix(m);
				if (!a || !b)
					return false;
				auto h = lg::compose(*b, *a);
				if (!h || h->translation()[0] != 3 || h->translation()[1] != 1 ||
				    std::abs(lg::scale_factor(*h) - 3) > eps<T> ||
				    linalg::length(lg::inverse(*h)->apply(h->apply(P{})).coordinates()) > eps<T> ||
				    h->apply(D{}).coordinates()[1] != 0)
					return false;
				m(1, 0) = 1;
				if (G::from_matrix(m))
					return false;
				m(1, 0) = 0;
				m(0, 0) = 2;
				if (G::from_matrix(m))
					return false;
				m(0, 0) = -3;
				if (G::from_matrix(m))
					return false;
				for (std::size_t i = 0; i < N; ++i)
					m(i, i) = 0;
				return !G::from_matrix(m);
			};
			auto s = geometry::Similarity<T>::make({linalg::UnitQuat<T>::identity(), {}}, 2);
			return test.template operator()<2>() && test.template operator()<3>() && test.template operator()<5>() &&
			       std::abs(lg::to_similarity(*lg::from_similarity(*s))->factor() - 2) < eps<T>;
		}
		template <typename T>
		auto general_linear() -> bool
		{
			using GL = lg::GL<2, T>;
			using SL = lg::SL<2, T>;
			auto m = GL::identity().matrix();
			m(0, 1) = 2;
			if (!SL::from_matrix(m) || !GL::from_matrix(m) || exterior::induced<2>(m)(0, 0) != 1)
				return false;
			m(0, 0) = -1;
			if (!GL::from_matrix(m) || SL::from_matrix(m) || exterior::induced<2>(m)(0, 0) != -1)
				return false;
			m(0, 0) = 0;
			if (GL::from_matrix(m) || SL::from_matrix(m))
				return false;
			auto one = lg::SL<1, T>::identity().matrix();
			if (!lg::SL<1, T>::from_matrix(one))
				return false;
			one(0, 0) = 2;
			return lg::GL<1, T>::from_matrix(one) && !lg::SL<1, T>::from_matrix(one);
		}
		template <typename T>
		auto signatures() -> bool
		{
			auto test = []<std::size_t P, std::size_t Q>()
			{
				using G = lg::O<P, Q, T>;
				using H = lg::SOMap<P, Q, T>;
				auto m = G::identity().matrix();
				if constexpr (Q != 0)
				{
					m(0, 0) = m(P, P) = T{1.25};
					m(P, 0) = m(0, P) = T{0.75};
					if (!H::from_matrix(m) || !lg::component(*H::from_matrix(m)).connected())
						return false;
				}
				for (std::size_t i = 0; i < P + Q; ++i)
					m(i, 0) = -m(i, 0);
				auto reflection = G::from_matrix(m);
				return reflection && !H::from_matrix(m) && lg::component(*reflection).positive == -1;
			};
			auto neg = lg::SOMap<1, 1, T>::from_matrix(-linalg::identity<VectorSpace<2>, T>());
			if (!neg || lg::component(*neg).connected() || lg::component(*neg).negative != -1)
				return false;
			using Basis = lg::SignatureBasis<1, 1, T>;
			using Metric = linalg::Metric<VectorSpace<2>, T>;
			linalg::Mat2<T> g;
			if (Basis::make(*Metric::make(g)))
				return false;
			g(1, 0) = g(0, 1) = 1;
			auto basis = Basis::make(*Metric::make(g));
			auto boost = linalg::identity<VectorSpace<2>, T>();
			boost(0, 0) = 2;
			boost(1, 1) = T{0.5};
			auto normalized = basis->template import<true>(boost);
			return normalized && linalg::frobenius_norm(basis->restore(*normalized) - boost) < eps<T> &&
			       test.template operator()<2, 0>() && test.template operator()<3, 0>() &&
			       test.template operator()<1, 1>() && test.template operator()<2, 1>() &&
			       test.template operator()<3, 1>() && test.template operator()<4, 1>();
		}
		template <std::size_t N>
		concept HasRotation = requires { typename lg::SO<N>; };
		template <std::size_t N>
		concept HasMotion = requires { typename lg::SE<N>; };
		template <std::size_t N>
		concept HasSpin = requires { typename lg::Spin<N>; };
		static_assert(!HasMotion<4> && !HasRotation<5> && !HasSpin<5>);
		template <typename T>
		auto bridges() -> bool
		{
			namespace cg = ga::cga3;
			auto x = linalg::make_vec(T{1}, T{}, T{});
			auto p = geometry::Point<T>{x};
			auto sphere = cg::ConformalMap<T>::inversion(*cg::Point<T>::make({}), T{1});
			auto symmetry = lg::O<4, 1, double>::from_matrix(sphere->orthogonal_matrix());
			if (!symmetry)
				return false;
			const auto input = cg::Point<T>::make(geometry::Point<T>{x * T{2}});
			auto output = cg::apply(*sphere, *input);
			auto coords = cg::up(*input);
			linalg::Vec<double, 5> v;
			for (std::size_t i = 0; i < 5; ++i)
				v[i] = coords->coefficients()[i];
			auto image = symmetry->apply(v);
			if (image[0] / (image[4] - image[3]) != std::get<cg::Point<T>>(*output).cartesian().coordinates()[0])
				return false;
			auto s =
				geometry::Similarity<T>::make({linalg::UnitQuat<T>::identity(), geometry::Displacement<T>{x}}, T{2});
			return linalg::length(
					   (lg::from_similarity(*s)->apply(p) - geometry::transform_point(*s, p)).coordinates()) < eps<T>;
		}
	} // namespace
	auto lie_groups() -> bool
	{
		return bridges<float>() && bridges<double>() && signatures<float>() && signatures<double>() &&
		       general_linear<float>() && general_linear<double>() && similarity<float>() && similarity<double>() &&
		       motion<float>() && motion<double>() && frames<float>() && frames<double>();
	}
} // namespace almond::math::tests
