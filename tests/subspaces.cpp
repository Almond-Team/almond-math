#include "almond/math/geometry/affine_frame.hpp"
#include "almond/math/geometry/area.hpp"
#include "almond/math/geometry/projection.hpp"
#include "almond/math/geometry/section.hpp"
#include "almond/math/geometry/simplex.hpp"
#include "almond/math/geometry/subspace.hpp"
#include "almond/math/geometry/subspace_relations.hpp"
#include "cases/tesseract.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace geometry;
		using V = VectorSpace<3>;
		template <typename T>
		using PlaneSpace = Subspace<V, T, 2>;
		template <typename T>
		constexpr auto eps = 128 * std::numeric_limits<T>::epsilon();
		template <typename T>
		auto dimensions() -> bool
		{
			auto a = linalg::identity<V, T>();
			const auto x = linalg::column(a, 0), y = linalg::column(a, 1), z = linalg::column(a, 2);
			auto xy = PlaneSpace<T>::make({x, y}), yx = PlaneSpace<T>::make({y, x});
			if (!xy || !yx || PlaneSpace<T>::make({x, x}) || !Subspace<V, T, 0>::make({}) ||
			    kernel(a)->dimension() != 0 || image(a)->dimension() != 3)
				return false;
			const auto blade = exterior::Blade<V, 2, T>::make(yx->oriented_volume());
			if (!blade || xy->oriented_volume()[0] != 1 || yx->oriented_volume()[0] != -1 ||
			    PlaneSpace<T>::from_blade(*blade).oriented_volume()[0] != -1)
				return false;
			a(0, 0) = 2;
			a(1, 1) = 0;
			a(2, 2) = 3;
			auto im = image(a), ker = kernel(a);
			if (!im || !ker || im->dimension() != 2 || ker->dimension() != 1 || !im->template fixed<2>() ||
			    im->template fixed<1>() || std::abs(std::abs(ker->basis()[0][1]) - 1) > eps<T>)
				return false;
			for (auto v : im->basis())
				if (std::abs(v[1]) > eps<T>)
					return false;
			linalg::Mat<1, 3, T> wide;
			wide(0, 0) = 1;
			wide(0, 2) = 2;
			auto null = kernel(wide);
			if (!null || null->dimension() != 2)
				return false;
			for (auto v : null->basis())
				if (std::abs(v[0] + 2 * v[2]) > eps<T>)
					return false;
			return !PlaneSpace<T>::make({z, z});
		}
		template <typename T>
		auto projection() -> bool
		{
			using P = Projector<V, T>;
			auto g = linalg::identity<V, T>();
			const auto x = linalg::column(g, 0), y = linalg::column(g, 1), z = linalg::column(g, 2);
			const auto a = x * T{3} + y * T{2} + z * T{4};
			auto oblique = PlaneSpace<T>::make({x, x + y});
			const auto p = P::make(*oblique);
			if (!p || p->coordinates(a))
				return false;
			const auto r = p->evaluate(a);
			if (!r || r->contained || std::abs(r->coordinates[0] - 1) > eps<T> ||
			    std::abs(r->coordinates[1] - 2) > eps<T> || std::abs(r->residual[2] - 4) > eps<T> ||
			    std::abs(r->distance - 4) > eps<T> || !p->coordinates(r->projected))
				return false;
			const auto v = p->reconstruct(r->coordinates);
			if (std::abs(v[0] - 3) > eps<T> || std::abs(v[1] - 2) > eps<T> || v[2] != 0)
				return false;
			auto empty = P::make(*Subspace<V, T, 0>::make({})), full = P::make(*image(g));
			if (empty->orthogonal_complement()->dimension() != 3 || full->orthogonal_complement()->dimension() != 0 ||
			    empty->project(a)[1] != 0 || full->project(a)[2] != 4)
				return false;
			g(0, 0) = g(2, 2) = 2;
			g(0, 2) = g(2, 0) = 1;
			auto metric = linalg::Metric<V, T>::make(g);
			auto weighted = P::make(*oblique, *metric);
			if (!weighted)
				return false;
			auto result = weighted->evaluate(a);
			if (!result || std::abs(result->projected[0] - 5) > eps<T> ||
			    std::abs(result->distance - std::sqrt(T{24})) > eps<T>)
				return false;
			const auto complement = weighted->orthogonal_complement();
			if (!complement || complement->dimension() != 1)
				return false;
			for (const auto& b : oblique->basis())
				if (std::abs(metric->contract(b, result->residual)) > eps<T> ||
				    std::abs(metric->contract(b, complement->basis()[0])) > eps<T>)
					return false;
			g(2, 2) = -1;
			return !P::make(*oblique, g);
		}
		template <typename T>
		auto relations() -> bool
		{
			const auto id = linalg::identity<V, T>();
			const auto x = linalg::column(id, 0), y = linalg::column(id, 1), z = linalg::column(id, 2);
			const auto xy = PlaneSpace<T>::make({x, y}), yz = PlaneSpace<T>::make({y, z});
			const auto line = Subspace<V, T, 1>::make({z});
			const auto joint = geometry::sum(*xy, *yz), common = geometry::intersection(*xy, *yz);
			if (!joint || joint->dimension() != 3 || !common || common->dimension() != 1 ||
			    std::abs(std::abs(common->basis()[0][1]) - 1) > eps<T> || direct_sum(*xy, *yz))
				return false;
			const auto missing = principal_angles(linalg::SpectralProvider<T>{}, *xy, *yz);
			return !missing && missing.error() == NumericError::unavailable &&
			       direct_sum(*xy, *line)->dimension() == 3 && geometry::intersection(*xy, *line)->dimension() == 0 &&
			       geometry::intersection(*xy, *xy)->dimension() == 2;
		}
		template <typename A, typename P>
		concept CanMove = requires(A a, P p) { transform_point(a, p); };
		static_assert(std::same_as<Point<>, Point<float, void, 3>>);
		static_assert(!CanMove<Affine<float, frame::World, frame::Object, 4>, Point<float, frame::Object, 4>>);
		template <typename T>
		auto roles() -> bool
		{
			using F = frame::World;
			using World = VectorSpace<4, F>;
			auto id = linalg::identity<World, T>();
			auto w = linalg::column(id, 3);
			Point<T, F, 4> p{w};
			auto delta = p - Point<T, F, 4>{};
			Affine<T, F, F, 4> shift{id, delta};
			if (transform_point(shift, p).coordinates()[3] != 2 ||
			    transform_displacement(shift, delta).coordinates()[3] != 1 ||
			    transform_point(compose(shift, shift), p).coordinates()[3] != 3 || !geometry::try_inverse(shift))
				return false;
			Affine<T> a{linalg::identity<V, T>(), {}};
			OrientedArea<T> xy{*exterior::basis_element<V, 2, T>(0)};
			Normal<T> z{linalg::column(a.linear, 2)};
			a.linear(0, 0) = -1;
			if (axial(transform_area(a, xy))[2] != -1 || transform_normal(a, z)->coordinates()[2] != 1)
				return false;
			a.linear(0, 0) = 2;
			a.linear(1, 1) = 3;
			a.linear(2, 2) = 0;
			if (axial(transform_area(a, xy))[2] != 6 || transform_normal(a, z))
				return false;
			a.linear(1, 1) = 0;
			return !linalg::try_normalize(axial(transform_area(a, xy)));
		}
		template <typename T>
		auto frames() -> bool
		{
			const auto id = linalg::identity<V, T>();
			const auto x = linalg::column(id, 0), y = linalg::column(id, 1);
			Point<T> p{}, q{x}, r{y};
			auto a = affine_hull(std::array{p, q, r}), b = affine_hull(std::array{q, p, r});
			if (!a || !b || a->dimension() != 2 || b->dimension() != 2 || !*affinely_independent(std::array{q, p, r}) ||
			    *affinely_independent(std::array{q, p, q}))
				return false;
			auto u = a->coordinates(r), v = b->coordinates(r);
			if (!u || !v || *u == *v)
				return false;
			auto delta = a->reconstruct(*u) - b->reconstruct(*v);
			if (linalg::dot(delta.coordinates(), delta.coordinates()) > eps<T>)
				return false;
			std::array line{q, r};
			std::array weights{T{-1}, T{2}}, bad{T{1}, T{1}};
			const auto extrapolated = affine_combination(line, weights);
			return extrapolated && extrapolated->coordinates()[0] == -1 && extrapolated->coordinates()[1] == 2 &&
			       !affine_combination(line, weights, WeightRule::convex) && !affine_combination(line, bad) &&
			       !affine_combination(line, bad, WeightRule::convex) &&
			       !affine_combination(line, std::array{std::numeric_limits<T>::infinity(), T{}});
		}
		template <typename T>
		auto simplices() -> bool
		{
			const auto id = linalg::identity<V, T>();
			Point<T> o{}, x{linalg::column(id, 0)}, y{linalg::column(id, 1)}, z{linalg::column(id, 2)};
			auto segment = Simplex<1, T>::make({o, x});
			if (!segment || segment->measure() != 1 || !segment->project(x)->contained ||
			    segment->project(x + (x - o))->contained || Simplex<1, T>::make({o, o})->barycentric(o))
				return false;
			auto triangle = Simplex<2, T>::make({o, x, y});
			Point<T> p{linalg::make_vec(T{0.25}, T{0.25}, T{2})};
			auto r = triangle->project(p);
			if (!r || r->contained || r->in_hull || r->distance != 2 || triangle->barycentric(p) ||
			    r->barycentric != std::array{T{0.5}, T{0.25}, T{0.25}} || triangle->measure() != T{0.5} ||
			    triangle->reconstruct(r->barycentric)->coordinates()[1] != T{0.25})
				return false;
			auto tet = Simplex<3, T>::make({o, x, y, z}), collapsed = Simplex<3, T>::make({o, x, y, x + (y - o)});
			if (!tet || std::abs(tet->measure() - T{1} / 6) > eps<T> || !collapsed || collapsed->rank() != 2 ||
			    collapsed->measure() != 0 || collapsed->barycentric(x))
				return false;
			using S = Simplex<4, T, void, 4>;
			typename S::Vertices v{};
			for (std::size_t i = 0; i < 4; ++i)
				v[i + 1] = typename S::Position{linalg::column(linalg::identity<VectorSpace<4>, T>(), i)};
			auto four = S::make(v);
			return four && four->project(v.back())->contained && std::abs(four->measure() - T{1} / 24) < eps<T>;
		}
		template <typename T>
		auto slices() -> bool
		{
			Tesseract<T> cube;
			auto frame = cube.slice(0);
			auto p = project_vertices(*frame, cube.vertices);
			auto a = section(*frame, cube.vertices, cube.edges), b = section(*cube.slice(2), cube.vertices, cube.edges),
				 c = section(*cube.slice(1), cube.vertices, cube.edges);
			if (!p || !a || !b || !c || a->count != 8 || a->coplanar_count || b->count || c->count != 8 ||
			    c->coplanar_count != 12)
				return false;
			for (std::size_t i = 0; i < 16; ++i)
			{
				auto& v = p->at(i);
				if (v.id != i || v.contained || v.distance != 1 || v.coordinates != p->at(i % 8).coordinates)
					return false;
				if (i >= 8)
					continue;
				const auto& hit = a->vertices[i];
				const auto q = frame->reconstruct(hit.coordinates);
				if (hit.source != SectionSource::edge || hit.parameter != T{0.5} || cube.edges[hit.id].first != i ||
				    hit.coordinates != v.coordinates || q.coordinates()[3] != 0 ||
				    c->vertices[i].source != SectionSource::vertex || c->vertices[i].id != i + 8)
					return false;
				for (std::size_t j = 0; j < 3; ++j)
					if (q.coordinates()[j] != cube.vertices[i].coordinates()[j])
						return false;
			}
			for (std::size_t i = 0; i < 12; ++i)
				if (cube.edges[c->coplanar_edges[i]].first < 8)
					return false;
			cube.edges[0].first = 16;
			return !section(*frame, cube.vertices, cube.edges);
		}
	} // namespace
	auto subspaces() -> bool
	{
		return slices<float>() && slices<double>() && simplices<float>() && simplices<double>() && frames<float>() &&
		       frames<double>() && roles<float>() && roles<double>() && relations<float>() && relations<double>() &&
		       projection<float>() && projection<double>() && dimensions<float>() && dimensions<double>();
	}
} // namespace almond::math::tests
