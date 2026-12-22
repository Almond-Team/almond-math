#include <cstdio>
#include <source_location>

#include "almond/math/gs/conditional.hpp"
#include "almond/math/probability/gaussian_conditioning.hpp"
#include "almond/math/probability/gaussian_products.hpp"

namespace
{
	using namespace almond::math;
	using namespace almond::math::linalg;
	using namespace almond::math::probability;

	auto checked(bool ok, std::source_location where = std::source_location::current()) -> bool
	{
		if (!ok)
			std::fprintf(stderr, "GS conditional case failed at %s(%u)\n", where.file_name(), where.line());
		return ok;
	}
	auto near_value(double a, double b, double tolerance = 1e-11) -> bool
	{
		return std::abs(a - b) <= tolerance * std::max(1., std::abs(b));
	}

	using X = VectorSpace<3, struct Position>;
	using D = VectorSpace<3, struct Direction>;
	using Time = VectorSpace<1, struct Stamp>;
	using S = DirectSum<X, Time, D>;
	template <class A, class B>
	concept Compatible = requires(Element<A, double> a, Element<B, double> b) { join<DirectSum<X, D>>(a, b); };
	static_assert(Compatible<X, D> && !Compatible<D, X>);
	static_assert(space_traits<S>::dimension == 7);
	static_assert(std::same_as<dual_t<S>, DirectSum<dual_t<X>, dual_t<Time>, dual_t<D>>>);

	auto sum_cases() -> bool
	{
		auto x = make_vec<double, Position>(1., 2., 3.);
		auto d = make_vec<double, Direction>(5., 6., 7.);
		auto t = make_vec<double, Stamp>(4.);
		auto joint = join<S>(x, t, d);
		auto [a, b, c] = split(joint);
		auto injected = inject<1, S>(b);
		if (!checked(a[1] == 2 && b[0] == 4 && c[2] == 7 && injected[3] == 4 && dot(injected, injected) == 16))
			return false;
		auto swap = block_permutation<DirectSum<X, D>, 1, 0>();
		auto move = block_permutation<S, 1, 2, 0>(std::array{1000., 1., 1.});
		auto inverse_move = block_permutation<DirectSum<Time, D, X>, 2, 0, 1>(std::array{1., 0.001, 1.});
		auto round_trip =
			[]<class V, class U>(const LinearMap<V, U, double>& forward, const LinearMap<U, V, double>& back)
		{
			tensor::SymmetricSquare<V, double> input;
			for (std::size_t i = 0; i < space_traits<tensor::SymmetricSpace<V>>::dimension; ++i)
				input[i] = double(i + 1);
			auto packed = tensor::transport_covariance(forward, input);
			auto output = tensor::transport_covariance(back, packed);
			auto xy = symmetric_block<0, 1>(input);
			auto yx = symmetric_block<1, 0>(input);
			if (frobenius_norm(xy - transpose(yx)) != 0)
				return false;
			for (std::size_t i = 0; i < space_traits<tensor::SymmetricSpace<V>>::dimension; ++i)
				if (!near_value(input[i], output[i]))
					return false;
			return true;
		};
		if (!checked(round_trip(swap, transpose(swap)) && round_trip(move, inverse_move)))
			return false;
		LinearMap<DirectSum<X, Time>, X, double> map;
		for (std::size_t i = 0; i < 3; ++i)
		{
			map(i, i) = 1;
			map(i, 3) = x[i];
		}
		auto input = join<DirectSum<X, Time>>(x, t);
		auto p = euclidean_covector(x);
		auto pulled = pullback(map, p);
		return checked(extract<1>(pulled)[0] == 14 && pair(p, apply(map, input)) == pair(pulled, input));
	}

	auto kernel_cases() -> bool
	{
		using K = GaussianKernel<VectorSpace<1>>;
		auto unit = identity<VectorSpace<1>, double>();
		auto kernel = K::from_factor({}, unit * 2., 1);
		if (!checked(kernel.has_value()))
			return false;
		auto centre = kernel->evaluate({});
		auto sample = kernel->evaluate(make_vec(2.));
		if (!checked(centre && sample && centre->value == 1 && centre->hessian(0, 0) == -.25 &&
		             sample->squared_distance == 1 && sample->log_value == -.5 &&
		             near_value(sample->gradient[0], -.5 * std::exp(-.5))))
			return false;
		const auto derivative = [&](double x)
		{
			return kernel->evaluate(make_vec(x))->gradient[0];
		};
		if (!checked(near_value((derivative(1. + 1e-5) - derivative(1. - 1e-5)) / 2e-5,
		                        kernel->evaluate(make_vec(1.))->hessian(0, 0), 1e-8)))
			return false;
		using K3 = GaussianKernel<VectorSpace<3>>;
		Mat<3, 2, double> flat{};
		flat(0, 0) = flat(1, 1) = 1;
		auto disk = K3::from_factor({}, flat, 2);
		if (!checked(disk && !disk->evaluate(make_vec(0., 0., 1.))->on_support &&
		             near_value(disk->evaluate(make_vec(1., 0., 0.))->value, std::exp(-.5)) && !disk->integral()))
			return false;
		flat(1, 1) = 0;
		if (!checked(!K3::from_factor({}, flat, 2) && K3::from_factor({}, flat)->rank() == 1))
			return false;
		flat(1, 1) = std::numeric_limits<double>::quiet_NaN();
		if (!checked(!K3::from_factor({}, flat)))
			return false;
		for (std::size_t sample_index = 0; sample_index < 64; ++sample_index)
		{
			for (std::size_t k = 0; k < 6; ++k)
				flat(k / 2, k % 2) = std::sin(double(sample_index + k * 31));
			auto tilted = K3::from_factor({}, flat, 2);
			if (!checked(tilted.has_value()))
				return false;
			auto p = tilted->evaluate(column(flat, 0));
			if (!checked(p && p->on_support && near_value(p->squared_distance, 1.)))
				return false;
		}
		for (std::size_t index = 0; index < 12; ++index)
		{
			for (std::size_t k = 0; k < 6; ++k)
				flat(k / 2, k % 2) = double((index + k * 31) % 12);
			const auto gram = compose(flat, transpose(flat));
			auto tilted = K3::from_covariance({}, gram, 2);
			if (!checked(tilted && frobenius_norm(tilted->covariance() - gram) < 1e-10))
				return false;
		}
		using K3f = GaussianKernel<VectorSpace<3>, float>;
		if (!checked(K3f::from_covariance({}, diagonal(make_vec(1.f, 1.f, 1e-8f)), 3) &&
		             !K3f::from_covariance({}, diagonal(make_vec(1.f, 1.f, -1e-8f)))))
			return false;
		auto thin = K3::from_factor({}, diagonal(make_vec(1., 1., 1e-4)));
		auto shear = identity<VectorSpace<3>, double>();
		shear(0, 0) = shear(0, 1) = -1;
		auto moved = thin->transport(shear);
		if (!checked(moved && moved->rank() == 3 && near_value(determinant(moved->covariance()) / 1e-8, 1)))
			return false;
		auto ext = moved->half_extents(*K3::level_radius(std::exp(-2.)));
		auto map = Mat<2, 3, double>{};
		map(0, 0) = map(1, 1) = 1;
		auto projected = moved->transport(map);
		return checked(ext && near_value((*ext)[0], 2 * std::sqrt(2.)) && near_value((*ext)[1], 2) &&
		               near_value((*ext)[2], .0002) && projected && near_value(projected->covariance()(0, 1), -1) &&
		               !K3::level_radius(0) && !moved->half_extents(-1));
	}
	auto product_cases() -> bool
	{
		using V = VectorSpace<1>;
		using K = GaussianKernel<V>;
		auto unit = identity<V, double>();
		auto a = K::from_factor(make_vec(-1.), unit), b = K::from_factor(make_vec(1.), unit);
		auto p = gaussian_product(*a, *b);
		auto distance = gaussian_distance(*a, *b);
		auto area = overlap(*a, *b);
		if (!checked(p && distance && area && near_value(p->peak, std::exp(-1.)) &&
		             near_value(p->kernel.mean()[0], 0) && near_value(p->kernel.covariance()(0, 0), .5) &&
		             near_value(*area, std::sqrt(std::numbers::pi) * std::exp(-1.)) &&
		             near_value(distance->bhattacharyya, .5) &&
		             near_value(distance->hellinger, std::sqrt(1 - std::exp(-.5)))))
			return false;
		std::array<GaussianMoment<V>, 2> parts{{{2., make_vec(-2.), unit}, {2., make_vec(2.), unit}}};
		const std::span<const GaussianMoment<V>> span{parts};
		auto merged = merge_moments(span);
		auto density = mixture_pdf(span, make_vec(0.));
		if (!checked(merged && merged->mass == 4 && merged->mean[0] == 0 && merged->covariance(0, 0) == 5 && density &&
		             near_value(*density, std::exp(-2.) / std::sqrt(2 * std::numbers::pi))))
			return false;
		parts[0].mass = parts[1].mass = 0;
		if (!checked(!merge_moments(span)))
			return false;
		parts[0].mass = -1;
		return checked(!merge_moments(span));
	}

	auto conditioning_cases() -> bool
	{
		using V = VectorSpace<1>;
		using W = VectorSpace<3>;
		GaussianBlocks<W, V> g{};
		g.xx = identity<W, double>();
		g.xx(0, 0) = 2;
		g.xu(0, 0) = g.uu(0, 0) = 1;
		auto x = condition(g, make_vec(2.));
		auto m = marginal(g);
		if (!checked(x && m && x->mean[0] == 2 && x->covariance(0, 0) == 1 && m->covariance(0, 0) == 2 &&
		             m->mean[0] == 0))
			return false;
		auto law = x->normal({1, 1});
		if (!checked(law && near_value(law->pdf(x->mean)->value(), std::pow(2 * std::numbers::pi, -1.5))))
			return false;
		auto joint = GaussianKernel<DirectSum<W, V>>::from_covariance(g.mean(), g.covariance());
		auto pos = make_vec(3., .5, -1.);
		auto spatial = GaussianKernel<W>::from_factor(x->mean, x->factor);
		if (!checked(joint && spatial &&
		             near_value(joint->evaluate(join<DirectSum<W, V>>(pos, make_vec(2.)))->log_value,
		                        x->log_peak + spatial->evaluate(pos)->log_value)))
			return false;
		GaussianBlocks<V, V> s{};
		s.xx(0, 0) = s.uu(0, 0) = 1;
		auto independent = condition(s, make_vec(2.));
		auto far = condition(s, make_vec(100.));
		if (!checked(independent && independent->mean[0] == 0 && independent->covariance(0, 0) == 1 &&
		             independent->log_peak == -2 && far && far->log_peak == -5000 && std::exp(far->log_peak) == 0))
			return false;
		s.xu(0, 0) = 1;
		auto point = condition(s, make_vec(3.));
		if (!checked(point && point->rank == 0 && point->mean[0] == 3))
			return false;
		auto singular = point->normal({2, 1});
		if (!checked(singular && (*singular->transform(make_vec(-42.)))[0] == 3 &&
		             singular->log_pdf(point->mean) == std::unexpected(NumericError::singular)))
			return false;
		s.xu(0, 0) = 2;
		if (!checked(!prepare_conditioning(s)))
			return false;
		s.xu(0, 0) = s.uu(0, 0) = 0;
		if (!checked(!prepare_conditioning(s) && marginal(s)))
			return false;
		s.xu(0, 0) = s.uu(0, 0) = s.xx(0, 0) = 3;
		auto exact = condition(s, make_vec(2.));
		if (!checked(exact && exact->rank == 0 && near_value(exact->mean[0], 2.)))
			return false;
		g.xx(1, 0) = 1;
		return checked(!prepare_conditioning(g) && !condition(s, make_vec(std::numeric_limits<double>::infinity())));
	}
	template <class T>
	auto thin_case() -> bool
	{
		using V = VectorSpace<1>;
		LinearMap<VectorSpace<2>, DirectSum<V, V>, T> f;
		f(0, 0) = T(.6 - .8e-4);
		f(0, 1) = T(.8 + .6e-4);
		f(1, 0) = T(.6);
		f(1, 1) = T(.8);
		const double a = f(0, 0), b = f(0, 1), c = f(1, 0), d = f(1, 1);
		// Product expansions retain both rounding residuals on hosts where
		// long double has the same precision as double.
		const double ad = a * d, bc = b * c;
		const double determinant = (ad - bc) + (std::fma(a, d, -ad) - std::fma(b, c, -bc));
		const double expected = determinant * determinant / (c * c + d * d);
		auto zero = make_vec(T{});
		auto prep = prepare_conditioning(zero, zero, f);
		auto direct = condition(zero, zero, f, make_vec(T{2}));
		auto m = marginal(zero, zero, f);
		if (!checked(
				prep && direct && m && direct->rank == 1 && direct->covariance(0, 0) > 0 &&
				near_value(double(direct->covariance(0, 0) / expected), 1, std::same_as<T, float> ? 2e-6 : 5e-11) &&
				prep->evaluate(make_vec(T{2}))->mean[0] == direct->mean[0]))
			return false;
		f(0, 0) = f(1, 0);
		f(0, 1) = f(1, 1);
		auto constant = condition(zero, zero, f, make_vec(T{3}));
		return checked(constant && constant->rank == 0 && near_value(constant->mean[0], 3, 1e-6));
	}
} // namespace
namespace
{
	auto generic_cases() -> bool
	{
		using A = VectorSpace<2>;
		using B = DirectSum<Time, VectorSpace<2>, VectorSpace<2>>;
		using Generic = gs::ConditionalGaussian<A, B, double>;
		Generic::Blocks b{};
		b.xx = identity<A, double>();
		b.xx(0, 0) = 5;
		b.xu(0, 2) = 2;
		b.uu = identity<B, double>();
		auto raw = Generic::from_blocks(b, .8, 99);
		auto p = raw->prepare();
		auto u = join<B>(make_vec<double, Stamp>(0.), make_vec(0., 3.), make_vec(0., 0.));
		auto direct = raw->evaluate(u);
		auto prepared = p->evaluate(u);
		auto partial = p->partial<1>(make_vec(0., 3.));
		if (!checked(partial && prepared && direct && direct->mean[0] == 6 && direct->mean[1] == 0 &&
		             prepared->id == 99))
			return false;
		auto step = partial->partial<1>(make_vec(0., 0.));
		auto sliced = step->evaluate(make_vec<double, Stamp>(0.));
		return checked(sliced && near_value(sliced->mean[0], 6) && near_value(sliced->alpha, direct->alpha) &&
		               near_value(sliced->log_peak, -4.5) && !Generic::from_blocks(b, 1.1));
	}
	auto spacetime_cases() -> bool
	{
		using G = gs::Gaussian4D<double>;
		G::Blocks b{};
		auto v = make_vec(1., -.5, 2.);
		b.xx = identity<G::X, double>();
		b.uu(0, 0) = 4;
		for (std::size_t i = 0; i < 3; ++i)
		{
			b.xu(i, 0) = 4 * v[i];
			for (std::size_t j = 0; j < 3; ++j)
				b.xx(i, j) += 4 * v[i] * v[j];
		}
		auto a = G::from_blocks(b, .75, 123, {10, 1});
		auto t = a->evaluate(12);
		auto ms = a->reclock({9., 1000.});
		auto other = ms->evaluate(12.);
		if (!checked(t && other && length(t->mean - 2. * v) < 1e-12 &&
		             length(ms->velocity().coordinates() - v) < 1e-12 && other->id == 123 &&
		             near_value(t->alpha, .75 * std::exp(-.5)) && near_value(other->alpha, t->alpha) &&
		             length(t->mean - other->mean) < 1e-12 &&
		             frobenius_norm(t->covariance - identity<G::X, double>()) < 1e-12 && !a->reclock({0, 0})))
			return false;
		std::array<G::Plane, 2> rotations{*G::Plane::make(0, 3, .4), *G::Plane::make(1, 2, -.25)};
		auto matrix = G::Plane::compose_sequence(rotations);
		auto pair = spin::Spin4<double>::lift(matrix, spin::canonical_lift);
		const auto scales = make_vec(1., 2., 3., 4.);
		Element<G::Joint, double> mean{};
		auto base = G::from_rotation(mean, scales, rotations);
		auto spin = G::from_rotation(mean, scales, *pair);
		auto rotor = G::from_rotation(mean, scales, pair->rotor());
		auto opposite = G::from_rotation(mean, scales, pair->opposite());
		auto so = G::from_rotation(mean, scales, *G::Rotation::from_matrix(matrix));
		const auto cov = compose(compose(matrix, diagonal(make_vec(1., 4., 9., 16.))), transpose(matrix));
		LinearMap<G::Joint, G::Joint, double> joint;
		for (std::size_t i = 0; i < 4; ++i)
			for (std::size_t j = 0; j <= i; ++j)
				joint(j, i) = joint(i, j) = cov(i, j);
		auto reference = G::from_blocks(*G::Blocks::from_joint(mean, joint));
		auto exact = reference->evaluate(1.);
		for (const auto* model : {&base, &spin, &rotor, &opposite, &so})
		{
			if (!checked(model->has_value()))
				return false;
			auto sample = model->value().evaluate(1.);
			if (!checked(sample && length(sample->mean - exact->mean) < 1e-11 &&
			             frobenius_norm(sample->covariance - exact->covariance) < 1e-11 &&
			             near_value(sample->alpha, exact->alpha)))
				return false;
		}
		return checked(a->evaluate(12, {gs::OpacityProfile::constant})->alpha == .75 &&
		               near_value(a->evaluate(12, {gs::OpacityProfile::temporal, 2.})->alpha, .75 * std::exp(-1.)));
	}
	auto directional_cases() -> bool
	{
		using G = gs::Gaussian6D<double>;
		G::Blocks b{};
		b.xx = identity<G::X, double>();
		b.xx(0, 0) = 5;
		b.uu = identity<G::U, double>();
		b.xu(0, 0) = 2;
		auto g = G::from_blocks(b, .6);
		using Point = geometry::Point<double>;
		Point eye{make_vec(-1., 0., 0.)};
		auto d = gs::perspective_condition(eye, g->anchor());
		auto reverse = gs::perspective_condition(eye, g->anchor(), gs::ViewSign::anchor_to_camera);
		auto same = gs::orthographic_condition(geometry::Direction<double>{make_vec(2., 0., 0.)});
		auto p = gs::OpacityPolicy<double>{gs::OpacityProfile::directional, 1, 1, .25};
		auto a = g->evaluate(*d, p);
		auto bwd = g->evaluate(*reverse);
		if (!checked(a && a->mean[0] == 2 && bwd->mean[0] == -2 && a->covariance(0, 0) == 1 &&
		             near_value(a->alpha, .6 * std::exp(-.25)) && g->evaluate(*same)->mean[0] == 2 &&
		             !gs::perspective_condition(eye, eye) &&
		             !gs::orthographic_condition(geometry::Direction<double>{}) &&
		             !g->evaluate(*d, {gs::OpacityProfile::directional, 1, 1, 1})))
			return false;
		b.mean_u[0] = 2;
		auto other = G::from_blocks(b, .6);
		auto rotation = lie::SO<3, double>::from_matrix(Givens<VectorSpace<3>, double>::make(0, 1, .7)->matrix());
		geometry::Displacement<double> offset{make_vec(-1., 2., 3.)};
		auto moved = other->reframe(*rotation, offset);
		auto rotated_eye = rotation->apply(eye) + offset;
		auto new_d = gs::perspective_condition(rotated_eye, moved->anchor());
		auto sample = moved->evaluate(*new_d, p);
		auto old = other->evaluate(*d, p);
		auto geometry = gs::conditional_geometry(*sample);
		return checked(near_value(old->mean[0], -2) &&
		               length(geometry.center.coordinates() - rotation->apply(old->mean) - offset.coordinates()) <
		                   1e-12 &&
		               near_value(sample->alpha, old->alpha));
	}
	template <class T>
	auto seven_cases() -> bool
	{
		using G = gs::Gaussian7D<T>;
		using Point = geometry::Point<T>;
		typename G::Blocks b{};
		b.xx = identity<typename G::X, T>() * T{4};
		b.uu = identity<typename G::U, T>();
		b.uu(1, 0) = b.uu(0, 1) = T{.5};
		b.xu(0, 0) = T{.75};
		b.xu(0, 1) = T{.5};
		b.xu(1, 1) = T{.75};
		b.mean_u[1] = T{-.5};
		b.mean_u[2] = std::sqrt(T{3}) / T{2};
		auto model = G::from_blocks(b, T(.6), 217);
		auto direction = gs::orthographic_condition(geometry::Direction<T>{make_vec(T{.5}, b.mean_u[2], T{})});
		auto sep = gs::OpacityPolicy<T>{gs::OpacityProfile::separate};
		const double tolerance = std::same_as<T, float> ? 3e-6 : 1e-11;
		for (auto time : {T{1}, T{-1}})
		{
			auto exact = model->evaluate(time, *direction);
			auto separate = model->evaluate(time, *direction, sep);
			auto ts = model->at_time(time);
			auto ds = model->at_direction(*direction);
			if (!checked(exact && separate && ts && ds &&
			             near_value(exact->log_peak, time > 0 ? -2. / 3 : -2., tolerance) &&
			             near_value(exact->alpha, .6 * std::exp(exact->log_peak), tolerance) &&
			             near_value(separate->alpha, .6 * std::exp(-1.), tolerance) &&
			             near_value(ts->anchor().coordinates()[0], .75 * time, tolerance)))
				return false;
			for (const auto& part : {ts->evaluate(*direction), ds->evaluate(time)})
			{
				if (!checked(part && part->id == 217 && near_value(part->alpha, exact->alpha, tolerance) &&
				             near_value(part->alpha, .6 * part->time_weight * part->direction_weight, tolerance) &&
				             length(part->mean - exact->mean) < tolerance &&
				             frobenius_norm(part->covariance - exact->covariance) < tolerance))
					return false;
			}
			for (const auto& part : {ts->evaluate(*direction, sep), ds->evaluate(time, sep)})
			{
				if (!checked(part && near_value(part->alpha, separate->alpha, tolerance) &&
				             near_value(part->time_weight, std::exp(-.5), tolerance) &&
				             near_value(part->direction_weight, std::exp(-.5), tolerance)))
					return false;
			}
			auto ms = model->reclock({T{-2}, T{1000}});
			if (!checked(ms && near_value(ms->evaluate(time, *direction)->alpha, exact->alpha, tolerance)))
				return false;
			for (const T x : {T{-1}, T{1}, T{-1}})
			{
				Point camera{make_vec(x, T{-2}, T{3})};
				auto gaze = gs::perspective_condition(camera, ts->anchor());
				auto fixed = ts->evaluate(*gaze);
				auto full = model->evaluate(time, *gaze);
				auto view = model->at_direction(*gaze);
				if (!checked(view && fixed && full && length(fixed->mean - full->mean) < tolerance &&
				             length(view->evaluate(time)->mean - full->mean) < tolerance &&
				             near_value(fixed->alpha, full->alpha, tolerance)))
					return false;
			}
		}
		b.uu(0, 1) = b.uu(1, 0) = 0;
		auto independent = G::from_blocks(b, T(.6));
		auto s = independent->evaluate(T{1}, *direction, sep);
		auto v = independent->evaluate(T{1}, *direction);
		return checked(near_value(s->alpha, v->alpha, tolerance) &&
		               !model->evaluate(T{1}, *direction, {gs::OpacityProfile::separate, T{0}}));
	}
} // namespace
auto gs_conditional_tests() -> bool
{
	return sum_cases() && kernel_cases() && product_cases() && conditioning_cases() && thin_case<float>() &&
	       thin_case<double>() && generic_cases() && spacetime_cases() && directional_cases() &&
	       seven_cases<double>() && seven_cases<float>();
}
