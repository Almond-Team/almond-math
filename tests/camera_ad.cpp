

#include "almond/math/calculus.hpp"
#include "almond/math/calculus/reverse.hpp"
#include "almond/math/geometry/differential_camera.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace geometry;
		constexpr ClipConvention convention{Handedness::left, DepthRange::zero_to_one, DepthOrder::forward};
		using View = frame::View;
		using P = Point<double, View>;
		using V = Displacement<double, View>;
		using D = PixelDifferential<double, convention, View>;
		template <typename X>
		concept Applies = requires(D d, X x) { d.apply(x); };
		static_assert(Applies<V> && !Applies<P> && !Applies<Normal<double, View>> &&
		              !Applies<Displacement<double, frame::World>>);
		auto vec(double x, double y, double z)
		{
			return linalg::make_vec<double, View>(x, y, z);
		}
		const P point{vec(2, -1, 4)};
		const V direction{vec(1, 0, 1)};
		constexpr Viewport<double> viewport{10, 20, 4, 4, ScreenY::down};
		constexpr CameraIntrinsics<double> camera{2, 4, 1, 2, 4, 4, ScreenY::down, PixelCenters::half_integer};
		auto fixed() -> bool
		{
			auto projection = perspective<convention>(Frustum<double>{-1, 1, -1, 1, 1, 9}).value();
			auto d = project_with_jacobian(projection, point, {-1, -1, 2, 2, ScreenY::up})->differential.value();
			auto v = d.apply(direction);
			linalg::Covector<D::Range, double> w;
			w[0] = 2;
			w[1] = -1;
			auto a = d.pullback(w);
			if (v[0] != 0.125 || v[1] != 0.0625 || a[0] != 0.5 || a[1] != -0.25 || a[2] != -5. / 16 ||
			    linalg::pair(a, direction.coordinates()) != 3. / 16 || linalg::pair(w, v) != 3. / 16)
				return false;
			Frustum<double> bounds{-1, 3, -2, 2, 1, 9};
			auto off = perspective<convention>(bounds).value();
			auto ortho = orthographic<convention>(bounds).value();
			auto s = project_with_jacobian(off, point, viewport)->differential.value();
			auto o = project_with_jacobian(ortho, point, viewport)->differential.value();
			auto linear = linalg::identity<VectorSpace<3, View>, double>();
			Affine<double, View, View> map{linear, V{vec(3, 5, 7)}};
			auto moved = transform_point(map, point + direction) - transform_point(map, point);
			return s.jacobian(0, 0) == 0.25 && s.jacobian(0, 2) == -0.125 && o.jacobian(0, 0) == 1 &&
			       o.jacobian(0, 2) == 0 && moved.coordinates()[0] == 1;
		}
		template <std::size_t Index>
		auto convention_check() -> bool
		{
			constexpr ClipConvention c{Index & 1 ? Handedness::right : Handedness::left,
			                           Index & 2 ? DepthRange::negative_one_to_one : DepthRange::zero_to_one,
			                           Index & 4 ? DepthOrder::reverse : DepthOrder::forward};
			for (auto y : {ScreenY::up, ScreenY::down})
				for (auto cy : {ScreenY::up, ScreenY::down})
					for (auto center : {PixelCenters::integer, PixelCenters::half_integer})
						for (auto sign : {-1., 1.})
						{
							auto k = camera;
							k.vertical = cy;
							k.centers = center;
							auto projection = perspective_intrinsics<c>(k, 3., 6.).value();
							auto vp = viewport;
							vp.vertical = y;
							P p{vec(2, -1, sign * 4)};
							auto r = project_with_jacobian(projection, p, vp).value();
							auto value = project(projection, p, vp).value();
							auto shifted = vp;
							shifted.x += 5;
							shifted.y += 7;
							auto s = project_with_jacobian(projection, p, shifted).value();
							vp.vertical = y == ScreenY::up ? ScreenY::down : ScreenY::up;
							auto flipped = project_with_jacobian(projection, p, vp).value();
							if (std::abs(s.screen.coordinates()[0] - value.coordinates()[0] - 5) > 1.e-12 ||
							    std::abs(s.screen.coordinates()[1] - value.coordinates()[1] - 7) > 1.e-12)
								return false;
							for (std::size_t i = 0; i < 3; ++i)
							{
								if (value.coordinates()[i] != r.screen.coordinates()[i])
									return false;
								for (std::size_t j = 0; j < 2; ++j)
								{
									auto d = r.differential->jacobian(j, i);
									if (d != s.differential->jacobian(j, i) ||
									    d != (j ? -1. : 1.) * flipped.differential->jacobian(j, i))
										return false;
								}
							}
						}
			return true;
		}
		auto conventions() -> bool
		{
			if (![]<std::size_t... I>(std::index_sequence<I...>)
			    {
					return (convention_check<I>() && ...);
				}(std::make_index_sequence<8>{}))
				return false;
			auto a = perspective_intrinsics<convention>(camera, 3., 6.).value();
			auto k = camera;
			k.centers = PixelCenters::integer;
			auto b = perspective_intrinsics<convention>(k, 3., 6.).value();
			auto x = project_with_jacobian(a, point, viewport).value();
			auto y = project_with_jacobian(b, point, viewport).value();
			for (std::size_t i = 0; i < 2; ++i)
			{
				if (std::abs(y.screen.coordinates()[i] - x.screen.coordinates()[i] - 0.5) > 1.e-12)
					return false;
				for (std::size_t j = 0; j < 3; ++j)
					if (std::abs(x.differential->jacobian(i, j) - y.differential->jacobian(i, j)) > 1.e-12)
						return false;
			}
			auto invalid = viewport;
			invalid.width = 0;
			auto overflow = viewport;
			overflow.width = std::numeric_limits<double>::max();
			auto off = project_with_jacobian(a, P{vec(100, -1, 4)}, viewport);
			auto error = [&](P p, Viewport<double> vp, NumericError expected)
			{
				auto result = project_with_jacobian(a, p, vp);
				return !result && result.error() == expected;
			};
			return error(P{}, viewport, NumericError::zero_weight) &&
			       error(point, invalid, NumericError::invalid_argument) &&
			       error(P{vec(NAN, 0, 1)}, viewport, NumericError::non_finite) &&
			       error(P{vec(100, -1, 4)}, overflow, NumericError::out_of_range) && off && off->differential &&
			       off->screen.coordinates()[0] > 14;
		}
		auto fixture()
		{
			return observe<convention>(camera, 3., 6., point, viewport,
			                           linalg::make_vec<double, ScreenFrame<convention, View>>(10., 24.))
			    .value();
		}
		auto calibration() -> bool
		{
			const auto obs = fixture();
			auto screen = obs.screen.coordinates();
			if (screen[0] != 12 || screen[1] != 23 || screen[2] != 0.5 || obs.loss != 2.5 || obs.residual[0] != 2 ||
			    obs.residual[1] != -1)
				return false;
			auto fn = [](auto x, auto y, auto z, auto fx, auto fy, auto cx, auto cy)
			{
				auto xy = calibrated_xy<convention>(camera, viewport, std::array{x, y, z}, std::array{fx, fy, cx, cy});
				return observation_loss(xy, std::array{10., 24.});
			};
			auto p = calculus::at(2., -1., 4., 2., 4., 1., 2.);
			auto forward = calculus::value_and_jacobian<4>(fn, p).value();
			auto subset = calculus::wrt(calculus::argument(4), calculus::argument(0));
			auto chosen = calculus::value_and_jacobian<2>(fn, p, subset).value();
			calculus::reverse::Tape<double> t;
			std::array vars{t.input(), t.input(), t.input(), t.input(), t.input(), t.input(), t.input()};
			auto plan = t.freeze({std::apply(fn, vars)});
			std::array inputs{2., -1., 4., 2., 4., 1., 2.};
			auto snapshot = plan.linearize(inputs).value();
			auto b = snapshot.gradient().value();
			const std::array grad{1., 1., -0.25, 1., -0.25, 2., -1.};
			const std::array jx{0.5, 0., -0.25, 0.5, 0., 1., 0.}, jy{0., -1., -0.25, 0., 0.25, 0., 1.};
			for (std::size_t i = 0; i < 7; ++i)
			{
				auto numerical = calculus::difference(
									 [&](double v)
									 {
										 auto a = inputs;
										 a[i] = v;
										 return std::apply(fn, a);
									 },
									 inputs[i], 1.e-5)
				                     .value();
				auto g = i < 3 ? obs.point_gradient()[i] : obs.calibration_gradient()[i - 3];
				if (g != grad[i] || b.components[i] != g || forward.columns[i] != g || std::abs(numerical - g) > 1.e-8)
					return false;
				for (std::size_t j = 0; j < 2; ++j)
				{
					auto entry = i < 3 ? obs.point.jacobian(j, i) : obs.intrinsics(j, i - 3);
					if (entry != (j ? jy : jx)[i])
						return false;
				}
			}
			return chosen.columns == std::vector<double>{-0.25, 1} &&
			       snapshot.gradient(subset)->components == chosen.columns;
		}
		auto curvature() -> bool
		{
			auto o = fixture();
			auto v = o.point.apply(direction);
			auto d2 = projection_second(o.point, direction, direction);
			auto hv = loss_hvp(o, direction);
			auto p = perspective_intrinsics<convention>(camera, 3., 6.).value();
			auto series = projection_series<4>(project_with_jacobian(p, point, viewport).value(), direction);
			auto ortho = orthographic<convention>(Frustum<double>{-1, 3, -2, 2, 1, 9}).value();
			auto d = project_with_jacobian(ortho, point, viewport)->differential.value();
			auto b = jacobian_derivative(d, direction);
			auto radial = jacobian_derivative(o.point, V{point.coordinates()});
			for (std::size_t i = 0; i < 2; ++i)
				for (std::size_t j = 0; j < 3; ++j)
					if (b(i, j) != 0 || radial(i, j) != -o.point.jacobian(i, j))
						return false;
			return v[0] == 0.25 && v[1] == -0.25 && d2[0] == -0.125 && d2[1] == 0.125 && hv[0] == -0.125 &&
			       hv[1] == 0 && hv[2] == -0.125 && linalg::pair(hv, direction.coordinates()) == -0.25 &&
			       linalg::dot(v, v) == 0.125 && series[2][0] * 2 == d2[0] && series[4][1] == 1. / 256;
		}
		auto transport() -> bool
		{
			auto d = fixture().point;
			auto sigma = linalg::diagonal(vec(4, 1, 16));
			auto [c, b] = pixel_covariance(d, sigma, direction);
			auto radial = pixel_covariance(d, sigma, V{point.coordinates()}).second;
			for (std::size_t i = 0; i < 2; ++i)
				for (std::size_t j = 0; j < 2; ++j)
					if (c(i, j) != (i == j ? 2. : 1.) || b(i, j) != (i == 1 && j == 1 ? -1.5 : -0.5) ||
					    radial(i, j) != -2 * c(i, j))
						return false;
			auto [a, r] = pixel_covariance(d, linalg::diagonal(vec(1, 0, 0)), V{}, linalg::diagonal(vec(0, 1, 0)));
			return a(0, 0) == 0.25 && a(1, 1) == 0 && a(0, 1) == 0 && r(1, 1) == 1 && r(0, 0) == 0 && r(1, 0) == 0;
		}
	} // namespace
	auto camera_ad() -> bool
	{
		return transport() && curvature() && calibration() && conventions() && fixed();
	}
} // namespace almond::math::tests
