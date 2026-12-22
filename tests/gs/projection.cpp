#include <numbers>

#include "almond/math/gs/filtering.hpp"
#include "almond/math/gs/surfel.hpp"

namespace
{
	using namespace almond::math;
	using namespace almond::math::geometry;
	using namespace almond::math::gs;
	using F = frame::View;
	using P = Point<double, F>;
	using D = Direction<double, F>;
	using V = Displacement<double, F>;
	using G = Geometry<double, F>;
	using S = Surfel<double, F>;
	using R = ParametricRay<double, F>;
	using C = ScreenCovariance<double>;
	constexpr ClipConvention convention{Handedness::left, DepthRange::zero_to_one, DepthOrder::forward};
	constexpr Viewport<double> viewport{10, 20, 4, 4, ScreenY::down};
	constexpr CameraIntrinsics<double> camera{2, 4, 1, 2, 4, 4, ScreenY::down, PixelCenters::half_integer};
	auto vec(double x, double y, double z)
	{
		return linalg::make_vec<double, F>(x, y, z);
	}
	auto close(double x, double y, double tol = 2e-12) -> bool
	{
		return std::abs(x - y) <= tol * std::max(1., std::abs(y));
	}

	auto projection_tests() -> bool
	{
		const G g{P{vec(2, -1, 4)}, linalg::diagonal(vec(2, 1, 4))};
		const auto projection = perspective_intrinsics<convention>(camera, 3., 6.).value();
		const auto p = ewa(projection, g, viewport).value();
		if (p.x != 12 || p.y != 23 || p.covariance->xx != 2 || p.covariance->yy != 2 || p.covariance->xy != 1)
			return false;
		const auto q = make_conic(*p.covariance).value();
		if (!close(weight(q, 1., 1.), std::exp(-1. / 3)) || !close(weight(q, 1., -1.), std::exp(-1.)))
			return false;
		auto k = camera;
		k.centers = PixelCenters::integer;
		const auto shifted = ewa(perspective_intrinsics<convention>(k, 3., 6.).value(), g, viewport).value();
		if (shifted.x != 12.5 || shifted.y != 23.5 || shifted.covariance->xy != 1)
			return false;
		const auto flipped = ewa(projection, g, {10, 20, 4, 4, ScreenY::up}).value();
		if (flipped.y != 21 || flipped.covariance->xy != -1)
			return false;
		const auto ortho = orthographic<convention>(Frustum<double>{-2, 2, -2, 2, 1, 9}).value();
		const auto o = ewa(ortho, g, viewport).value();
		if (o.covariance->xx != 4 || o.covariance->yy != 1 || o.covariance->xy != 0)
			return false;
		auto map = linalg::identity<VectorSpace<3, F>, double>();
		map(0, 1) = 1;
		const auto world = ewa(ortho, Affine<double, F, F>{map, {}}, g, viewport).value();
		if (world.covariance->xx != 5 || world.covariance->xy != -1)
			return false;
		auto small = g;
		small.factor = scale(g.factor, 1. / 16);
		const auto large_status = check_linearization(projection, g, viewport, 3.).value();
		const auto small_status = check_linearization(projection, small, viewport, 3.).value();
		if (large_status.near_status != NearStatus::crossing || large_status.max_error_pixels ||
		    small_status.near_status != NearStatus::visible || !(small_status.max_error_pixels.value() > 0) ||
		    check_linearization(ortho, small, viewport, 3.)->max_error_pixels != 0.)
			return false;
		const auto outside = ewa(ortho, G{P{vec(-2.2, 0, 4)}}, viewport).value();
		if (outside.x >= 10 ||
		    pixel_bounds(*support_ellipse(*outside.covariance, outside.x, outside.y, 1., .1), {10, 20, 14, 24}).empty())
			return false;
		auto bad = small;
		bad.factor(0, 0) = NAN;
		const auto invalid = ewa(projection, bad, viewport);
		return invalid && !invalid->covariance && invalid->covariance.error() == NumericError::non_finite &&
		       !ewa(projection, G{}, viewport);
	}

	auto sigma_tests() -> bool
	{
		using Pixel = ScreenSample<double>;
		using Value = std::expected<Pixel, NumericError>;
		const std::array weights{.5, .5};
		const auto seam = sigma_moments(std::array{Pixel{179, 2}, Pixel{-179, 2}}, weights, weights, 360.).value();
		if (seam.x != 180 || seam.covariance.xx != 1)
			return false;
		const G g{P{vec(2, -1, 4)}, linalg::diagonal(vec(2, 1, 4))};
		const auto affine = project_sigma(g,
		                                  [](P p) -> Value
		                                  {
											  const auto& x = p.coordinates();
											  return Pixel{.5 * x[0] - .25 * x[2] + 12, -x[1] - .25 * x[2] + 23};
										  })
		                        .value();
		if (!close(affine.x, 12) || !close(affine.y, 23) || !close(affine.covariance.xx, 2) ||
		    !close(affine.covariance.xy, 1) || !close(affine.covariance.yy, 2))
			return false;
		auto invalid = project_sigma(g,
		                             [](P p) -> Value
		                             {
										 if (p.coordinates()[2] <= 0)
											 return std::unexpected(NumericError::out_of_range);
										 return Pixel{};
									 });
		if (invalid || invalid.error() != NumericError::out_of_range)
			return false;
		// Radial distortion on a narrow cloud. Independent tensor-product Gauss-Hermite integration.
		const G tiny{P{vec(.25, -.1, 1)}, linalg::diagonal(vec(.015, .02, .01))};
		auto distorted = [](P p) -> Value
		{
			const auto& v = p.coordinates();
			const double x = v[0] / v[2], y = v[1] / v[2], s = 1 + .2 * (x * x + y * y);
			return Pixel{x * s, y * s};
		};
		const auto estimate = project_sigma(tiny, distorted).value();
		const double root = std::sqrt(3.);
		const std::array nodes{-root, 0., root};
		const std::array w{1. / 6, 2. / 3, 1. / 6};
		double mx{}, my{}, xx{}, xy{}, yy{};
		for (int i = 0; i < 3; i++)
			for (int j = 0; j < 3; j++)
				for (int k = 0; k < 3; k++)
				{
					const auto [x, y] =
						distorted(P{vec(.25 + .015 * nodes[i], -.1 + .02 * nodes[j], 1 + .01 * nodes[k])}).value();
					const double f = w[i] * w[j] * w[k];
					mx += f * x;
					my += f * y;
					xx += f * x * x;
					xy += f * x * y;
					yy += f * y * y;
				}
		return close(estimate.x, mx, 1e-7) && close(estimate.y, my, 1e-7) &&
		       close(estimate.covariance.xx, xx - mx * mx, 3e-7) && close(estimate.covariance.xy, xy - mx * my, 3e-7) &&
		       close(estimate.covariance.yy, yy - my * my, 3e-7);
	}

	auto bounds_tests() -> bool
	{
		const C c{4, 3.8, 4};
		const auto e = support_ellipse(c, 5.25, 4.5, 1., std::exp(-.5)).value();
		if (intersects(e, {6.5, 2.7, 7., 3.}) || !intersects(e, {4, 4, 6, 6}) ||
		    !support_ellipse(c, 1., 1., .5, .5)->empty() || support_ellipse(c, 1., 1., .5, 0.))
			return false;
		for (double xy : {-3.8, 0., 3.8})
			for (double x : {-1., .125, 5.25, 11.})
				for (double y : {.5, 2., 4.5, 9.5})
				{
					auto test = support_ellipse(C{4, xy, 4}, x, y, .9, .025).value();
					const auto bounds = pixel_bounds(test, {0, 0, 10, 10});
					for (int i = 0; i < 10; i++)
						for (int j = 0; j < 10; j++)
						{
							const double u = i + .5, v = j + .5;
							const double dx = u - x, dy = v - y;
							const bool active =
								.9 * std::exp(-(4 * dx * dx - 2 * xy * dx * dy + 4 * dy * dy) / (2 * (16 - xy * xy))) >
								.025;
							if (active != intersects(test, {u, v, u, v}))
								return false;
							if (active && (i < bounds.left || i >= bounds.right || j < bounds.top ||
							               j >= bounds.bottom || !intersects(test, {u - .5, v - .5, u + .5, v + .5})))
								return false;
						}
				}
		return !make_conic(C{1, 1, 1}) && !make_conic(C{1, 2, 1}) && !make_conic(C{1, NAN, 1}) &&
		       make_conic(C{1e200, 0, 1e200})->xx == 1e-200;
	}

	auto filters() -> bool
	{
		const C c{1, 0, 4};
		const auto f = filter_screen(c, ScreenFilter::compensated, 3.).value();
		if (!close(f.peak_scale, 2 / std::sqrt(28.)) || filter_screen(c, ScreenFilter::dilate, 3.)->peak_scale != 1 ||
		    filter_screen(c, ScreenFilter::dilate, -.1) || filter_screen(C{1, 1, 1}, ScreenFilter::compensated, 1.) ||
		    !filter_screen(C{1, 1, 1}, ScreenFilter::dilate, 1.)->regularized)
			return false;
		const auto clamped = filter_screen(C{2, 1, 2}, ScreenFilter::minimum_variance, 2.).value();
		if (!close(clamped.covariance.xx, 2.5) || !close(clamped.covariance.xy, .5))
			return false;
		const auto custom = filter_custom(c,
		                                  [](C s)
		                                  {
											  return FilteredScreen<double>{{s.xx + 1, s.xy, s.yy}, .8};
										  });
		if (!custom || custom->peak_scale != .8 || custom->covariance.xx != 2)
			return false;
		const auto filtered = filter_spatial(G{P{}, linalg::diagonal(vec(2, 1, 4))}, 3., true).value();
		const auto& b = filtered.geometry.factor;
		const auto t = linalg::compose(b, linalg::transpose(b));
		if (!close(t(0, 0), 7) || !close(t(1, 1), 4) || !close(t(2, 2), 19) ||
		    !close(filtered.peak_scale, 8 / std::sqrt(7. * 4 * 19)))
			return false;
		constexpr double v = .35 * .35;
		for (auto mode :
		     {ScreenFilter::original, ScreenFilter::minimum_variance, ScreenFilter::dilate, ScreenFilter::compensated})
		{
			const auto kernel = filter_screen(C{v, 0, v}, mode, .3).value();
			const auto q = make_conic(kernel.covariance).value();
			const double var = mode == ScreenFilter::original         ? v :
			                   mode == ScreenFilter::minimum_variance ? .3 :
			                                                            v + .3;
			const double amplitude = mode == ScreenFilter::compensated ? v / var : 1.;
			if (!close(kernel.peak_scale * kernel.covariance.xx, var * amplitude))
				return false;
			for (int i = 0; i < 8; i++)
			{
				double sum{}, reference{};
				for (int j = -8; j <= 8; j++)
					for (int k = -8; k <= 8; k++)
					{
						const double x = j - i / 8., y = k;
						sum += weight(q, x, y, kernel.peak_scale);
						reference += amplitude * std::exp(-.5 * (x * x + y * y) / var);
					}
				if (!close(sum, reference))
					return false;
			}
		}
		return true;
	}

	auto ray_tests() -> bool
	{
		const G g{};
		const R ray{P{vec(1, 0, 0)}, D{vec(1, 0, 0)}};
		const auto sample = evaluate_ray(g, ray).value();
		if (sample.line_parameter != -1 || sample.parameter != 0 || !close(sample.peak, std::exp(-.5)) ||
		    !close(sample.integral, std::sqrt(std::numbers::pi / 2) * std::erfc(std::sqrt(.5))))
			return false;
		if (evaluate_ray(g, R{}) || evaluate_ray(G{P{}, linalg::diagonal(vec(1, 0, 1))}, ray))
			return false;
		const G ellipsoid{P{}, linalg::diagonal(vec(2, 1, 4))};
		for (double speed : {.5, 1., 2., 5.})
		{
			const R line{P{vec(-1, .5, 1)}, D{vec(speed, 0, speed)}, -.25 / speed, 1.5 / speed};
			const auto result = evaluate_ray(ellipsoid, line).value();
			constexpr int n = 16384;
			double sum = 0;
			for (int i = 0; i < n; ++i)
			{
				const double u = -.25 + 1.75 * (i + .5) / n;
				sum += std::exp(-.5 * ((u - 1) * (u - 1) / 4 + .25 + (u + 1) * (u + 1) / 16));
			}
			if (!close(result.integral, sum * std::sqrt(2.) * 1.75 / n, 2e-9) || !close(result.parameter, .6 / speed))
				return false;
		}
		return true;
	}

	auto surface_tests() -> bool
	{
		S disk{P{}, V{vec(1, 0, 0)}, V{vec(1, 1, 0)}};
		const auto uv = surfel_coordinates(disk, P{vec(3, 2, 0)}).value();
		if (!close(uv.u, 1) || !close(uv.v, 2) || !close(uv.weight, std::exp(-2.5)) ||
		    tangent_frame(disk)->normal.coordinates()[2] != 1)
			return false;
		std::swap(disk.a, disk.b);
		if (tangent_frame(disk)->normal.coordinates()[2] != -1 || surfel_coordinates(disk, P{vec(0, 0, 1)}))
			return false;
		const auto scaled =
			transform_surfel(Affine<double, F>{linalg::diagonal(vec(2, 3, 4)), V{vec(1, 2, 3)}}, disk).value();
		const auto mapped = scaled.at(2, 1).coordinates();
		if (mapped[0] != 7 || mapped[1] != 8 || mapped[2] != 3 ||
		    transform_surfel(Affine<double, F>{linalg::diagonal(vec(0, 1, 1)), {}}, disk))
			return false;
		S tilted{P{vec(0, 0, 2)}, V{vec(1, 0, 1)}, V{vec(0, 1, 0)}};
		const R ray{P{}, D{vec(1. / 3, 0, 1)}};
		const auto hit = intersect_surfel(tilted, ray).value();
		if (hit.status != SurfaceStatus::hit || !close(hit.u, 1) || hit.v != 0 || !close(*hit.depth, 3) ||
		    !close(*hit.parameter, 3) || !close(hit.weight, std::exp(-.5)) ||
		    intersect_surfel(tilted, ray, SurfaceSide::front)->status != SurfaceStatus::wrong_side)
			return false;
		// Independent homogeneous ray-plane constraints (x - p z = y - q z = 0).
		for (double x : {-.7, 0., .1, .4, .75})
			for (double y : {-.1, .5, .75})
			{
				const auto result = intersect_surfel(tilted, R{P{}, D{vec(x, y, 1)}}).value();
				const double u = 2 * x / (1 - x), v = 2 * y + y * u;
				if (!close(result.u, u) || !close(result.v, v) || !close(*result.depth, 2 + u) ||
				    !close(result.weight, std::exp(-.5 * (u * u + v * v))))
					return false;
			}
		tilted.a = V{vec(-1, 0, -1)};
		const auto reversed = intersect_surfel(tilted, ray, SurfaceSide::front).value();
		if (reversed.status != SurfaceStatus::hit || !close(reversed.weight, hit.weight) || !close(reversed.u, -1))
			return false;
		if (intersect_surfel(tilted, R{P{}, D{vec(0, 0, -1)}})->status != SurfaceStatus::outside_interval ||
		    intersect_surfel(tilted, R{P{}, D{vec(0, 1, 0)}})->status != SurfaceStatus::parallel)
			return false;
		const auto projection = perspective_intrinsics<convention>(camera, .1, 12.).value();
		const auto support = project_surfel(projection, tilted, viewport, .1, 1.).value();
		for (int i = 0; i < 100; i++)
		{
			const double phase = i * 2 * std::numbers::pi / 100;
			const auto p = project(projection, tilted.at(std::sin(phase), std::cos(phase)), viewport)->coordinates();
			if (p[0] < support.bounds.left || p[0] > support.bounds.right || p[1] < support.bounds.top ||
			    p[1] > support.bounds.bottom)
				return false;
		}
		if (project_surfel(projection, tilted, viewport, .1, 3.)->near_status != NearStatus::crossing)
			return false;
		tilted.a = V{vec(0, 0, 1)};
		const auto edge = project_surfel(projection, tilted, viewport, .1, 1., .5).value();
		const auto miss = intersect_surfel(tilted, R{P{}, D{vec(0, 0, 1)}}).value();
		return edge.grazing && edge.bounds.right - edge.bounds.left >= 1 && miss.status == SurfaceStatus::coplanar &&
		       !miss.depth && !miss.parameter && surfel_coverage(miss, 0., 0., .5).value() == 1 &&
		       surfel_coverage(miss, 0., 0., 0.).value() == 0;
	}
} // namespace
auto gs_projection_tests() -> bool
{
	return projection_tests() && sigma_tests() && bounds_tests() && filters() && ray_tests() && surface_tests();
}
