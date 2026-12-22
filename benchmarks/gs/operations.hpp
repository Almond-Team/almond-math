#pragma once

#include <array>
#include <stdexcept>
#include <vector>

#include "almond/math/gs/appearance.hpp"
#include "almond/math/gs/conditional.hpp"
#include "almond/math/gs/coverage_derivatives.hpp"
#include "almond/math/gs/motion.hpp"
#include "almond/math/gs/projection_derivatives.hpp"
#include "almond/math/spectral/sh/temporal.hpp"

namespace gs_bench::operations
{
	using namespace almond::math;
	using namespace almond::math::gs;
	using Frame = geometry::frame::View;
	using Point = geometry::Point<double, Frame>;
	using Direction = geometry::Direction<double, Frame>;
	using Displacement = geometry::Displacement<double, Frame>;
	using Answer = std::array<double, 3>;
	using G = Geometry<double, Frame>;
	using M4 = Gaussian4D<double, Frame>;
	using M6 = Gaussian6D<double, Frame>;
	using M7 = Gaussian7D<double, Frame>;
	constexpr geometry::ClipConvention clip{geometry::Handedness::left, geometry::DepthRange::zero_to_one,
	                                        geometry::DepthOrder::forward};
	constexpr geometry::CameraIntrinsics<double> camera{
		2, 4, 1, 2, 4, 4, geometry::ScreenY::down, geometry::PixelCenters::half_integer};
	constexpr geometry::Viewport<double> viewport{0, 0, 4, 4, geometry::ScreenY::down};
	constexpr std::size_t rows = 31;
	enum class Path
	{
		activation,
		shape,
		surface,
		volume,
		ewa_projection,
		sigma,
		minimum,
		dilate,
		compensated,
		spatial,
		sh0,
		sh1,
		sh2,
		sh3,
		temporal,
		twist,
		slice4,
		slice6,
		slice7,
		first_time,
		first_view,
		jvp,
		vjp,
		coverage_ad
	};

	struct Scenario
	{
		Path path;
		const char* name;
	};
	inline constexpr Scenario scenarios[]{{Path::activation, "GS_Activation"},
	                                      {Path::shape, "GS_PrincipalAxes"},
	                                      {Path::surface, "GS_IntersectDisk"},
	                                      {Path::volume, "GS_IntegrateRay"},
	                                      {Path::ewa_projection, "GS_EWA"},
	                                      {Path::sigma, "GS_SigmaDistortion"},
	                                      {Path::minimum, "GS_FilterMinimum"},
	                                      {Path::dilate, "GS_FilterDilation"},
	                                      {Path::compensated, "GS_FilterCompensated"},
	                                      {Path::spatial, "GS_FilterSpatial"},
	                                      {Path::sh0, "GS_SH0"},
	                                      {Path::sh1, "GS_SH1"},
	                                      {Path::sh2, "GS_SH2"},
	                                      {Path::sh3, "GS_SH3"},
	                                      {Path::temporal, "GS_TemporalSH"},
	                                      {Path::twist, "GS_Twist"},
	                                      {Path::slice4, "GS_4D"},
	                                      {Path::slice6, "GS_6D"},
	                                      {Path::slice7, "GS_7D"},
	                                      {Path::first_time, "GS_7D_TimeFirst"},
	                                      {Path::first_view, "GS_7D_ViewFirst"},
	                                      {Path::jvp, "GS_EwaJVP"},
	                                      {Path::vjp, "GS_EwaVJP"},
	                                      {Path::coverage_ad, "GS_CoverageAD"}};

	inline auto vec(double x, double y, double z)
	{
		return linalg::make_vec<double, Frame>(x, y, z);
	}

	template <typename Model>
	inline auto conditional()
	{
		typename Model::Blocks blocks{};
		blocks.xx = linalg::identity<typename Model::X, double>();
		blocks.uu = linalg::identity<typename decltype(blocks.mean_u)::space_type, double>();
		blocks.xu(0, 0) = .5;
		if constexpr (std::same_as<Model, M7>)
			blocks.xu(0, 1) = .25;
		return Model::from_blocks(blocks, .8).value();
	}

	struct Row
	{
		double x;
		geometry::UnitDirection<double, Frame> view;
		Parameters<double, Frame> raw;
		G geometry;
		Surfel<double, Frame> disk;
		ParametricRay<double, Frame> ray;
		SHCoefficients<double> coefficients{};
		TwistMotion<double, Frame> twist{};
		std::array<double, 12> temporal{};
		EwaAD<double, clip, Frame> ad;
		explicit Row(double value)
			: x(value), view(orthographic_condition(Direction{vec(x, 0, 1)}).value()),
			  raw{Point{vec(x, 0, 4)}, vec(x, 0, -x), {1, 0, 0, x}, x},
			  geometry{raw.center, linalg::diagonal(vec(2, 1, 4))},
			  disk{Point{vec(0, 0, 2)}, Displacement{vec(1, 0, 1)}, Displacement{vec(0, 1, 0)}},
			  ray{Point{}, Direction{vec(x, 0, 1)}},
			  ad(EwaAD<double, clip, Frame>::calibrated(camera, 1., 9., geometry, viewport).value())
		{
			for (unsigned l = 0; l <= 3; l++)
			{
				coefficients[l * (l + 1)] = {x, 1 - x, l * .25};
			}
			twist.profile = TwistModel::trigs;
			twist.base = {vec(0, 0, 1), vec(0, 0, 2)};
			twist.residual[1].angular = vec(0, 0, .25);
			temporal[0] = 1;
			temporal[4] = x;
			temporal[10] = .5;
		}
	};

	struct Fixture
	{
		geometry::Projective<double, clip, Frame> projection =
			geometry::perspective_intrinsics<clip>(camera, 1., 9.).value();
		M4 t = conditional<M4>();
		M6 d = conditional<M6>();
		M7 td = conditional<M7>();
		std::vector<Row> input;
		Fixture()
		{
			input.reserve(rows);
			for (std::size_t i = 0; i < rows; ++i)
				input.emplace_back(.1 + .2 * double((17 * i) % rows) / (rows - 1));
		}

		/// One query. Preparation of calibration, EWA differentials and conditional factors is outside timing.
		[[nodiscard]] auto run(Path path, std::size_t i) const -> Answer
		{
			const auto& row = input[i];
			const auto& g = row.geometry;
			const double x = row.x;
			auto unpack = [](const auto& y) -> Answer
			{
				return {y.mean[0], y.covariance(0, 0), y.alpha};
			};
			switch (path)
			{
				case Path::activation:
					{
						auto a = activate(row.raw).value();
						return {a.scale[0], a.orientation.raw().real(), a.alpha};
					}
				case Path::shape:
					{
						const auto a = linalg::principal_axes(g.factor).value();
						return {a.lengths[0], a.lengths[1], a.lengths[2]};
					}
				case Path::surface:
					{
						auto result = intersect_surfel(row.disk, row.ray).value();
						return {result.u, result.depth.value(), result.weight};
					}
				case Path::volume:
					{
						auto r = evaluate_ray(g, row.ray).value();
						return {r.parameter, r.peak, r.integral};
					}
				case Path::ewa_projection:
					{
						auto p = ewa(projection, g, viewport).value();
						return {p.x, p.covariance.value().xx, p.covariance.value().yy};
					}
				case Path::sigma:
					{
						auto p = project_sigma(g,
						                       [](Point v) -> std::expected<ScreenSample<double>, NumericError>
						                       {
												   const auto& a = v.coordinates();
												   return ScreenSample<double>{a[0] + .1 * a[0] * a[0], a[1]};
											   })
						             .value();
						return {p.x, p.covariance.xx, p.covariance.yy};
					}
				case Path::minimum:
				case Path::dilate:
				case Path::compensated:
					{
						auto mode = path == Path::minimum ? ScreenFilter::minimum_variance :
						            path == Path::dilate  ? ScreenFilter::dilate :
						                                    ScreenFilter::compensated;
						auto f = filter_screen(ScreenCovariance<double>{x, 0, 2}, mode, .4).value();
						return {f.covariance.xx, f.covariance.yy, f.peak_scale};
					}
				case Path::spatial:
					{
						auto f = filter_spatial(g, x, true).value();
						return {f.geometry.factor(2, 0), f.geometry.factor(0, 1), f.peak_scale};
					}
				case Path::sh0:
				case Path::sh1:
				case Path::sh2:
				case Path::sh3:
					return evaluate_sh(row.coefficients, unsigned(path) - unsigned(Path::sh0), row.view.direction())
					    .value();
				case Path::temporal:
					{
						auto weights = sh::TimeDomain{sh::TimeBasis::fourier}.weights(x, 3).value();
						auto result =
							sh::TemporalSignal{1, row.temporal, weights}.evaluate(row.view.direction()).value();
						return {result.value, result.rate, weights[2].value};
					}
				case Path::twist:
					{
						auto motion = pose_at(row.twist, x).value();
						return {motion.map.linear(1, 0), motion.map.translation.coordinates()[2], motion.visibility};
					}
				case Path::slice4:
					return unpack(t.evaluate(x).value());
				case Path::slice6:
					return unpack(d.evaluate(row.view).value());
				case Path::slice7:
					return unpack(td.evaluate(x, row.view).value());
				case Path::first_time:
					return unpack(td.at_time(x).value().evaluate(row.view).value());
				case Path::first_view:
					return unpack(td.at_direction(row.view).value().evaluate(x).value());
				case Path::jvp:
					{
						auto v = row.ad.jvp({{vec(1, 0, 1), {}}, {}}).value();
						return {v.x, v.covariance.xx, v.covariance.yy};
					}
				case Path::vjp:
					{
						auto v = row.ad.vjp({1, 0, {1, 0, 1}}).value();
						return {v.geometry.center[0], v.geometry.center[2], v.calibration[0]};
					}
				case Path::coverage_ad:
					{
						auto ad =
							CoverageAD<double>::prepare({1, 0, 1}, x, 0., .75, ScreenFilter::compensated, .5).value();
						const auto v = ad.vjp(1.);
						return {ad.value(), v.dx, v.peak};
					}
			}
			throw std::invalid_argument("Unknown GS operation");
		}
	};

	/// Independent formulas for this fixture only. Timed measurements never call this routine.
	[[nodiscard]] inline auto reference(Path path, double x) -> Answer
	{
		const double z = 1 / std::sqrt(1 + x * x), vx = x * z;
		const double pi = std::numbers::pi;
		switch (path)
		{
			case Path::activation:
				return {std::exp(x), z, 1 / (1 + std::exp(-x))};
			case Path::shape:
				return {4, 2, 1};
			case Path::surface:
				{
					const double u = 2 * x / (1 - x);
					return {u, 2 + u, std::exp(-u * u / 2)};
				}
			case Path::volume:
				{
					const double a = .25 * x * x + 1. / 16, b = .25 * x * x + .25, mean = b / a;
					const double peak = std::exp(-.5 * (1 + .25 * x * x - b * b / a));
					return {mean, peak, peak * std::sqrt(pi / (2 * a)) * (1 + std::erf(mean * std::sqrt(a / 2))) / z};
				}
			case Path::ewa_projection:
				return {1 + x / 2, 1 + x * x / 4, 1};
			case Path::sigma:
				return {x + .1 * (x * x + 4), 4 * (1 + .2 * x) * (1 + .2 * x) + .64, 1};
			case Path::minimum:
				return {.4, 2, 1};
			case Path::dilate:
				return {x + .4, 2.4, 1};
			case Path::compensated:
				return {x + .4, 2.4, std::sqrt(2 * x / ((x + .4) * 2.4))};
			case Path::spatial:
				return {std::sqrt(16 + x), std::sqrt(4 + x), 8 / std::sqrt((16 + x) * (4 + x) * (1 + x))};
			case Path::sh0:
			case Path::sh1:
			case Path::sh2:
			case Path::sh3:
				{
					const std::array p{1., z, (3 * z * z - 1) / 2, (5 * z * z * z - 3 * z) / 2};
					Answer out{};
					for (unsigned l = 0; l <= unsigned(path) - unsigned(Path::sh0); ++l)
					{
						const double f = std::sqrt((2 * l + 1) / (4 * pi)) * p[l];
						out[0] += x * f;
						out[1] += (1 - x) * f;
						out[2] += l * .25 * f;
					}
					return out;
				}
			case Path::temporal:
				{
					const double a = 1 / std::sqrt(4 * pi), b = .5 * z * std::sqrt(3 / (4 * pi)),
								 s = std::sin(2 * pi * x), c = std::cos(2 * pi * x);
					return {a * (1 + x * c) + b * s, 2 * pi * (-a * x * s + b * c), s};
				}
			case Path::twist:
				{
					const double b = .5 + .25 * x;
					return {std::sin(x * (1 + .5 * b * (1 - b))), 2 * x, std::exp(-x * x / 2)};
				}
			case Path::slice4:
				return {.5 * x, .75, .8 * std::exp(-.5 * x * x)};
			case Path::slice6:
				return {.5 * vx, .75, .8 * std::exp(-.5)};
			case Path::slice7:
			case Path::first_time:
			case Path::first_view:
				return {.5 * x + .25 * vx, .6875, .8 * std::exp(-.5 * (x * x + 1))};
			case Path::jvp:
				return {.5 - x / 8, -.5 + .5 * x - .25 * x * x, -.5};
			case Path::vjp:
				return {.5 + .5 * x, -x / 8 - 1 - .25 * x * x, x / 4 + 1 + .25 * x * x};
			case Path::coverage_ad:
				{
					const double response = .5 * std::exp(-x * x / 3);
					return {response, -x * response / 1.5, response / .75};
				}
		}
		throw std::invalid_argument("Unknown GS operation");
	}

	struct Check
	{
		double checksum{}, expected{}, max_absolute{};
		bool valid = true;
	};

	[[nodiscard]] inline auto validate(const Fixture& fixture, Path path) -> Check
	{
		Check result{};
		for (std::size_t i = 0; i < rows; i++)
		{
			const auto measured = fixture.run(path, i), expected = reference(path, fixture.input[i].x);
			for (std::size_t j = 0; j < 3; j++)
			{
				const double weight = double(1 + 3 * i + j);
				result.checksum += weight * measured[j];
				result.expected += weight * expected[j];
				const double error = std::abs(measured[j] - expected[j]);
				result.max_absolute = std::max(result.max_absolute, error);
				result.valid &= std::isfinite(measured[j]) && error <= 2e-12 + 2e-11 * std::abs(expected[j]);
			}
		}
		result.valid &= std::abs(result.checksum - result.expected) <= 1e-8 + 2e-11 * std::abs(result.expected);
		return result;
	}
} // namespace gs_bench::operations
