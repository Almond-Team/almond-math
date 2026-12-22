#include "almond/math/gs/processing.hpp"
#if defined(ALMOND_GS_COMPARE_LIBIGL)
#include <igl/barycentric_coordinates.h>
#endif
#if defined(ALMOND_GS_COMPARE_LICHTFELD)
#include <core/splat_transform_math.hpp>
#include <core/temporal_motion.hpp>

#include "almond/math/gs/motion.hpp"
#endif

namespace
{
	using namespace almond::math;
	using namespace almond::math::gs;
	using F = geometry::frame::World;
	using V = VectorSpace<3, F>;
	using P = geometry::Point<double, F>;
	using N = geometry::Normal<double, F>;
	using D = geometry::Direction<double, F>;
	using K = probability::GaussianKernel<V, double>;
	using Term = fields::GaussianTerm<V, double>;
	using Member = ClusterMember<double, F>;
	using RGB = std::array<double, 3>;
	const auto identity = linalg::identity<V, double>();
	auto vec(double x, double y, double z)
	{
		return linalg::make_vec<double, F>(x, y, z);
	}
	auto close(double x, double y, double tolerance = 2e-12)
	{
		return std::abs(x - y) < tolerance;
	}
	auto kernel(double x)
	{
		return K::from_factor(vec(x, 0, 0), identity).value();
	}

#if defined(ALMOND_GS_COMPARE_LICHTFELD)
	auto compare_lichtfeld() -> bool
	{
		// Compare invariant ellipsoid shape, not the signs of its principal axes.
		for (float sign : {-1.f, 1.f})
			for (float short_log : {-10.f, -1.f, 0.f})
			{
				using namespace lfs::core::splat_transform;
				const LinearTransform a{{sign, .4f, .1f, 0, 1.5f, -.5f, .3f, 0, 1}};
				const std::array logs{.25f, 0.f, short_log};
				const std::array q{.9f, .2f, .3f, -.1f};
				std::array<float, 3> scales{};
				std::array<float, 4> orientation{};
				affine_geometry(a, logs.data(), q.data(), scales.data(), orientation.data());
				auto factor = [](const auto& s, const auto& r)
				{
					Parameters<float> p;
					p.log_scale = linalg::make_vec(s[0], s[1], s[2]);
					p.quaternion = r;
					return activate(p).value().geometry_value().factor;
				};
				linalg::Mat3<float> linear;
				for (std::size_t i = 0; i < 3; i++)
					for (std::size_t j = 0; j < 3; j++)
						linear(i, j) = a.rows[i * 3 + j];
				const auto b = linalg::compose(linear, factor(logs, q));
				const auto axes = linalg::principal_axes(b).value();
				const auto expected = factor(scales, orientation);
				const auto covariance = linalg::compose(b, linalg::transpose(b));
				const auto actual = linalg::compose(expected, linalg::transpose(expected));
				for (std::size_t i = 0; i < 3; i++)
				{
					if (!close(std::log(axes.lengths[i]), scales[i], 3e-6))
						return false;
					for (std::size_t j = 0; j < 3; j++)
						if (!close(actual(i, j), covariance(i, j), 3e-6))
							return false;
				}
			}
		for (bool quartic : {false, true})
		{
			lfs::core::TemporalMotion reference{};
			reference.anchor = {.5, .4, .7};
			reference.center_seconds = .65;
			reference.log_duration = -.25;
			reference.axial_quartic = quartic;
			reference.base = {{.3, .7, .4}, {.1, .2, -.4}};
			reference.residuals[0] = {{.1, -.15, .05}, {.3, -.25, .25}};
			reference.residuals[1].angular = {.2, .35, .15};
			reference.residuals[2].angular = {-.12, .06, -.2};
			TwistMotion<double, F> motion;
			motion.profile = quartic ? TwistModel::axial_quartic : TwistModel::trigs;
			motion.quartic = {.1, .2, -.4, .3, -.25};
			motion.pivot = P{vec(.5, .4, .7)};
			motion.epoch = reference.center_seconds;
			motion.log_duration = reference.log_duration;
			auto convert = [](glm::dvec3 v)
			{
				return vec(v.x, v.y, v.z);
			};
			motion.base = {convert(reference.base.angular), convert(reference.base.linear)};
			for (std::size_t i = 0; i < 3; ++i)
				motion.residual[i] = {convert(reference.residuals[i].angular), convert(reference.residuals[i].linear)};
			for (double seconds : {-2., -.3, .65, .650000001, .9, 1.5, 4.})
			{
				const auto sample =
					lfs::core::evaluate_temporal_motion({1., 2., 3.}, {1., 0., 0., 0.}, reference, seconds);
				const auto result = pose_at(motion, seconds).value();
				const auto center = geometry::transform_point(result.map, P{vec(1, 2, 3)});
				const auto rotation = glm::mat3_cast(sample.rotation);
				if (!close(result.visibility, sample.visibility) ||
				    linalg::length(center.coordinates() - convert(sample.mean)) > 2e-12)
					return false;
				for (int j = 0; j < 3; ++j)
					for (int k = 0; k < 3; ++k)
						if (!close(result.map.linear(j, k), rotation[k][j]))
							return false;
			}
		}
		return true;
	}
#endif

	auto field_tests() -> bool
	{
		const std::array terms{Term{kernel(-1), 2}, Term{kernel(1), 2}};
		const fields::GaussianField<V> field{terms};
		static_assert(fields::FieldLike<decltype(field)>);
		auto center = field.evaluate({}).value();
		if (!close(center.value, 4 * std::exp(-.5)) || !close(center.level(1).value(), center.value - 1) ||
		    field_normal(center) || linalg::length(center.gradient) != 0 || !close(center.hessian(1, 1), -center.value))
			return false;
		const std::array<std::size_t, 1> left{0}, invalid{3};
		const auto point = vec(.2, -.4, .15);
		const auto only = field.evaluate(point, left).value();
		if (!close(only.value, 2 * std::exp(-.5 * (1.2 * 1.2 + .16 + .15 * .15))) || field.evaluate(point, invalid) ||
		    field.evaluate(point, std::span<const std::size_t>{})->value != 0)
			return false;
		auto sample = field.evaluate(point).value();
		const double h = 1e-5;
		for (std::size_t i = 0; i < 3; i++)
		{
			auto e = point;
			e[i] += h;
			auto f = point;
			f[i] -= h;
			const double derivative = (field.evaluate(e)->value - field.evaluate(f)->value) / (2 * h);
			if (!close(derivative, sample.gradient[i], 2e-9))
				return false;
		}
		const auto normal = field_normal(sample).value();
		if (normal.orientation != NormalOrientation::outward ||
		    linalg::dot(normal.normal.coordinates(), sample.gradient) >= 0)
			return false;
		bool valid = true;
		const std::array<std::size_t, 2> both{1, 0};
		const auto count = field.sample_grid(
			vec(-1, 0, 0), identity, {3, 2, 2},
			[&](std::size_t i, auto p, auto value)
			{
				const auto expected =
					vec(static_cast<double>(i % 3) - 1, static_cast<double>(i / 3 % 2), static_cast<double>(i / 6));
				const auto q = p[1] * p[1] + p[2] * p[2];
				const auto reference =
					2 * (std::exp(-.5 * ((p[0] + 1) * (p[0] + 1) + q)) + std::exp(-.5 * ((p[0] - 1) * (p[0] - 1) + q)));
				valid = valid && value && linalg::length(expected - p) == 0 && close(value->value, reference) &&
				        close(value->value, field.evaluate(p)->value);
			},
			both);
		return valid && count == 12;
	}

	auto normals() -> bool
	{
		const Geometry<double, F> sphere{};
		if (shortest_axis_normal(sphere))
			return false;
		const Geometry<double, F> flat{{}, linalg::diagonal(vec(2, 1, .01))};
		const auto axial = shortest_axis_normal(flat).value();
		const auto chosen = shortest_axis_normal(flat, D{vec(0, 0, -1)}).value();
		if (axial.orientation != NormalOrientation::ambiguous_sign ||
		    chosen.orientation != NormalOrientation::reference || chosen.normal.coordinates()[2] != -1)
			return false;
		const std::array vertices{P{vec(1, -2, 3)}, P{vec(3, 0, 4)}, P{vec(4, 1, 1)}};
		const auto triangle = geometry::Simplex<2, double, F>::make(vertices).value();
		const N up{vec(0, 0, 1)}, down{vec(0, 0, -1)};
		const std::array normals{up, up, up};
		for (int i = 0; i <= 5; i++)
			for (int j = 0; j <= 5 - i; j++)
			{
				const std::array<double, 3> reference{1 - (i + j) / 5., i / 5., j / 5.};
				const P p{vec(1 + 2 * reference[1] + 3 * reference[2], -2 + 2 * reference[1] + 3 * reference[2],
				              3 + reference[1] - 2 * reference[2])};
				const auto actual = triangle.barycentric(p).value();
				const auto transferred = transfer_normal(triangle, p, normals);
				if (!transferred || !close(transferred->normal.coordinates()[2], 1))
					return false;
				for (std::size_t k = 0; k < 3; k++)
					if (!close(actual[k], reference[k]))
						return false;
#if defined(ALMOND_GS_COMPARE_LIBIGL)
				auto row = [](P q) -> Eigen::RowVector3d
				{
					const auto& a = q.coordinates();
					return {a[0], a[1], a[2]};
				};
				Eigen::RowVector3d weights;
				igl::barycentric_coordinates(row(p), row(vertices[0]), row(vertices[1]), row(vertices[2]), weights);
				for (std::size_t k = 0; k < 3; k++)
					if (!close(actual[k], weights[static_cast<Eigen::Index>(k)]))
						return false;
#endif
			}
		return !transfer_normal(std::array{up, down, up}, RGB{.5, .5, 0}) && !transfer_normal(normals, RGB{.5, .5, .5});
	}

	auto lighting() -> bool
	{
		using L = LightSample<double, F>;
		const RGB hue{.25, .5, .75}, white{1, 1, 1};
		const L center{P{}, hue, hue}, left{P{vec(-.1, 0, 0)}, hue, hue}, right{P{vec(.1, 0, 0)}, white, white};
		const std::array same{center, left};
		const std::array split{left, right};
		auto constant = bilateral(center, same, .25, .05, EmptyNeighbours::reject);
		auto filtered = bilateral(center, split, .25, .05, EmptyNeighbours::reject);
		if (!constant || *constant != hue || !filtered || !close((*filtered)[0], hue[0]) ||
		    bilateral(center, {}, .25, .05, EmptyNeighbours::reject) ||
		    bilateral(center, {}, .25, .05, EmptyNeighbours::preserve_center).value() != hue)
			return false;
		const std::array lights{L{left.position, {.5, .5, .5}, hue}, L{right.position, {1.5, 1.5, 1.5}, hue}};
		auto illumination = bilateral(center, lights, 1., 1., EmptyNeighbours::reject).value();
		if (illumination != white)
			return false;
		const auto estimated = estimate_albedo(hue, illumination, .01, DarkChannels::mask).value();
		const auto result = relight(estimated, illumination).value();
		if (result != hue)
			return false;
		const auto dark = estimate_albedo(hue, RGB{0, .005, 1}, .01, DarkChannels::mask).value();
		const auto regular = estimate_albedo(hue, RGB{0, .005, 1}, .01, DarkChannels::regularize).value();
		if (!dark.dark[0] || !dark.dark[1] || dark.dark[2] || dark.rgb[0] != 0 || regular.rgb[0] != 25 ||
		    !regular.dark[0])
			return false;
		SHCoefficients<double> source{};
		source[0].fill(std::sqrt(4 * std::numbers::pi));
		source[3][0] = -.5;
		source[15][0] = NAN;
		const auto output = relight_sh(estimated, source, 1).value();
		const auto value = evaluate_sh(output, 1, D{vec(0, 0, 1)}).value();
		return close(value[0], hue[0]) && close(value[1], hue[1]) && close(value[2], hue[2]) && output[3][0] == -.125 &&
		       output[15][0] == 0;
	}

	auto lod() -> bool
	{
		const Member first{kernel(-2), 1.5, .5, {1, 0, 0}}, second{kernel(2), 1.5, .5, {0, 0, 1}};
		const std::array sequence{first, second};
		const auto merged = merge_cluster<double, F>(sequence, ClusterWeight::mass).value();
		const auto covariance = merged.merged.kernel.covariance();
		if (!close(covariance(0, 0), 5) || !close(covariance(1, 1), 1) || merged.merged.mass != 3 ||
		    !close(merged.merged.alpha, .75) || !close(merged.thickness, std::log(4.)) ||
		    merged.merged.rgb != RGB{.5, 0, .5})
			return false;
		const std::array probes{P{vec(-2, 0, 0)}, P{}, P{vec(2, 0, 0)}};
		auto error = lod_error(merged, sequence, probes).value();
		const double norm = std::pow(2 * std::numbers::pi, -1.5);
		const double mid = 3 * norm * std::abs(std::exp(-2.) - 1 / std::sqrt(5.));
		const double edge = 1.5 * norm * std::abs(1 + std::exp(-8.) - 2 * std::exp(-.4) / std::sqrt(5.));
		if (!close(error.max_field_error, std::max(mid, edge)) ||
		    !close(error.rms_field_error, std::sqrt((mid * mid + 2 * edge * edge) / 3)))
			return false;
		const std::array same{first, first};
		const auto perfect = merge_cluster<double, F>(same, ClusterWeight::uniform).value();
		const auto baseline = lod_error(perfect, same, probes).value();
		if (!close(baseline.max_field_error, 0) || !(error.max_bhattacharyya > baseline.max_bhattacharyya) ||
		    !(error.max_hellinger > baseline.max_hellinger) || opacity_from_thickness(-1.) || optical_thickness(-1.) ||
		    opacity_from_thickness(*optical_thickness(1.)).value() != 1.)
			return false;
		auto pair = sequence;
		pair[0].alpha = 0;
		const auto weighted = merge_cluster<double, F>(pair, ClusterWeight::integrated_opacity).value();
		return weighted.merged.kernel.mean()[0] == 2 && weighted.merged.mass == 3 && weighted.merged.alpha == .5 &&
		       merge_cluster<double, F>(pair, ClusterWeight::opacity)->moment_weight == .5;
	}
} // namespace
auto gs_processing_tests() -> bool
{
#if defined(ALMOND_GS_COMPARE_LICHTFELD)
	if (!compare_lichtfeld())
		return false;
#endif
	return field_tests() && normals() && lighting() && lod();
}
