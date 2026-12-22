#include "almond/math/gs/appearance.hpp"
#include "almond/math/gs/composition.hpp"
#include "almond/math/gs/depth.hpp"

namespace
{
	using namespace almond::math;
	using namespace almond::math::gs;
	using namespace almond::math::geometry;
	using F = frame::View;
	using D = Direction<double, F>;
	using RGB = std::array<double, 3>;
	using M = Geometry<double, F>::Factor;
	using SH = SHCoefficients<double>;
	constexpr RGB red{1, 0, 0}, blue{0, 0, 1};
	constexpr double dc = .28209479177387814347, first = .48860251190291992159;
	auto vec(double x, double y, double z)
	{
		return linalg::make_vec<double, F>(x, y, z);
	}
	auto close(double x, double y)
	{
		return std::abs(x - y) < 2e-12;
	}
	const D x{vec(1, 0, 0)}, y{vec(0, 1, 0)}, z{vec(0, 0, 1)};
	auto colors() -> bool
	{
		SH coeff{};
		coeff[0] = {-1. / dc, .5 / dc, 1.5 / dc};
		const auto raw = evaluate_sh(coeff, 0, z).value();
		const auto graph = evaluate_sh(coeff, 0, z, Transfer::graphdeco).value();
		const auto light = evaluate_sh(coeff, 0, z, Transfer::lichtfeld).value();
		const auto sigmoid = evaluate_sh(coeff, 0, z, Transfer::sigmoid_6dgs).value();
		if (!close(raw[0], -1) || graph != light || graph[0] != 0 || !close(graph[1], 1) || !close(graph[2], 2) ||
		    !close(sigmoid[0], 1 / (1 + std::exp(1.))) || color_response(raw, Transfer::saturate)->at(2) != 1)
			return false;
		const auto normal = Normal<double, F>{vec(0, 0, -1)};
		if (surface_color(red, blue, normal, z).value() != red ||
		    surface_color(red, blue, normal, z, ViewSign::anchor_to_camera).value() != blue)
			return false;
		const auto srgb = color_response(RGB{.5, 0, 1}, Transfer::linear, graphics::ColorEncoding::srgb);
		if (!srgb || !close((*srgb)[0], std::pow((.5 + .055) / 1.055, 2.4)))
			return false;
		coeff = {};
		coeff[1] = {1, 0, 0};
		coeff[2] = {0, 1, 0};
		coeff[3] = {0, 0, 1};
		if (!close(evaluate_sh(coeff, 1, x)->at(2), -first) || !close(evaluate_sh(coeff, 1, y)->at(0), -first) ||
		    !close(evaluate_sh(coeff, 1, z)->at(1), first) ||
		    !close(evaluate_sh(coeff, 1, z, Transfer::linear, {}, ViewSign::anchor_to_camera)->at(1), -first))
			return false;
		for (D d : {x, y, z, D{vec(0, 0, -1)}})
		{
			std::array<double, 16> expected{};
			if (!sh::basis(3, d, expected))
				return false;
			for (std::size_t i = 0; i < 16; ++i)
			{
				SH fixture{};
				fixture[i] = red;
				if (!close(evaluate_sh(fixture, 3, d)->at(0), expected[i]))
					return false;
			}
		}
		std::array<float, 48> source{};
		source[0] = 1;
		source[12] = NAN;
		const HarmonicRow<float> row{*StridedSpan<float>::make(std::span{source}, 48), 3, 1, HarmonicOrder::mode_rgb};
		return close(evaluate_sh(row, z)->at(0), dc) && !evaluate_sh(coeff, 4, z) && !evaluate_sh(coeff, 1, D{});
	}

	auto rotation() -> M
	{
		M r{};
		r(0, 1) = -1;
		r(1, 0) = 1;
		r(2, 2) = 1;
		return r;
	}

	auto transport() -> bool
	{
		const auto r = rotation();
		const auto frame = appearance_frame(r, AppearanceTransport::rotation).value();
		const auto identity = linalg::compose(r, linalg::transpose(r));
		const auto canonical = linalg::identity<VectorSpace<3, F>, double>();
		if (linalg::frobenius_norm(identity - canonical) > 1e-12)
			return false;
		SH spot{};
		spot[3] = {-1, 0, 0};
		const auto baked = bake_sh(spot, 1, frame).value();
		if (!close(evaluate_sh(baked, 1, y)->at(0), first) || !close(evaluate_sh(baked, 1, x)->at(0), 0))
			return false;
		auto shear = canonical;
		shear(0, 1) = 1;
		const auto lf = appearance_frame(shear, AppearanceTransport::lichtfeld).value();
		SH solid{};
		solid[6] = red;
		solid[4] = blue;
		solid[15][0] = NAN;
		constexpr double y20 = -.31539156525252000603;
		const auto response = evaluate_sh(solid, 2, x, Transfer::linear, lf).value();
		const auto mixed = bake_sh(solid, 2, lf).value();
		if (!close(response[0], 1.5 * y20) || !close(mixed[0][2], 1.0925484305920790705 / (3 * std::sqrt(2.) * dc)) ||
		    !close(evaluate_sh(mixed, 2, x)->at(0), response[0]) || bake_sh(solid, 3, lf))
			return false;
		for (unsigned index = 0; index < 37; index++)
		{
			const unsigned degree = index % 4;
			SH row{};
			for (unsigned i = 0; i < 16; i++)
				for (unsigned c = 0; c < 3; c++)
					row[i][c] = i < (degree + 1) * (degree + 1) ? std::sin((index + 1) * (i + 1) * (c + 1) * .7) : NAN;
			for (const auto& transform : {lf, frame})
			{
				const auto rotated = bake_sh(row, degree, transform).value();
				for (unsigned j = 0; j < 101; ++j)
				{
					const double h = 1 - 2. * j / 100;
					const double radius = std::sqrt(1 - h * h), phi = 2.399963229728653 * j;
					const D d{vec(radius * std::cos(phi), radius * std::sin(phi), h)};
					const auto a = evaluate_sh(rotated, degree, d).value();
					const auto b = evaluate_sh(row, degree, d, Transfer::linear, transform).value();
					const auto u = linalg::apply(linalg::transpose(transform.axes), d.coordinates());
					const auto basis = sh::low_basis(D{u}).value();
					RGB reference{};
					for (std::size_t i = 0; i < (degree + 1) * (degree + 1); ++i)
					{
						const double scale = std::pow(linalg::length(u), std::floor(std::sqrt(double(i))));
						for (int c = 0; c < 3; c++)
							reference[c] += basis[i] * scale * row[i][c];
					}
					for (int c = 0; c < 3; c++)
						if (!close(a[c], reference[c]) || !close(a[c], b[c]))
							return false;
				}
			}
		}
		return true;
	}

	auto polar() -> bool
	{
		const M scale = linalg::diagonal(vec(3, 2, 1));
		const M input = linalg::compose(rotation(), scale);
		const auto missing = appearance_frame(input, AppearanceTransport::polar);
		if (missing || missing.error() != NumericError::unavailable)
			return false;
		// Analytic SVD of R diag(3,2,±1). The provider only accepts this fixture.
		linalg::SpectralProvider<double> provider{
			[](std::size_t rows, std::size_t cols, std::span<const double> m, std::span<double> u,
			   std::span<double> values, std::span<double> v) -> std::expected<void, NumericError>
			{
				if (rows != 3 || cols != 3 || m[1] != 3 || m[3] != -2 || std::abs(m[8]) != 1)
					return std::unexpected(NumericError::invalid_argument);
				for (std::size_t i = 0; i < 3; i++)
				{
					values[i] = 3. - i;
					for (std::size_t j = 0; j < 3; j++)
					{
						u[i * 3 + j] = m[i * 3 + j] / values[i];
						v[i * 3 + j] = i == j ? 1 : 0;
					}
				}
				return {};
			}};
		auto reflect = input;
		reflect(2, 2) = -1;
		const auto proper = appearance_frame(input, AppearanceTransport::polar, Reflection::reject, provider);
		const auto fixed =
			appearance_frame(reflect, AppearanceTransport::polar, Reflection::nearest_rotation, provider);
		const auto mirror = appearance_frame(reflect, AppearanceTransport::polar, Reflection::preserve, provider);
		return proper && fixed && mirror && linalg::frobenius_norm(proper->axes - rotation()) == 0 &&
		       linalg::determinant(mirror->axes) == -1 && linalg::determinant(fixed->axes) == 1 &&
		       !appearance_frame(reflect, AppearanceTransport::polar, Reflection::reject, provider);
	}

	auto compact() -> bool
	{
		SH source{};
		source[0] = {1, 1, 1};
		source[3] = {.25, 0, -.25};
		const auto packed = compact_sh1(source);
		const auto ref = evaluate_sh(source, 1, x).value();
		const auto actual = evaluate_compact(packed, x).value();
		if (!close(std::abs(ref[0] - actual[0]), first * .25) || !close(ref[1], actual[1]) ||
		    !close(std::abs(ref[2] - actual[2]), first * .25))
			return false;
		source[3] = {.25, .25, .25};
		return close(evaluate_sh(source, 1, x)->at(0), evaluate_compact(compact_sh1(source), x)->at(0));
	}

	auto composition() -> bool
	{
		Composition<double> a{}, b{}, c{}, empty{};
		if (empty.expected_depth() || empty.median_depth || !accumulate(a, red, .5, 2.) || !accumulate(b, blue, .5, 8.))
			return false;
		c = a;
		if (!accumulate(c, blue, .5, 8.))
			return false;
		const auto combined = combine_segments(a, b);
		if (c.color != RGB{.5, 0, .25} || c.transmittance != .25 || combined.color != c.color ||
		    combined.transmittance != c.transmittance || combined.median_depth != 2. ||
		    combined.expected_depth() != 4. || combine_segments(b, a).color == combined.color)
			return false;
		if (!accumulate(c, red, 0., 0.) || c.color != combined.color || !accumulate(c, blue, 1., 9.) ||
		    c.transmittance != 0 || accumulate(c, red, 1., 9.).value())
			return false;
		Composition<double> front{}, back{};
		if (!accumulate(front, red, .25, 8.) || front.accumulated_depth != 2 || front.expected_depth() != 8 ||
		    front.median_depth)
			return false;
		if (!accumulate(back, blue, .4, 9.) || !accumulate(back, blue, .5, 10.) || back.median_depth != 10.)
			return false;
		const std::array layers{DepthLayer<double>{.4, 9}, DepthLayer<double>{.5, 10}};
		const auto replay = combine_segments(front, back, layers);
		if (!combine_segments(front, back).needs_median_replay || replay.median_depth != 9 ||
		    replay.needs_median_replay)
			return false;
		if (accumulate(empty, red, 1.5, 1.) || accumulate(empty, red, .01, 1., {.1, .9, 0}).value() ||
		    !accumulate(empty, red, 1., 1., {.1, .9, 0}) || !close(empty.transmittance, .1))
			return false;
		constexpr ClipConvention fwd{Handedness::left, DepthRange::negative_one_to_one, DepthOrder::forward};
		constexpr ClipConvention rev{Handedness::left, DepthRange::negative_one_to_one, DepthOrder::reverse};
		constexpr Frustum<double> bounds{-1, 1, -1, 1, 1, 9};
		const Point<double, F> point{vec(3, 4, 8)};
		const auto near_z = sample_depth(perspective<fwd>(bounds).value(), point, 2.).value();
		const auto far_z = sample_depth(perspective<rev>(bounds).value(), point, 2.).value();
		return near_z.camera_z == 8 && near_z.ray_parameter == 2 &&
		       near_z.sort_key(SortMetric::squared_distance) == 89 && far_z.camera_z == near_z.camera_z &&
		       far_z.radius_squared == near_z.radius_squared && close(far_z.ndc, -near_z.ndc) &&
		       close(near_z.viewport + far_z.viewport, 1) && near_z.viewport > far_z.viewport;
	}
} // namespace
auto gs_appearance_tests() -> bool
{
	return colors() && transport() && polar() && compact() && composition();
}
