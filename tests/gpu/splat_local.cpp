#include <numbers>

#include "almond/math/gpu/gaussian_splatting.hpp"
#include "suite.hpp"

namespace gpu_tests
{
	namespace
	{
		namespace gpu = almond::math::gpu;
		namespace gs = gpu::gs;

		void layout_probe(Suite& suite, const std::string& kind, gpu::Major order)
		{
			using enum gs::Record;
			constexpr auto storage = gpu::Layout::std430;
			auto layout = gpu::record(
				storage, {gs::field(disc), gs::field(motion), gs::field(appearance), gs::field(gradient),
				          gs::field(factor4, order), gs::field(conditional, order), gs::field(projected),
				          gs::field(identity), gs::field(covariance3), gs::field(covariance3), gs::field(covariance2),
				          gs::field(covariance2), gpu::Format{storage, 2}.field(gpu::Scalar::uint)});
			const auto schema = gs::Schema{1, gs::Axes::xyz_time_direction, order};
			require(gs::validate(covariance3, schema, order, 24).has_value() &&
			            gs::validate(covariance2, schema, order, 12).has_value() &&
			            !gs::validate(covariance2, schema, order, 16) && !gs::validate(covariance3, {2}, order, 24) &&
			            !gs::validate(covariance3, {1, gs::Axes::direction_time_xyz}, order, 24),
			        "GS schema");
			constexpr unsigned stride = 164;
			require(layout.size == stride * 4, "GS layout size");
			Words input(2 * stride);
			for (unsigned k = 0; k < input.size(); ++k)
				input[k] = std::bit_cast<unsigned>(float(k + 1));
			const unsigned key = 140;
			for (unsigned j = 0; j < 2; ++j)
			{
				const auto a = stride * j;
				input[a + key] = j + 1;
				input[a + key + 1] = 500 + j;
				input[a + key + 2] = 9;
				input[a + key + 3] = 1;
			}
			const std::string profile = order == gpu::Major::column ? "precise-column" : "precise-row";
			auto actual = suite.run({suite.root / profile / kind / "splat_layout.spv", 64, layout, layout}, input,
			                        input.size(), 2);
			const auto matrix = gpu::Format{storage, 4, 4, order};
			for (unsigned j = 0; j < 2; ++j)
			{
				const auto a = stride * j;
				input[a + 162] = input[a + 100 + matrix.address(1, 3) / 4];
				input[a + 163] = input[a + 84 + matrix.address(2, 0) / 4];
				input[a + key + 3] = 1 - j;
			}
			for (unsigned k = 0; k < input.size(); ++k)
				suite.check({"splat-layout", kind + "/" + profile, Rule::bits}, k, input[k], actual[k], input[k]);
		}

		// Generate a joint SPD block from a known triangular square root. Screen
		// answers below are computed in FP64 from the rounded transport values.
		constexpr unsigned count = 25, inputs = 96, channels = 88;
		auto fixture(unsigned index) -> std::array<unsigned, inputs>
		{
			const unsigned profile = index % 5, model = index / 5;
			const bool time = model == 2 || model == 4, angular = model >= 3;
			const float t = time ? .5f : 0.f, d = angular ? .25f : 0.f, r = model == 4 ? .5f : 0.f;
			const float clock = .25f * (float(profile) - 2);
			std::array<float, inputs> x{};
			x[0] = .5f + .125f * float(index);
			x[1] = -.25f;
			x[2] = 4;
			x[3] = clock * 2;
			x[4] = time ? clock : 0.f;
			x[5] = angular ? .6f : 0.f;
			x[6] = angular ? .8f : 0.f;
			x[7] = angular ? -.25f : 0.f;
			x[8] = .5f * std::log(1 + t * t + d * d);
			x[9] = x[10] = .5f * std::log(1 + d * d);
			x[11] = -.25f;
			x[13] = 1; // half turn about X, wxyz
			x[16] = .75f;
			x[17] = .25f;
			x[18] = clock;
			x[20] = 2 * t;
			x[21] = r * t + d;
			x[26] = 1.5f * d;
			x[31] = 2 * d; // D L^T
			x[32] = std::sqrt(1 + r * r);
			x[33] = 1.5f;
			x[34] = 2;
			x[36] = 4;
			x[37] = x[40] = 2 * r;
			x[41] = 1 + r * r;
			x[46] = 2.25f;
			x[51] = 4;
			x[52] = .125f;
			x[53] = -.0625f;
			x[56] = t;
			x[57] = x[62] = x[67] = d;
			x[68] = std::exp(2 * x[8]) - (t * t + d * d);
			x[69] = x[70] = std::exp(2 * x[9]) - d * d;
			x[72] = 2;
			x[76] = r;
			x[77] = 1;
			x[82] = 1.5f;
			x[87] = 2;
			x[92] = -.125f;
			x[93] = .25f;
			x[94] = .5f;
			auto words = std::bit_cast<std::array<unsigned, inputs>>(x);
			words[88] = profile;
			words[89] = 1000 + index;
			words[95] = 7;          // AGR generation of the prepared CPU block
			words[90] = 0x38003c00; // 1, .5
			words[91] = 0xb4003400; // .25, -.25
			return words;
		}

		auto reference(const std::array<unsigned, inputs>& raw) -> std::array<double, channels>
		{
			const auto f = std::bit_cast<std::array<float, inputs>>(raw);
			std::array<double, inputs> a{};
			std::copy(f.begin(), f.end(), a.begin());
			// Solve the correlated 2x2 subproblem directly. No calls to shader helpers.
			const double det = a[36] * a[41] - a[37] * a[40];
			const double it = (a[41] * a[4] - a[37] * a[5]) / det, id = (a[36] * a[5] - a[40] * a[4]) / det;
			const double x = a[0] + a[52] + a[20] * it + a[21] * id;
			const double y = a[1] + a[53] + a[26] * a[6] / a[46], z = a[2] + a[31] * a[7] / a[51];
			const double rem = a[6] * a[6] / a[46] + a[7] * a[7] / a[51];
			const double qt = a[4] * a[4] / a[36], qd = a[5] * a[5] / a[41] + rem, joint = a[4] * it + a[5] * id + rem;
			const double logs[] = {0, -.5 * joint, -.5 * a[16] * qt, -a[17] * qd, -.5 * (a[16] * qt + a[17] * qd)};
			const double log = logs[raw[88]], base = 1 / (1 + std::exp(-a[3])), alpha = base * std::exp(log);
			const double xx =
				std::exp(2 * a[8]) - (a[20] * a[20] * a[41] - 2 * a[20] * a[21] * a[37] + a[21] * a[21] * a[36]) / det;
			const double yy = std::exp(2 * a[9]) - a[26] * a[26] / a[46],
						 zz = std::exp(2 * a[10]) - a[31] * a[31] / a[51];
			const double u = 64 * (xx + zz * x * x / (z * z)) / (z * z), v = 48 * zz * x * y / std::pow(z, 4),
						 w = 36 * (yy + zz * y * y / (z * z)) / (z * z);
			const double e = u + .25, g = w + .25, detF = e * g - v * v;
			const double compensation = std::sqrt((u * w - v * v) / detF);
			auto weight = [](double a0, double a1, double a2)
			{
				return std::exp(-.5 * (a2 * .25 + .25 * a1 + a0 * .0625) / (a0 * a2 - a1 * a1));
			};
			const double value = weight(e, v, g), r = std::sqrt(2 * std::log(1000 * alpha * compensation));
			const double ray = (x / 8 + z) / (1 + 1. / 64), rx = x - ray / 8, rz = z - ray;
			const double rayWeight = std::exp(-.5 * (rx * rx + y * y + rz * rz));
			const double dz = (z - .25 * x + .125 * y) / (1 - .03125), du = dz * .125 - x + y * .5;
			const double disk = std::exp(-.5 * (du * du + y * y));
			// For a diagonal set of sigma offsets, exploit opposite pairs.
			const double mx = 8 * x / z, my = 6 * y / z;
			const double shiftX = (8 * x / (z + .5) + 8 * x / (z - .5)) * .5 - mx;
			const double shiftY = (6 * y / (z + .5) + 6 * y / (z - .5)) * .5 - my;
			const double sx = 8 * x / (z + .5) - mx, sy = 6 * y / (z + .5) - my;
			const double tx = 8 * x / (z - .5) - mx, ty = 6 * y / (z - .5) - my;
			const double uu = 16 / (z * z) + .5 * (sx * sx + tx * tx) + 1.75 * shiftX * shiftX;
			const double vv = .5 * (sx * sy + tx * ty) + 1.75 * shiftX * shiftY;
			const double ww = 9 / (z * z) + .5 * (sy * sy + ty * ty) + 1.75 * shiftY * shiftY;
			const double clock = a[18], phase = std::numbers::pi * clock;
			const double color = .2820947917738781 * (1 + .5 * std::cos(phase) + .25 * std::sin(phase)) +
			                     .4886025119029199 * .25 + .63078313050504 * .125 + .74635266518023 * .25;
			const double front = alpha * value, back = .7 * (1 - front), depth = front * z + back * (z + 1);
			const double window = clock * std::exp(-a[11]), tau = .5 + .25 * window;
			auto pixel = [&](double c0, double c1, double c2)
			{
				return weight(c0 + .25, c1, c2 + .25) *
				       std::sqrt((c0 * c2 - c1 * c1) / ((c0 + .25) * (c2 + .25) - c1 * c1));
			};
			constexpr double h = 1e-5;
			const double gx = (pixel(u + h, v, w) - pixel(u - h, v, w)) / (2 * h),
						 gy = (pixel(u, v + h, w) - pixel(u, v - h, w)) / (2 * h),
						 gz = (pixel(u, v, w + h) - pixel(u, v, w - h)) / (2 * h);
			constexpr double jac = 1 / (1 - .03125);
			return {double(raw[89]),
			        double(raw[88]),
			        0,
			        0,
			        x,
			        y,
			        z,
			        alpha,
			        x,
			        y,
			        z,
			        joint,
			        x,
			        y,
			        z,
			        joint,
			        qt,
			        qd,
			        joint,
			        base,
			        xx,
			        0,
			        0,
			        yy,
			        0,
			        zz,
			        xx + .25 * yy,
			        yy,
			        u,
			        v,
			        w,
			        value,
			        g / detF,
			        -v / detF,
			        e / detF,
			        compensation,
			        r * std::sqrt(e),
			        r * std::sqrt(g),
			        ray,
			        rayWeight,
			        du,
			        -y,
			        dz,
			        disk,
			        mx + shiftX,
			        my + shiftY,
			        uu,
			        vv,
			        ww,
			        color,
			        depth,
			        depth / (front + back),
			        front * color + .25 * back,
			        front,
			        .5 * front + back,
			        .3 * (1 - front),
			        x * std::cos(clock) - y * std::sin(clock),
			        x * std::sin(clock) + y * std::cos(clock),
			        z + 2 * clock,
			        std::exp(-.5 * window * window),
			        -2,
			        1,
			        -4,
			        3,
			        gx,
			        gy,
			        gz,
			        .125 * gx + .5 * gy - .25 * gz,
			        -.25 * jac,
			        .125 * jac,
			        jac,
			        (-.03125 + .0625 - .25) * jac,
			        std::exp(a[92]),
			        2 * std::exp(a[93]),
			        3 * std::exp(a[94]),
			        front >= .5 ? z : z + 1,
			        (1 - tau) * (1 - tau),
			        2 * tau * (1 - tau),
			        tau * tau,
			        alpha * disk * color,
			        u,
			        v,
			        w,
			        alpha * value * color,
			        std::exp(-.5 * qt),
			        std::exp(-.5 * qd),
			        log,
			        qd};
		}
	} // namespace

	void splat_chain(Suite&, const std::string&);
	void splat_diff(Suite&, const std::string&);
	void splat_cases(Suite& suite)
	{
		for (const std::string kind : {"source", "ir"})
		{
			layout_probe(suite, kind, gpu::Major::column);
			layout_probe(suite, kind, gpu::Major::row);
			splat_diff(suite, kind);
			Words data;
			for (unsigned j = 0; j < count; ++j)
			{
				auto src = fixture(j);
				data.insert(data.end(), src.begin(), src.end());
			}
			for (const std::string variant : {"precise-column", "fast-column"})
			{
				const std::string domain = kind + "/" + variant;
				auto output =
					suite.run({suite.root / variant / kind / "splat_local.spv"}, data, count * channels, count);
				for (unsigned j = 0; j < count; ++j)
				{
					const auto expected = reference(fixture(j));
					for (unsigned c = 0; c < channels; ++c)
					{
						unsigned word = output[channels * j + c];
						auto number = c < 4 ? double(word) : double(std::bit_cast<float>(word));
						suite.check({"splat-local-" + std::to_string(c), domain, c < 4 ? Rule::bits : Rule::numeric,
						             5e-6, 3e-5},
						            j, float(expected[c]), number, expected[c]);
					}
					for (auto offset : {64u, 68u})
					{
						auto x = [&](unsigned k)
						{
							return std::bit_cast<float>(output[channels * j + offset + k]);
						};
						require(std::abs(x(0) * .125 + x(1) * .5 - x(2) * .25 - x(3)) < 1e-5, "splat AD pairing");
					}
				}
			}
			splat_chain(suite, kind);
		}
	}
} // namespace gpu_tests
