#include <format>

#include "almond/math/numeric.hpp"
#include "almond/math/tensor.hpp"
#include "suite.hpp"

namespace gpu_tests
{
	namespace
	{
		namespace num = almond::math::numeric;
		constexpr float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
		struct Row
		{
			unsigned op;
			float x, y, z, cpu;
			double reference;
			Rule rule = Rule::numeric;
		};
		auto data() -> std::vector<Row>
		{
			std::vector<Row> rows{{0, 2, 0, 0, num::negate(2.f), -2},
			                      {1, 1, 2, 0, num::add(1.f, 2.f), 3},
			                      {2, 2, 3, 0, num::subtract(2.f, 3.f), -1},
			                      {3, 2, 3, 0, num::multiply(2.f, 3.f), 6},
			                      {4, 6, 3, 0, num::divide(6.f, 3.f), 2},
			                      {5, 2, -3, 0, num::multiply(2.f, -3.f), -6},
			                      {6, -3, 0, 0, num::square(-3.f), 9},
			                      {7, 2, 0, 0, num::reciprocal(2.f), .5},
			                      {8, -2, 0, 0, num::abs(-2.f), 2},
			                      {9, -2, 0, 0, num::sign(-2.f), -1},
			                      {10, -1.25f, 0, 0, num::floor(-1.25f), -2},
			                      {11, -1.25f, 0, 0, num::ceil(-1.25f), -1},
			                      {12, -1.25f, 0, 0, num::trunc(-1.25f), -1},
			                      {15, -1.25f, 0, 0, num::fract(-1.25f), .75},
			                      {16, -3, 2, 0, num::mod(-3.f, 2.f), 1},
			                      {17, -3, 2, 0, num::fmod(-3.f, 2.f), -1},
			                      {19, 1 + 0x1p-13f, 1 - 0x1p-13f, -1, 0, 0, Rule::bits},
			                      {22, 3, 1, 2, num::clamp(3.f, 1.f, 2.f), 2},
			                      {23, -1, 0, 0, num::saturate(-1.f), 0},
			                      {24, nan, 1, 0, num::step(nan, 1.f), nan},
			                      {25, 0, 1, .5f, num::smoothstep(0.f, 1.f, .5f), .5},
			                      {26, 2, 4, 1.5f, num::lerp(2.f, 4.f, 1.5f), 5},
			                      {27, 10, 20, 25, num::inverse_lerp(10.f, 20.f, 25.f), 1.5},
			                      {35, 1, 0, 0, num::degrees(1.f), 180. / std::acos(-1.)},
			                      {36, 90, 0, 0, num::radians(90.f), std::acos(-1.) / 2},
			                      {37, 9, 0, 0, num::sqrt(9.f), 3},
			                      {38, -8, 0, 0, num::cbrt(-8.f), -2},
			                      {39, 1e30f, 1e30f, 0, num::hypot(1e30f, 1e30f), std::hypot(1e30, 1e30)},
			                      {40, -2, 3, 0, num::pow(-2.f, 3.f), -8},
			                      {41, -2, -3, 0, num::powi(-2.f, -3), -.125},
			                      {42, 1, 0, 0, num::exp(1.f), std::exp(1.)},
			                      {43, 4, 0, 0, num::exp2(4.f), 16},
			                      {45, 2, 0, 0, num::log(2.f), std::log(2.)},
			                      {46, 8, 0, 0, num::log2(8.f), 3},
			                      {47, 100, 0, 0, num::log10(100.f), 2},
			                      {23, 25, 0, 0, num::saturate(25.f), 1}};
			for (float x : {-2.5f, 2.5f, -.5f, 3.5f})
			{
				rows.push_back({13, x, 0, 0, num::round(x), std::round(x), Rule::bits});
				rows.push_back({14, x, 0, 0, num::round_even(x), std::nearbyint(x), Rule::bits});
			}
			for (float x : {-0.f, 0.f, nan, 1.f})
			{
				float y = x == 0 ? -x : std::isnan(x) ? 1.f : nan;
				auto rule = x == 0 ? Rule::bits : Rule::numeric;
				rows.push_back({20, x, y, 0, num::min(x, y), x == 0 ? -0. : nan, rule});
				rows.push_back({21, x, y, 0, num::max(x, y), x == 0 ? 0. : nan, rule});
			}
			for (float x : {-1.f, -.5f, .5f, 1.f})
			{
				double d = x;
				rows.push_back({31, x, 0, 0, num::asin(x), std::asin(d)});
				rows.push_back({32, x, 0, 0, num::acos(x), std::acos(d)});
				rows.push_back({33, x, 0, 0, num::atan(x), std::atan(d)});
				for (float y : {-1.f, 1.f})
					rows.push_back({34, x, y, 0, num::atan2(x, y), std::atan2(d, double(y))});
			}
			for (float x : {-1.57f, 0.f, .5f, 1.57f, 1.571f})
			{
				rows.push_back({28, x, 0, 0, num::sin(x), std::sin(double(x))});
				rows.push_back({29, x, 0, 0, num::cos(x), std::cos(double(x))});
				rows.push_back({30, x, 0, 0, num::tan(x), std::tan(double(x))});
			}
			for (float x : {-0x1p-25f, 0x1p-25f, 0x1p-10f, -.03f})
			{
				rows.push_back({44, x, 0, 0, num::expm1(x), std::expm1(double(x)), Rule::ulp});
				rows.push_back({48, x, 0, 0, num::log1p(x), std::log1p(double(x)), Rule::ulp});
			}
			for (float x : {0.f, -0.f, -1.f, inf, -inf, nan, std::numeric_limits<float>::denorm_min(),
			                std::bit_cast<float>(0x007fffffu)})
			{
				rows.push_back({49, x, 0, 0, num::rsqrt(x), 1. / std::sqrt(double(x))});
			}
			for (unsigned e = 1; e < 255; ++e)
				for (unsigned m : {0u, 0x234567u, 0x7fffffu})
				{
					float x = std::bit_cast<float>((e << 23) | m);
					rows.push_back({49, x, 0, 0, num::rsqrt(x), 1. / std::sqrt(double(x)), Rule::relative});
				}
			rows.push_back({20, std::bit_cast<float>(0x7fc0abcdU), std::bit_cast<float>(0x7fc12345U), 0, nan, nan});
			rows.push_back({21, std::bit_cast<float>(0x7fc0abcdU), std::bit_cast<float>(0x7fc12345U), 0, nan, nan});
			return rows;
		}
		void shapes(Suite& s, const Path& dir)
		{
			using Tensor = almond::math::Tensor<float, almond::math::Shape<2, 3, 4>>;
			Tensor a{};
			Words words;
			for (unsigned i = 0; i < 24; ++i)
			{
				float value = (i == 6 || i == 12) ? 0.f : 2.f;
				words.push_back(std::bit_cast<unsigned>(value));
				a.at({i / 12, (i / 4) % 3, i % 4}) = value;
			}
			auto failure = num::try_divide(a, a);
			require(!failure && failure.error().index == almond::math::Index<3>{0, 1, 2});
			const auto zero = [](float x)
			{
				return x == 0;
			};
			const auto flat = [](auto index)
			{
				return static_cast<unsigned>(index[0] * 12 + index[1] * 4 + index[2]);
			};
			const std::array<unsigned, 7> cpu{1 + static_cast<unsigned>(failure.error().error),
			                                  flat(failure.error().index),
			                                  flat(*num::first_of(a, zero)),
			                                  flat(*num::last_of(a, zero)),
			                                  static_cast<unsigned>(num::count_true(a, zero)),
			                                  flat(*num::argmin(a)),
			                                  flat(*num::argmax(a))};
			const std::array<float, 4> folded{num::sum(a), num::product(a), *num::min_component(a),
			                                  *num::max_component(a)};
			const auto squared = num::square(a);
			const auto out = s.run({dir / "shapes.spv"}, words, 48, 2);
			for (unsigned i = 0; i < 2; ++i)
			{
				const auto b = i * 24;
				const std::array<unsigned, 7> expected{12, 6, 6, 12, 2, 6, 0};
				for (unsigned j = 0; j < 7; ++j)
					s.check({"shape-mask", "2x3x4", Rule::category}, j, cpu[j], out[b + j], expected[j]);
				const std::array<float, 4> refs{44, 0, 0, 2};
				for (unsigned j = 0; j < 4; ++j)
					s.check({"reduction", "2x3x4"}, j, folded[j], std::bit_cast<float>(out[b + 7 + j]), refs[j]);
				require(out[b + 11] == 1 && out[b + 12] == 1 && out[b + 13] == UINT32_MAX && out[b + 14] == UINT32_MAX);
				for (unsigned j = 15; j < 20; ++j)
					s.check({"map", "ranks"}, j, squared.at({0, 0, 0}), std::bit_cast<float>(out[b + j]), 4);
			}
		}
	} // namespace
	void numeric_cases(Suite& s)
	{
		auto rows = data();
		const auto good = rows.size();
		rows.push_back({37, -1, 0, 0, 0, 2});
		rows.push_back({45, 0, 0, 0, 0, 2});
		rows.push_back({25, 1, 1, 0, 0, 2});
		rows.push_back({4, 6, 0, 0, 0, 12});
		rows.push_back({4, inf, 1, 0, 0, 1});
		rows.push_back({4, std::numeric_limits<float>::max(), .5f, 0, 0, 8});
		Words input;
		for (const auto& row : rows)
			input.insert(input.end(), {row.op, std::bit_cast<unsigned>(row.x), std::bit_cast<unsigned>(row.y),
			                           std::bit_cast<unsigned>(row.z)});
		for (auto kind : {"source", "ir"})
		{
			shapes(s, s.root / "precise-column" / kind);
			for (bool fast : {false, true})
			{
				const auto dir = s.root / (fast ? "fast-column" : "precise-column") / kind;
				auto out = s.run({dir / "numeric.spv"}, input, 14 * rows.size(), static_cast<unsigned>(rows.size()));
				double worst = 0;
				for (std::size_t i = 0; i < rows.size(); ++i)
				{
					auto [op, x, y, z, cpu, ref, rule] = rows[i];
					auto w = [&](unsigned j)
					{
						return out.at(i * 14 + j);
					};
					auto v = [&](unsigned j)
					{
						return std::bit_cast<float>(w(j));
					};
					const auto domain = std::format("{},{},{}", x, y, z);
					if (fast && (i >= good || op != 49 || !std::isnormal(x) || x < 0))
						continue;
					if (i >= good)
					{
						auto checked = op == 37 ? num::try_sqrt(x) :
						               op == 45 ? num::try_log(x) :
						               op == 25 ? num::try_smoothstep(x, y, z) :
						                          num::try_divide(x, y);
						require(!checked);
						s.check({"checked", domain, Rule::category}, i, 1 + static_cast<unsigned>(checked.error()),
						        w(1), ref);
						continue;
					}
					Case test{"numeric-" + std::to_string(op), domain, rule, rule == Rule::ulp ? 4. : 2e-6, 2e-5};
					if (rule == Rule::bits)
						s.check(test, i, std::bit_cast<unsigned>(cpu), w(0),
						        std::bit_cast<unsigned>(static_cast<float>(ref)));
					else if (!fast)
						s.check(test, i, cpu, v(0), ref);
					if (op == 49)
					{
						auto estimate = num::rsqrt(x, num::RsqrtPolicy::portable_estimate);
						if (std::isnormal(x) && x > 0)
							worst = std::max(worst, std::abs(v(3) / ref - 1.));
						s.check({"rsqrt-estimate", domain, Rule::relative, 0, .002}, i, estimate, v(3), ref);
						if (!fast && std::isfinite(ref) && ref != 0)
							s.check({"rsqrt", domain, Rule::relative}, i, cpu, v(2), ref);
					}
					if (fast)
						continue;
					const unsigned flags = unsigned(std::isnan(x)) | (unsigned(std::isinf(x)) << 1) |
					                       (unsigned(std::fpclassify(x) == FP_SUBNORMAL) << 2) |
					                       (unsigned(std::isfinite(x)) << 3);
					require(flags == w(7) && w(6) == std::bit_cast<unsigned>(i % 2 == 0 ? x : y),
					        "classification/select " + domain);
					if (op == 28 || op == 29)
						s.check({"sincos", domain}, i, cpu, v(op == 28 ? 8 : 9), ref);
					if (std::fpclassify(x) == FP_SUBNORMAL)
						std::cout << "fp32-observation\tinput-bits=" << std::bit_cast<unsigned>(x)
						          << "\tsubnormal-add-bits=" << w(13) << "\n";
					if (op == 19)
					{
						require(v(10) == 0.f && std::fma(x, y, z) == -0x1p-26f);
						std::cout << "fp32-observation\tseparate=" << v(10) << "\tmad=" << v(11)
						          << "\tstrict-fma=unavailable\n";
					}
					if (x == 25)
					{
						s.check({"remap", domain}, i, num::remap(10.f, 20.f, 0.f, 1.f, x), v(4), 1.5);
						s.check({"clamped", domain}, i, 1, v(5), 1);
						require(w(12) == 2);
					}
				}
				std::cout << "max-estimate-error\t" << worst << '\n';
			}
		}
	}
} // namespace gpu_tests
