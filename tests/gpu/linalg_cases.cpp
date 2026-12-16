#include "almond/math/linalg.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	void linalg_cases(Suite& s)
	{
		namespace la = almond::math::linalg;
		using R = la::UnitQuat<float>;
		const std::array<float, 6> values{
			1.f, 1e30f, 1e-30f, 0.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
		auto input = std::bit_cast<std::array<unsigned, 6>>(values);
		using namespace almond::math;
		la::LinearMap<VectorSpace<3>, VectorSpace<2>, float> a;
		la::Mat3<float> sigma{}, singular{}, small{};
		const std::array<float, 6> coefficients{1, 2, -1, -2, 0, 3};
		const std::array<float, 9> cov{4, 1, 0, 1, 3, 1, 0, 1, 2};
		for (unsigned j = 0; j < 6; ++j)
			a(j / 3, j % 3) = coefficients[j];
		for (unsigned j = 0; j < 9; ++j)
			sigma(j / 3, j % 3) = cov[j];
		singular(0, 0) = 1;
		small(0, 0) = small(1, 1) = small(2, 2) = 1e-6f;
		const auto mapped = la::transport_covariance(a, sigma);
		const auto lower = la::transport_covariance(a, singular);
		la::Mat2<float> shift{}, stretch{};
		shift(0, 0) = shift(1, 1) = shift(0, 1) = 1;
		stretch(0, 0) = 2;
		stretch(1, 1) = 1;
		const auto arg = la::make_vec(1.f, 1.f);
		const std::array<float, 8> computed{la::apply(la::compose(stretch, shift), arg)[0],
		                                    la::apply(la::compose(shift, stretch), arg)[0],
		                                    mapped(0, 0),
		                                    mapped(0, 1),
		                                    mapped(1, 0),
		                                    mapped(1, 1),
		                                    la::determinant(lower),
		                                    a(0, 1) * a(0, 1)};
		const auto solution = la::try_solve(small, la::make_vec(1e-6f, 2e-6f, 3e-6f));
		require(solution.has_value());
		double cpuResidual = 0;
		for (unsigned j = 0; j < 3; ++j)
			cpuResidual = std::max(cpuResidual, std::abs(solution->at({j}) * 1e-6 - (j + 1) * 1e-6));
		for (auto kind : {"source", "ir"})
		{
			auto out = s.run({s.root / "precise-column" / kind / "linalg.spv"}, input, 384, 6);
			for (unsigned i = 0; i < 6; ++i)
			{
				auto w = [&](unsigned j)
				{
					return out.at(i * 64 + j);
				};
				auto v = [&](unsigned j)
				{
					return std::bit_cast<float>(w(j));
				};
				auto test = [&](unsigned j, double expected)
				{
					s.check({"linalg", "analytic"}, 64 * i + j, expected, v(j), expected);
				};
				float x = values[i];
				auto unit = la::try_normalize(la::make_vec(3 * x, 4 * x, 0.f));
				require(unit.has_value() == (i < 3) && w(0) == (i < 3 ? 0u : i == 3 ? 3u : 1u));
				if (unit)
				{
					for (unsigned j = 0; j < 3; ++j)
						s.check({"normalize", "3x,4x,0"}, i * 3 + j, unit->at({j}), v(j + 1),
						        j == 0 ? .6 :
						        j == 1 ? .8 :
						                 0.);
					s.check({"length", "3x,4x", Rule::relative}, i, la::length(la::make_vec(3 * x, 4 * x)), v(4),
					        5. * x);
				}
				constexpr std::array<double, 8> expected{4, 3, 18, -12, -12, 34, 0, 4};
				for (unsigned j = 0; j < 8; ++j)
					s.check({"composition-covariance", "maps"}, j, computed[j], v(5 + j), expected[j]);
				require(w(13) == (i == 2 ? 7u :
				                  i == 3 ? 2u :
				                           0u) &&
				            w(14) == (i < 3  ? 0u :
				                      i == 3 ? 5u :
				                               1u) &&
				            w(15) == 5u,
				        "inverse status " + std::to_string(i));
				double residual = 0;
				for (unsigned j = 0; j < 3; ++j)
					residual = std::max(residual, std::abs(v(16 + j) * 1e-6 - (j + 1) * 1e-6));
				s.check({"solve3", "small", Rule::residual, 5e-5}, i, cpuResidual / 6e-6, residual / 6e-6, 0);
				require(w(19) == 0 && w(22) == 0);
				test(20, -6);
				test(23, 3);
				s.check({"inverse4", "left+right", Rule::residual, 5e-5}, i, 0, v(21), 0);
				auto end = *R::from_quat({0, 0, 0, i % 2 == 0 ? 1.f : -1.f});
				auto xaxis = la::make_vec(1.f, 0.f, 0.f);
				for (unsigned j : {24u, 27u})
				{
					const auto mid = j == 24 ? la::slerp(R::identity(), end, .5f) : la::nlerp(R::identity(), end, .5f);
					const auto moved = la::rotate(*mid, xaxis);
					const Direction target{0, 1, 0}, observed{v(j), v(j + 1), v(j + 2)};
					s.check({"arc", "identity,+/-Z", Rule::angle, .0002}, i,
					        angle({moved[0], moved[1], moved[2]}, target), angle(observed, target), 0);
					s.check({"arc-length", "identity,+/-Z"}, i, la::length(moved),
					        std::hypot(observed[0], observed[1], observed[2]), 1.);
				}
				constexpr std::array<double, 12> rotations{0, 0, 1, 0, 1, 0, 1, 0, 0, -1, 0, 0};
				for (unsigned j = 0; j < 12; ++j)
					test(30 + j, rotations[j]);
				require(w(42) == 14 && w(43) == 3 && w(44) == 2);
				test(45, -1);
				test(46, 0);
				test(47, 0);
				test(48, 1);
				test(49, 50);
				test(50, 122);
				test(51, 2);
				test(52, -2);
				s.check({"det3", "small", Rule::relative}, i, la::determinant(small), v(53), 1e-18);
			}
		}
	}
} // namespace gpu_tests
