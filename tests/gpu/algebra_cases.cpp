#include <bit>
#include <cmath>

#include "algebra_data.hpp"
#include "almond/math/geometry/pose_camera.hpp"
#include "almond/math/geometry/skinning.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	namespace algebra
	{
		constexpr unsigned width = 160;
		using Reference = std::array<double, width>;

		auto sample(unsigned i) -> Sample
		{
			Sample s{};
			float sign = i % 4 == 1 || i % 4 == 2 ? -1.f : 1.f;
			s.spins[0] = {{0, sign, 0, 0}, {0, 0, i % 4 == 2 ? 1.f : sign, 0}};
			s.spins[1] = {{0.8f, 0.6f, 0, 0}, {0.6f, 0.8f, 0, 0}};
			s.bones[0] = {{sign, 0, 0, 0}, {0, sign, 2 * sign, 3 * sign}};
			s.point = {1, -1, 3, 2};
			s.pose = {{0.70710677f, 0, 0, 0.70710677f}, {1, -2, 1, 0}};
			s.area = {{1, 2, -3, 0}};
			s.jac.side_rows_columns_stride = {i % 2, 2, 6, 6};
			for (unsigned k = 0; k < 12; ++k)
				s.jac.rows[k] = static_cast<float>(k < 6 ? k : k + 4);
			s.tensor.strides_capacity = (i % 2) ? Uint4{1, 3, 9, 36} : Uint4{16, 5, 1, 36};
			s.tensor.values.fill(-99);
			auto t = s.tensor.view().value();
			for (unsigned a = 0; a < 2; ++a)
				for (unsigned j = 0; j < 3; ++j)
					for (unsigned k = 0; k < 4; ++k)
						t.at({a, j, k}) = float(100 * a + 10 * j + k);
			if (i % 13 == 12)
				s.tensor.strides_capacity[3] = 16;

			if (i % 9 == 8)
				s.point[2] = -2;
			s.indices = {0, 1, 2, 3};
			s.weights = {1, 1, 0, 0};
			s.bones[1] = {{0, 0, 0, 1}, {0, 1, 0, 0}};
			s.bones[2] = s.bones[3] = s.bones[0];
			switch (i % 16)
			{
				case 1:
				case 2:
					for (auto& x : s.bones[1].real)
						x = -x;
					for (auto& x : s.bones[1].dual)
						x = -x;
					break;
				case 3:
				case 4:
				case 5:
					s.bones[0] = {{0.5f, 0.5f, 0.5f, 0.5f}, {}};
					s.bones[1] = {{0.5f, -0.5f, -0.5f, 0.5f}, {}};
					if (i % 16 != 3)
						s.bones[1].real[3] = std::nextafter(0.5f, i % 16 == 4 ? 0.f : 1.f);
					break;
				case 6:
					s.indices[3] = 4;
					break;
				case 7:
					s.weights = {};
					break;
				case 8:
					s.weights[0] = -1;
					break;
				case 9:
					s.weights[3] = std::numeric_limits<float>::infinity();
					break;
				case 10:
					s.bones[3].real[0] = 2;
					break;
				case 11:
					s.bones[3].dual[0] = 1;
					break;
				case 12:
					s.weights = {0, 2, 2, 1};
					break;
				case 13:
					s.weights = {1, 2, 3, 4};
					break;
				case 14:
					s.weights[0] = std::numeric_limits<float>::quiet_NaN();
					break;
				default:
					break;
			}
			return s;
		}
		namespace linalg = almond::math::linalg;
		using Q = linalg::Quat<double>;
		using V = linalg::Vec3<double>;
		auto quat(const Float4& v) -> Q
		{
			return Q{v[0], v[1], v[2], v[3]};
		}
		auto vec(const Float4& v) -> V
		{
			return linalg::make_vec(double(v[0]), double(v[1]), double(v[2]));
		}
		auto act(Q q, const V& v) -> V
		{
			return (q * Q{0, v[0], v[1], v[2]} * linalg::conjugate(q)).imaginary();
		}

		auto skin_status(const Sample& s) -> unsigned
		{
			for (auto i : s.indices)
				if (i >= s.bones.size())
					return 8;
			for (auto weight : s.weights)
				if (!std::isfinite(weight))
					return 1;
			if (std::ranges::min(s.weights) < 0)
				return 2;
			if (std::ranges::max(s.weights) == 0)
				return 9;
			for (auto i : s.indices)
			{
				auto q = quat(s.bones[i].real), d = quat(s.bones[i].dual);
				if (std::abs(linalg::norm(q) - 1.) > 7.63e-6)
					return 14;
				if (std::abs(linalg::dot(q.coefficients(), d.coefficients())) > 7.63e-6)
					return 2;
			}
			return 0;
		}
		auto reference(const Sample& s, unsigned index) -> Reference
		{
			Reference y{};
			auto copy = [&](unsigned offset, const auto& values)
			{
				std::ranges::copy(values, y.begin() + offset);
			};
			copy(0, s.spins[0].left);
			copy(4, s.spins[0].right);
			copy(8, s.bones[0].real);
			copy(12, s.bones[0].dual);
			copy(16, s.area.xy_xz_yz);
			copy(20, s.jac.side_rows_columns_stride);
			copy(24, s.jac.rows);
			copy(36, s.pose.wxyz);
			copy(40, s.pose.translation);
			auto [u, v, w, n] = s.tensor.strides_capacity;
			y[44] = u + 2 * v + 3 * w;
			y[45] = n <= y[44] ? 8 : 0;
			y[46] = s.tensor.values[35];
			y[47] = s.tensor.values[0];
			if (y[45] == 0)
			{
				constexpr std::array<double, 3> weights{1, -2, 4};
				for (unsigned i = 0; i < 2; ++i)
					for (unsigned j = 0; j < 3; ++j)
						for (unsigned k = 0; k < 4; ++k)
						{
							double x = s.tensor.values.at(i * u + j * v + k * w);
							y[48 + 6 * k + 3 * i + j] = x;
							y[72 + 4 * i + k] += x * weights[j];
						}
				require(y[79] == 369, "tensor reference");
			}
			y[80] = 6. * s.area.xy_xz_yz[0];
			y[83] = s.point[0];
			y[84] = s.point[1];
			y[85] = 1;
			auto put = [&](unsigned at, const auto& v)
			{
				for (size_t k = 0; k < std::remove_cvref_t<decltype(v)>::shape_type::size; ++k)
					y.at(at + k) = v[k];
			};
			auto xyz = vec(s.point), t = vec(s.pose.translation);
			auto rotor = quat(s.pose.wxyz), second = quat(s.spins[0].left);
			for (size_t k = 0; k < 2; ++k)
			{
				auto result = quat(s.spins[k].left) * quat(s.point) * linalg::conjugate(quat(s.spins[k].right));
				put(86 + 4 * k, result.coefficients());
			}
			auto product = second * rotor;
			put(94, product.coefficients());
			auto direction = act(second, act(rotor, xyz));
			put(98, direction);
			put(101, direction);
			put(104, act(second, act(rotor, xyz) + t) + linalg::make_vec(3., -1., 2.));
			put(107, direction);
			put(110, act(rotor, xyz) * 2. + t);
			using namespace almond::math;
			auto pose =
				geometry::Rigid<double>{*linalg::UnitQuat<double>::from_quat(rotor), geometry::Displacement<double>{t}};
			auto g = lie::from_rigid(pose).value();
			lie::Tangent<lie::Motion<3>, double> dx;
			dx[1] = 0.0625;
			dx[2] = -0.125;
			if (index % 7 == 6)
				dx[1] = dx[2] = 0;
			dx[3] = 0.25;
			dx[4] = -0.125;
			dx[5] = 0.0625;
			auto p = geometry::Point<double>{xyz};
			auto after = lie::plus<lie::Side::right>(g, dx).value().apply(p).coordinates();
			put(134, after);
			put(137, after);
			if (after[2] > 0)
			{
				y[130] = y[132] = 1 + 2 * after[0] / after[2];
				y[131] = y[133] = -2 - 4 * after[1] / after[2];
			}
			if (g.apply(p).coordinates()[2] <= 0)
				y[113] = y[142] = 8;
			else
			{
				using namespace geometry;
				constexpr ClipConvention c{Handedness::left, DepthRange::zero_to_one, DepthOrder::forward};
				auto observe = [&]<lie::Side Side>(auto step, unsigned offset)
				{
					auto target = linalg::make_vec<double, ScreenFrame<c, void>>(10., 24.);
					auto o = observe_pose<c, Side>(g, p, {2, 4, 1, 2, 4, 4, ScreenY::down, PixelCenters::half_integer},
					                               1., 9., {10, 20, 4, 4, ScreenY::down}, target)
					             .value();
					auto gradient = *o.pullback(linalg::euclidean_covector(o.residual));
					put(114 + 6 * offset, gradient.data);
					put(126 + 2 * offset, *o.apply(step));
					y[140 + offset] = lie::pair(gradient, step);
				};
				observe.template operator()<lie::Side::left>(*lie::adjoint(g, dx), 0);
				observe.template operator()<lie::Side::right>(dx, 1);
			}
			const auto error = skin_status(s);
			y[143] = error;
			if (!error)
			{
				auto pivot = std::ranges::max_element(s.weights) - s.weights.begin();
				y[144] = double(pivot);
				auto load = [&](size_t k) -> const auto&
				{
					return s.bones.at(s.indices.at(k));
				};
				auto fp = [](const auto& q)
				{
					return linalg::Quat<float>{q[0], q[1], q[2], q[3]};
				};
				Q a{0, 0, 0, 0}, b{0, 0, 0, 0};
				for (unsigned k = 0; k < 4; ++k)
				{
					if (s.weights[k] == 0)
						continue;
					auto pair = load(k);
					bool flip = geometry::blending::flip(fp(load(pivot).real), fp(pair.real));
					if (flip)
						y[145] += 1u << k;
					double wgt = flip ? -s.weights[k] : s.weights[k];
					a = a + quat(pair.real) * wgt;
					b = b + quat(pair.dual) * wgt;
				}
				auto inv = 1. / linalg::norm(a);
				auto q = a * inv, d = b * inv;
				d = d - q * linalg::dot(q.coefficients(), d.coefficients());
				put(146, q.coefficients());
				put(150, d.coefficients());
				put(154, act(q, xyz) + (d * linalg::conjugate(q)).imaginary() * 2.);
				put(157, act(q, linalg::make_vec(1., 0., 0.)));
			}
			return y;
		}

		void exercise(Suite& suite, const std::string& path, unsigned n)
		{
			Words words;
			std::vector<Reference> refs;
			for (unsigned i = 0; i < n; ++i)
			{
				auto data = sample(i);
				auto packed = std::bit_cast<std::array<std::uint32_t, sizeof(Sample) / 4>>(data);
				words.insert(words.end(), packed.begin(), packed.end());
				refs.push_back(reference(data, i));
			}
			Pipeline pipeline{suite.root / path};
			pipeline.input = schema();
			auto output = suite.run(pipeline, words, static_cast<std::size_t>(width) * n, n);
			for (unsigned i = 0; i < n; ++i)
			{
				constexpr std::array boundaries{0u,   80u,  113u, 114u, 120u, 126u, 128u,
				                                130u, 132u, 134u, 137u, 140u, 143u, width};
				constexpr std::array names{"layout",       "actions",       "left-status",    "left-vjp",
				                           "right-vjp",    "left-jvp",      "right-jvp",      "left-update",
				                           "right-update", "left-position", "right-position", "pairing",
				                           "skin"};
				for (std::size_t section = 0; section < names.size(); ++section)
				{
					auto label = [&](const char* type)
					{
						std::cout << "algebra-" << type << '\t' << path << '\t' << n << '\t' << i << '\t'
						          << names[section];
					};
					label("expected");
					for (unsigned j = boundaries[section]; j < boundaries[section + 1]; ++j)
						std::cout << '\t' << refs[i][j];
					std::cout << '\n';
					label("result");
					for (unsigned j = boundaries[section]; j < boundaries[section + 1]; ++j)
					{
						double actual = std::bit_cast<float>(output.at(width * i + j)), expected = refs[i][j];
						std::cout << '\t' << actual;
						require(
							std::abs(actual - expected) <=
								(j < 80 || j == 113 || (j >= 142 && j <= 145) ? 0. : 1e-5 + 4e-6 * std::abs(expected)),
							path + " lane " + std::to_string(i) + " component " + std::to_string(j) + " expected " +
								std::to_string(expected) + " got " + std::to_string(actual));
					}
					std::cout << '\n';
				}
			}
		}
	} // namespace algebra
	void algebra_cases(Suite& suite)
	{
		for (auto variant : {"precise-column", "precise-row"})
			for (auto kind : {"source", "ir"})
				for (auto n : {0u, 1u, 63u, 64u, 65u, 137u})
					algebra::exercise(suite, std::string{variant} + "/" + kind + "/algebra.spv", n);
	}
} // namespace gpu_tests
