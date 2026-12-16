#include "almond/math/batch/ga.hpp"
#include "almond/math/ga/cga3.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	namespace
	{
		namespace ga = almond::math::ga;
		namespace g = almond::math::geometry;
		namespace la = almond::math::linalg;
		namespace batch = almond::math::batch;
		template <typename Algebra>
		auto basis(unsigned a, unsigned b, unsigned mask = 0) -> float
		{
			ga::DenseMV<Algebra, float> x, y;
			x[a] = 1;
			y[b] = 1;
			return ga::geometric_product(x, y)[mask];
		}
		template <typename View, typename T>
		auto channels(std::span<T> data)
		{
			const auto n = data.size() / 3;
			auto channel = [&](unsigned j)
			{
				return *almond::math::StridedSpan<T>::make(data.subspan(n * j, n), n);
			};
			return *View::from_soa({channel(0), channel(1), channel(2)});
		}
	} // namespace
	void ga_cases(Suite& s)
	{
		constexpr std::size_t count = 65;
		std::array<float, count * 3> data{}, ega{}, pga{}, cga{};
		for (unsigned i = 0; i < count; ++i)
		{
			data[i] = float(i % 5) - 2;
			data[count + i] = float(i % 3);
			data[count * 2 + i] = .25f * static_cast<float>(i);
		}
		const float h = std::sqrt(.5f);
		const auto q = *la::UnitQuat<>::from_quat({h, 0, 0, h});
		const g::Rigid<> rigid{q, g::Displacement<>{la::make_vec(2.f, 3.f, 4.f)}};
		const auto motor = *ga::pga3::Motor<>::make(rigid);
		const auto sim = *g::Similarity<>::make(rigid, 2);
		const ga::ega3::Rotor<> rotor{q};
		using D = batch::DirectionSetView<float>;
		using P = g::PointSetView<float>;
		auto source = std::span<const float>{data};
		auto points = channels<g::PointSetView<const float>>(source);
		require(batch::rotate_directions(rotor, channels<batch::DirectionSetView<const float>>(source),
		                                 channels<D>(std::span<float>{ega}))
		            .has_value());
		require(batch::transform_points(motor, points, channels<P>(std::span<float>{pga})).has_value());
		require(batch::transform_cga_points(sim, points, channels<P>(std::span<float>{cga})).has_value());
		const auto dense = ga::to_dense(motor.coefficients());
		const auto identity = ga::geometric_product(dense, ga::reverse(dense));
		const auto coefficients = std::bit_cast<std::array<unsigned, count * 3>>(data);
		for (auto kind : {"source", "ir"})
		{
			auto out = s.run({s.root / "precise-column" / kind / "ga.spv"}, coefficients, count * 96, count);
			auto test = [&](unsigned j, double cpu, double ref)
			{
				s.check({"GA", "basis-actions"}, j, cpu, std::bit_cast<float>(out[j]), ref);
			};
			auto one = [&](unsigned j, double ref)
			{
				test(j, ref, ref);
			};
			test(0, basis<ga::Ega3<>>(4, 4), 1);
			test(1, basis<ga::Pga3<>>(1, 1), 0);
			test(2, basis<ga::Cga3<>>(16, 16), -1);
			test(3, basis<ga::Ega3<>>(1, 2, 3), 1);
			test(4, basis<ga::Ega3<>>(2, 1, 3), -1);
			for (unsigned j = 75; j <= 77; ++j)
				one(j, 0);
			const std::array<double, 9> rotations{0, 0, 1, 0, 1, 0, 1, 0, 0};
			for (unsigned j = 0; j < 9; ++j)
				one(5 + j, rotations[j]);
			one(14, -h);
			require(out[15] == 1 && out[16] == 4);
			constexpr std::array<float, 9> moved{2, 4, 4, 0, 1, 0, 2, -4, 4};
			for (unsigned j = 0; j < 9; ++j)
				one(17 + j, moved[j]);
			test(26, identity[0], 1);
			one(27, 0);
			constexpr std::array<unsigned, 8> masks{0, 3, 5, 6, 9, 10, 12, 15};
			const std::array<float, 8> packed{h, -2.5f * h, -.5f * h, -h, -2 * h, 0, 0, 2 * h};
			for (unsigned j = 0; j < 8; ++j)
				test(28 + j, dense[masks[j]], packed[j]);
			require(out[36] == 1 && out[37] == 2 && out[38] == 8);
			one(39, 1);
			one(40, 0);
			one(41, 0);
			one(42, 4);
			one(43, 5);
			one(44, 1);
			one(45, 2);
			one(46, 2);
			one(47, 9);
			require(out[48] == 8 && out[49] == 10 && out[50] == 4);
			one(51, -2);
			one(52, 2);
			require(out[53] == 1 && out[54] == 0 && out[55] == 1);
			one(56, 0);
			one(57, 1);
			one(58, 0);
			require(out[59] == 4);
			one(60, -1);
			one(61, -4);
			one(62, 2.5);
			one(63, 0);
			one(64, 1);
			one(65, 0);
			for (unsigned i = 0; i < count; ++i)
			{
				auto v = la::make_vec(data[i], data[count + i], data[count * 2 + i]);
				auto direct = la::rotate(q, v);
				auto translated = g::transform_point(rigid, g::Point<>{v});
				auto scaled = g::transform_point(sim, g::Point<>{v});
				for (unsigned k = 0; k < 3; ++k)
				{
					const auto j = i + k * count;
					test(i * 96 + 66 + k, ega[j], direct[k]);
					test(i * 96 + 69 + k, pga[j], translated.coordinates()[k]);
					test(i * 96 + 72 + k, cga[j], scaled.coordinates()[k]);
				}
			}
		}
	}
} // namespace gpu_tests
