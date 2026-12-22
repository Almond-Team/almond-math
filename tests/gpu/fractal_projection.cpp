#include "almond/math/fractals/julibrot.hpp"
#include "almond/math/gpu/fractal_projection.hpp"
#include "fractal_cases.hpp"

namespace gpu_tests
{
	namespace
	{
		using namespace almond::math;
		using namespace gpu::fractals;

		template <bool Embed, unsigned count = 137, std::size_t N, std::size_t K>
		void run_axes(Suite& suite, const std::string& kind, Major order,
		              const geometry::RectangularFrame<float, N, K>& frame)
		{
			constexpr unsigned inputs = Embed ? K : N, outputs = Embed ? N : K;
			auto config = AxisMap::pack(frame, Embed ? AxisOperation::embed : AxisOperation::project, order);
			Words data(config.words.begin(), config.words.end());
			std::vector<std::array<float, outputs>> cpu(count);
			std::vector<std::array<double, outputs>> reference(count);
			for (unsigned i = 0; i < count; ++i)
			{
				data.push_back(1024 + i);
				Element<VectorSpace<inputs>, float> x{};
				for (unsigned j = 0; j < inputs; ++j)
				{
					x[j] = float(int((i + 1) * (j + 3) % 43) - 21) / 32;
					data.push_back(std::bit_cast<unsigned>(x[j]));
				}
				data.insert(data.end(), 8 - inputs, 0x7fc0abcd);
				const geometry::Point<float, void, inputs> p{x};
				for (unsigned k = 0; k < outputs; ++k)
				{
					auto& ref = reference[i][k];
					if constexpr (Embed)
					{
						cpu[i][k] = frame.embed(p)->coordinates()[k];
						ref = frame.origin().coordinates()[k];
						for (unsigned j = 0; j < inputs; ++j)
							ref += double(frame.embedding()(k, j)) * x[j];
					}
					else
					{
						cpu[i][k] = frame.project(p)->coordinates.coordinates()[k];
						for (unsigned j = 0; j < inputs; ++j)
							ref += double(frame.projection()(k, j)) * (double(x[j]) - frame.origin().coordinates()[j]);
					}
				}
			}
			const auto label = std::string(order == Major::row ? "row" : "column");
			const auto path = "precise-" + label + "/" + kind + "/fractal_projection.spv";
			const auto mode = std::string(Embed ? "embed" : "project") + std::to_string(N);
			const auto key = kind + "/" + label + "/" + mode;
			constexpr auto size = count * AxisMap::output;
			require(config.fits(count, data.size(), size) && !config.fits(count, data.size() - 1, size) &&
			            !config.fits(count, data.size(), size - 1),
			        "axis capacity");
			if constexpr (count == 4097)
			{
				unsigned sample = 0;
				suite.host.repeat({suite.root / path}, data.size(), size, count,
				                  {1, 9,
				                   [&](Words& words)
				                   {
									   words = data;
								   },
				                   [&](const Words& out, const Times& t)
				                   {
									   for (unsigned i = 0; i < count; ++i)
										   for (unsigned k = 0; k < 10; ++k)
										   {
											   const auto v = out[i * 10 + k];
											   if (k >= 2 && k < 2 + outputs)
											   {
												   const auto ref = reference[i][k - 2];
												   const double tol = 2e-6 + 2e-5 * std::abs(ref);
												   require(std::abs(std::bit_cast<float>(v) - ref) <= tol &&
												               std::abs(cpu[i][k - 2] - ref) <= tol,
												           "measured projection");
											   }
											   else
												   require(v == (k == 0 ? 1024 + i :
												                 k == 1 ? 0u :
												                          0x7fc0abcd),
												           "measured projection id/padding");
										   }
									   std::cout << "axis-us\t" << kind << '\t' << label << '\t' << sample++ << '\t'
					                             << count << '\t' << data.size() * 4 << '\t' << size * 4 << '\t'
					                             << t.setup << '\t' << t.upload << '\t' << t.submit << '\t' << t.wait
					                             << '\t' << t.read << '\t' << t.exchange << '\t' << t.gpu.value_or(-1)
					                             << '\n';
								   }});
				return;
			}
			std::cout << "fractal\t" << path << "\t" << count << "\t" << mode << '\n';
			auto out = suite.run({suite.root / path}, data, size, count);
			for (unsigned i = 0; i < count; ++i)
				for (unsigned k = 0; k < 10; ++k)
				{
					auto id = "fractal-axis-" + std::to_string(k);
					auto v = out[i * 10 + k];
					if (k >= 2 && k < 2 + outputs)
						suite.check({id, key}, i, cpu[i][k - 2], std::bit_cast<float>(v), reference[i][k - 2]);
					else
					{
						const auto expected = k == 0 ? 1024 + i : k == 1 ? 0u : 0x7fc0abcd;
						suite.check({id, key, Rule::bits}, i, expected, v, expected);
					}
				}
		}
	} // namespace
	auto cloud_frame()
	{
		std::array<Element<VectorSpace<8>, float>, 3> basis{};
		for (unsigned j = 0; j < 3; ++j)
			for (unsigned k = 0; k < 8; ++k)
				basis[j][k] = j == k ? 1.f : float(1 + j + 2 * k) / 64;
		return geometry::RectangularFrame<float, 8, 3>::make(
				   geometry::Point<float, void, 8>{linalg::make_vec(0.f, 1.f, 0.f, .5f, -1.f, 0.f, 2.f, .25f)}, basis)
		    .value();
	}
	void measure_projection(Suite& suite)
	{
		const auto cloud = cloud_frame();
		for (auto kind : {"source", "ir"})
			for (auto major : {Major::row, Major::column})
				run_axes<false, 4097>(suite, kind, major, cloud);
	}
	void fractal_projection(Suite& suite, const std::string& kind)
	{
		const auto cloud = cloud_frame();
		auto plane = fractals::julibrot_plane<float>({-.4f, .12f}, .6f).value();
		for (auto major : {Major::row, Major::column})
		{
			run_axes<false>(suite, kind, major, cloud);
			run_axes<true>(suite, kind, major, cloud);
			run_axes<false>(suite, kind, major, plane);
			run_axes<true>(suite, kind, major, plane);
		}
	}
} // namespace gpu_tests
