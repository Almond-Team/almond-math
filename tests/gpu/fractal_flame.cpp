#include "fractal_flame.hpp"

namespace gpu_tests
{
	namespace
	{
		using namespace flames;
		using namespace almond::math;
		using enum fl::Kind;
		template <size_t N>
		auto probe(fl::Variation<float> v, const fl::Draws& draws, bool zero) -> std::array<unsigned, 5>
		{
			linalg::Vec<float, N> point{};
			if (!zero)
				for (unsigned j = 0; j < N; ++j)
					point[j] = .125f * (j + 1);
			auto value = fl::vary(v, point, draws);
			std::array<unsigned, 5> result{};
			if (!value)
				result[0] = value.error() == NumericError::singular ? 4 : 7;
			else
				for (unsigned j = 0; j < N; ++j)
					result[j + 1] = std::bit_cast<unsigned>((*value)[j]);
			return result;
		}
		void catalogue(Suite& suite, const std::string& path, const std::string& kind)
		{
			Words input(32 + 65 * 24);
			input[0] = 1;
			input[1] = 65;
			std::array<std::array<unsigned, 5>, 65> reference{};
			for (unsigned i = 0; i < 65; ++i)
			{
				auto k = fl::Kind(i % 30);
				fl::Variation<float> v{k, .75f, {.5f, .25f, .75f, 1.f, .5f, -.5f, 1.f, .125f}};
				if (k == julian || k == julia_scope)
					v.p[0] = 3;
				unsigned n = std::max(2u, fl::traits(k).dimension);
				auto base = 32 + i * 24;
				auto data = api::pack_variation(v, n);
				std::ranges::copy(data, input.begin() + base);
				const bool zero = i >= 30 && i < 60;
				if (!zero)
					for (unsigned j = 0; j < n; ++j)
						input[base + 12 + j] = std::bit_cast<unsigned>(.125f * (j + 1));
				const auto words = fl::Source{{1, 2}, i, 4}(3, 5);
				std::ranges::copy(words, input.begin() + base + 16);
				input[base + 21] = 1700 + i;
				reference[i] = n == 2 ? probe<2>(v, words, zero) :
				               n == 3 ? probe<3>(v, words, zero) :
				                        probe<4>(v, words, zero);
			}
			const std::array passes{Dispatch{3, 2}};
			Pipeline p{suite.root / path};
			p.resident = passes;
			std::cout << "fractal\t" << path << "\t65\tcatalogue\n";
			auto result = suite.run(p, input, 65 * 6, 65);
			for (unsigned i = 0; i < 65; ++i)
				for (unsigned j = 0; j < 6; ++j)
				{
					auto read = [&](unsigned x) -> double
					{
						return j < 2 ? double(x) : double(std::bit_cast<float>(x));
					};
					auto expected = read(j == 0 ? 1700 + i : reference[i][j - 1]);
					suite.check({"fractal-flame-" + std::to_string(j), kind + "/catalogue",
					             j < 2 ? Rule::category : Rule::numeric},
					            i, expected, read(result[i * 6 + j]), expected);
				}
		}
	} // namespace

	void fractal_flame(Suite& suite, const std::string& kind)
	{
		for (unsigned group : {32u, 64u})
		{
			const auto path = "precise-column/" + kind + (group == 64 ? "/fractal_flame.spv" : "/fractal_flame32.spv");
			if (group == 64)
				catalogue(suite, path, kind);
			for (bool overflow : {false, true})
				for (bool local : {false, true})
				{
					Fixture f(65, local, overflow, 11, true, group);
					const auto mode = std::string(overflow ? "overflow-" : "") + (local ? "local" : "global") +
					                  (group == 64 ? "" : "32");
					std::cout << "fractal\t" << path << "\t65\t" << mode << '\n';
					auto result = suite.run(f.pipeline(suite.root / path), f.job.words, f.job.output_words, 65);
					f.compare(result,
					          [&](unsigned i, unsigned k, unsigned ref, unsigned actual, bool numeric)
					          {
								  auto read = [&](unsigned x) -> double
								  {
									  return numeric ? double(std::bit_cast<float>(x)) : double(x);
								  };
								  suite.check({"fractal-flame-" + std::to_string(k), kind + "/" + mode,
								               numeric ? Rule::numeric : Rule::category},
								              i, read(ref), read(actual), read(ref));
							  });
				}
		}
	}
	void measure_flame(Suite& suite)
	{
		for (auto kind : {"source", "ir"})
			for (bool local : {false, true})
			{
				const Fixture f(4097, local, false, 32, false);
				unsigned sample = 0;
				float worst = 0;
				const auto p = f.pipeline(suite.root / "precise-column" / kind / "fractal_flame.spv");
				suite.host.repeat(p, f.job.words.size(), f.job.output_words, f.n,
				                  {1, 9,
				                   [&](Words& input)
				                   {
									   input = f.job.words;
								   },
				                   [&](const Words& data, const Times& t)
				                   {
									   f.compare(data,
									             [&](unsigned, unsigned, unsigned ref, unsigned actual, bool numeric)
									             {
													 if (!numeric)
														 require(actual == ref, "flame histogram or selection");
													 else
													 {
														 float delta = std::abs(std::bit_cast<float>(ref) -
														                        std::bit_cast<float>(actual));
														 worst = std::max(worst, delta);
														 require(delta < 8e-6f, "flame sample");
													 }
												 });
									   std::cout << "flame-us\t" << kind << '\t' << local << '\t' << sample++ << '\t'
					                             << data[f.job.words[10]] << '\t' << f.job.words.size() * 4 << '\t'
					                             << f.job.output_words * 4 << '\t' << t.setup << '\t' << t.upload
					                             << '\t' << t.submit << '\t' << t.wait << '\t' << t.read << '\t'
					                             << t.exchange << '\t' << t.gpu.value_or(-1) << '\t' << worst << '\t'
					                             << data[f.job.words[10] + 1] << '\n';
								   }});
			}
	}
} // namespace gpu_tests
