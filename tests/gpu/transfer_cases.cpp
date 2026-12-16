#include "almond/math/gpu.hpp"
#include "suite.hpp"

namespace gpu_tests
{
	void comparison_cases()
	{
		constexpr double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
		const Case number{"matrix-order", "composition"};
		require(!number.passes(122, 122, 50) && !number.passes(inf, -inf, inf) && !number.passes(nan, nan, 0) &&
		        number.passes(nan, nan, nan));
		require(!Case{"bits", "signed-zero", Rule::bits}.passes(0, std::bit_cast<unsigned>(-0.f), 0));
		require(!Case{"bits", "payload", Rule::bits}.passes(0x7fc00000, 0x7fc00001, 0x7fc00000));
		require(!Case{"status", "category", Rule::category}.passes(0, 1, 0));
		require(!Case{"estimate", "normal", Rule::relative, 0, .002}.passes(1, 1.003, 1));
		require(!Case{"near", "tiny", Rule::ulp, 4}.passes(1, 1.00001, 1));
		require(!Case{"rotation", "direction", Rule::angle, .0002}.passes(0, angle({1, 0, 0}, {0, 1, 0}), 0));
		require(!Case{"solve", "matrix", Rule::residual, 5e-5}.passes(0, 1e-4, 0));
		require(!Case{"histogram", "samples", Rule::statistic, 350}.passes(349, 351, 0));
		require(!eligible({"id", false, true}, "") && !eligible({"id", true, false}, "") &&
		        !eligible({"id", true, true}, "other"));
	}
	void transfer_cases(Suite& suite)
	{
		using namespace almond::math;
		using namespace gpu;
		for (auto kind : {"source", "ir"})
		{
			for (auto group : {32u, 64u})
			{
				Pipeline copy{suite.root / "precise-column" / kind / (group == 32 ? "copy32.spv" : "copy.spv"), group};
				for (auto count : {0u, 1u, 31u, 32u, 33u, 63u, 64u, 65u, 257u})
				{
					Words input(count);
					for (unsigned i = 0; i < count; ++i)
						input[i] = 0x9e3779b9u * i + count;
					auto output = suite.run(copy, input, count, count);
					suite.check({"copy", "i*0x9e3779b9+n", Rule::bits}, count, 0, output == input ? 0 : 1, 0);
				}
			}
			for (auto major : {Major::column, Major::row})
			{
				const auto variant = major == Major::column ? "precise-column" : "precise-row";
				Format f{Layout::std430, 2, 3, major};
				Pipeline p{suite.root / variant / kind / "matrix.spv", 32, f.field(),
				           Format{Layout::std430, 2}.field()};
				Words input(f.stride() * 2 / 4);
				auto view = TensorView<const float, 3>::make(std::span{matrices}, {2, 3, 2}, {1, 2, 6});
				require(pack(std::as_writable_bytes(std::span{input}), {f}, *view).has_value());
				auto broken = p;
				broken.input.matrix_stride = 12;
				bool rejected = false;
				try
				{
					(void)suite.host.run(broken, input, 16, 2);
				}
				catch (const std::runtime_error& e)
				{
					rejected = std::string_view(e.what()).contains("MatrixStride");
				}
				require(rejected, "ABI error was not detected");
				auto output = suite.run(p, input, 16, 2);
				for (unsigned i = 0; i < 2; ++i)
				{
					linalg::LinearMap<VectorSpace<3>, VectorSpace<2>, float> m;
					for (unsigned j = 0; j < 6; ++j)
						m(j % 2, j / 2) = matrices.at(6 * i + j);
					for (unsigned j = 0; j < 4; ++j)
					{
						auto v = j == 3 ? linalg::make_vec(7.f, 8.f, 9.f) :
						                  linalg::make_vec(float(j == 0), float(j == 1), float(j == 2));
						const auto value = linalg::apply(m, v);
						for (unsigned r = 0; r < 2; ++r)
						{
							const auto k = i * 8 + j * 2 + r;
							const float result = std::bit_cast<float>(output[k]) + (suite.inject && k == 6 ? 1.f : 0.f);
							suite.check({"matrix", "basis+789"}, k, value.at({r}), result, images.at(k));
						}
					}
				}
			}
		}
	}
} // namespace gpu_tests
