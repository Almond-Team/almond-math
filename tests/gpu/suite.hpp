#pragma once
#include "../cases/comparison.hpp"
#include "host.hpp"
namespace gpu_tests
{
	using namespace almond::math::tests::cases;
	struct Suite
	{
		Host& host;
		Path root;
		bool inject{};
		auto run(const Pipeline& p, std::span<const std::uint32_t> input, std::size_t n, unsigned count,
		         Times* times = nullptr) -> Words
		{
			auto program = p.shader.lexically_relative(root).generic_string();
			std::cout << "request\t" << program << '\t' << count << '\t' << p.group << '\n';
			auto output = host.run(p, input, n, count, times);
			std::cout << (count ? "dispatch\t" : "empty\t") << program << '\t' << count << '\t' << p.group << '\n';
			return output;
		}
		void check(const Case& test, std::size_t index, double cpu, double gpu, double reference) const
		{
			const bool ok = test.passes(cpu, gpu, reference);
			std::cout << "case\t" << test.id << '\t' << index << '\t' << test.domain << '\t'
			          << static_cast<int>(test.rule) << '\t' << test.absolute << '\t' << test.relative << '\t' << cpu
			          << '\t' << gpu << '\t' << reference << '\t' << (ok ? "pass" : "fail") << '\n';
			require(ok, test.id + "[" + std::to_string(index) + "]");
		}
	};
	void measurements(Suite&);
	void measure_xyz(Suite&);
	void measure_harmonics(Suite&);
	void measure_covariance(Suite&);
	void xyz_comparison_cases();
	void comparison_cases();
	void numeric_cases(Suite& suite);
	void foundation_cases(Suite& suite);
	void linalg_cases(Suite& suite);
	void transforms_cases(Suite& suite);
	void camera_cases(Suite& suite);
	void algebra_cases(Suite& suite);
	void camera_diff_cases(Suite& suite);
	void packing_cases(Suite& suite);
	void color_cases(Suite& suite);
	void geometry_cases(Suite& suite);
	void sampling_cases(Suite& suite);
	void harmonic_cases(Suite& suite);
	void fourier_cases(Suite& suite);
	void ga_cases(Suite& suite);
	void transfer_cases(Suite& suite);
} // namespace gpu_tests
