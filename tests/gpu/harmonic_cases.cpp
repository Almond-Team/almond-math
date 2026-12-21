#include "../cases/harmonics.hpp"
#include "fields_cases.hpp"
#include "markov_cases.hpp"
#include "mueller_cases.hpp"
#include "psh_cases.hpp"
#include "sh_diff_cases.hpp"
#include "sh_filter_cases.hpp"
#include "sh_rotation_cases.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	namespace
	{
		void basis_cases(Suite& s, const Path& dir)
		{
			using namespace almond::math;
			using namespace harmonics;
			Words in;
			for (unsigned l = 0; l <= 3; ++l)
				for (const auto& d : directions)
				{
					for (unsigned k = 0; k < 3; ++k)
						in.push_back(std::bit_cast<unsigned>(static_cast<float>(d.coordinates()[k])));
					in.push_back(l);
				}
			in.insert(in.end(), {0u, 0u, 0u, 3u, 0u, 0u, 0u, 4u});
			const auto count = static_cast<unsigned>(in.size() / 4);
			const auto out = s.run({dir / "sh_basis.spv"}, in, count * 17uz, count);
			std::size_t offset = 0;
			for (unsigned max_degree = 0; max_degree <= 3; ++max_degree)
				for (const auto& d : directions)
				{
					s.check({"sh-status", "order", Rule::category}, offset, 0, out[offset], 0);
					const auto cpu = sh::low_basis(d).value();
					for (int l = 0; l <= 3; ++l)
						for (int m = -l; m <= l; ++m)
						{
							const auto degree = static_cast<unsigned>(l);
							const auto id = *sh::index(degree, m);
							const double expected = degree > max_degree ? 0 : reference(d, degree, m);
							s.check({"sh-polynomial", "axes,poles,off-axis"}, offset + id,
							        degree > max_degree ? 0 : cpu[id], std::bit_cast<float>(out[offset + 1 + id]),
							        expected);
						}
					offset += 17;
				}
			s.check({"sh-status", "zero", Rule::category}, offset, 3, out[offset], 3);
			s.check({"sh-status", "range", Rule::category}, offset + 17, 8, out[offset + 17], 8);
		}
	} // namespace
	void harmonic_cases(Suite& s)
	{
		for (auto kind : {"source", "ir"})
		{
			const auto dir = s.root / "precise-column" / kind;
			basis_cases(s, dir);
			psh_cases(s, dir);
			fields_cases(s, dir);
			markov_cases(s, dir);
			mueller_cases(s, dir);
			sh_filter_cases(s, dir);
			sh_diff_cases(s, dir);
			sh_rotation_cases(s, dir);
		}
	}
} // namespace gpu_tests
