#include "almond/math/graph.hpp"
#include "almond/math/numbers/octonion.hpp"
#include "almond/math/numbers/quaternion_extensions.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_sage() -> bool
	{
		using Q = linalg::Quat<double>;
		using O = numbers::Octonion<double>;
		using B = numbers::BiQuat<double>;
		constexpr Q unit{1, 0, 0, 0}, qi{0, 1, 0, 0}, qj{0, 0, 1, 0}, qk{0, 0, 0, 1};
		const O one{unit}, i{qi}, j{qj}, k{qk}, ell{Q{}, unit};
		// Sage basis (1,i,j,k,l,li,lj,lk), mapped to the Hamilton convention.
		const std::array sage{one, i, j, -k, ell, O{Q{}, -qi}, O{Q{}, -qj}, O{Q{}, qk}};
		// Signed one-based indices from OctonionAlgebra(QQ), _mul_ doctest.
		constexpr int table[8][8] = {{1, 2, 3, 4, 5, 6, 7, 8},     {2, -1, -4, 3, -6, 5, 8, -7},
		                             {3, 4, -1, -2, -7, -8, 5, 6}, {4, -3, 2, -1, -8, 7, -6, 5},
		                             {5, 6, 7, 8, -1, -2, -3, -4}, {6, -5, 8, -7, 2, -1, 4, -3},
		                             {7, -8, -5, 6, 3, -4, -1, 2}, {8, 7, -6, -5, 4, 3, -2, -1}};
		for (unsigned a = 0; a < 8; ++a)
			for (unsigned b = 0; b < 8; ++b)
			{
				auto idx = table[a][b];
				const auto x = sage[a] + 2. * sage[(a + 2) % 8], y = sage[b] - sage[(b + 3) % 8];
				if (sage[a] * sage[b] != sage[std::abs(idx) - 1] * (idx < 0 ? -1. : 1.) || (x * x) * y != x * (x * y) ||
				    (y * x) * x != y * (x * x) || conjugate(x * y) != conjugate(y) * conjugate(x))
					return false;
			}
		if ((i * j) * ell != k * ell || i * (j * ell) != -(k * ell) || (i * i) * ell != i * (i * ell) ||
		    i * (i * ell) != -ell)
			return false;
		graph::Recorder recording;
		auto x = recording.input<O>("i"), y = recording.input<O>("j"), z = recording.input<O>("ell");
		auto mul = [&](auto a, auto b)
		{
			return recording.apply<O>(
				"multiply",
				[](O u, O v)
				{
					return u * v;
				},
				a, b);
		};
		auto lhs = mul(mul(x, y), z), rhs = mul(x, mul(y, z));
		graph::Execution run(recording.finish().value());
		return run.set(x, i) && run.set(y, j) && run.set(z, ell) && run.evaluate(lhs) == k * ell &&
		       run.evaluate(rhs) == -(k * ell) && qi * qj == qk && qj * qi == -qk &&
		       B{qi} * B{Q{}, unit} == B{Q{}, qi} && B{Q{}, unit} * B{qi} == B{Q{}, qi};
	}
} // namespace almond::math::tests
