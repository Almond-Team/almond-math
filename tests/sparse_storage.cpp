#include "almond/math/linalg/sparse/matrix.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool sparse_storage()
	{
		using namespace linalg::sparse;
		Triplets t{{0, 1, 2}, {1, 0, 3}, {0, 1, -1}, {1, 1, 0}};
		for (auto order : {Storage::csr, Storage::csc})
		{
			auto a = Matrix::assemble(2, 2, t, order).value();
			if (a.nnz() != 2 || Matrix::assemble(2, 2, t, order, Zeros::keep)->nnz() != 3 ||
			    Matrix::copy(a.view()).value() != a)
				return false;
			Vector x{4, 5}, block{4, 1, 5, 2}, out(4);
			if (a.apply(x).value() != Vector{5, 12} || a.apply(x, 1, true).value() != Vector{15, 4} ||
			    !a.view().apply(block, out, 2, true) || out != Vector{15, 6, 4, 1} || a.view().apply(x, x) ||
			    x != Vector{4, 5})
				return false;
			std::array<std::size_t, 3> offsets{0, 3, 2};
			auto v = a.view();
			v.offsets = offsets;
			if (v.apply(block, out, 2) || out != Vector{15, 6, 4, 1})
				return false;
			offsets[2] = 5;
			if (v.apply(x, x))
				return false;
		}
		if (Matrix::assemble(1, 2, t) || Matrix::assemble(std::numeric_limits<std::size_t>::max(), 2, t) ||
		    Matrix::diagonal(Vector{INFINITY}))
			return false;
		Triplets q;
		if (!quaternion_block(q, 0, 0, {1, 2, 3, 4}))
			return false;
		auto m = Matrix::assemble(4, 4, q).value();
		std::array<double, 16> expected{1, -2, -3, -4, 2, 1, -4, 3, 3, 4, 1, -2, 4, -3, 2, 1};
		for (std::size_t i = 0; i < 16; ++i)
			if (m.at(i / 4, i % 4) != expected[i])
				return false;
		return m.apply(Vector{0, 1, 0, 0}).value() == Vector{-2, 1, 4, -3};
	}
} // namespace almond::math::tests
