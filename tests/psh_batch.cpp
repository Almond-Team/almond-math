#include "../examples/stokes_field.hpp"
#include "almond/math/batch/psh.hpp"
#include "cases/polarized.hpp"
#include "cases/sh_workload.hpp"
#include "harmonic_cases.hpp"
namespace almond::math::tests
{
	auto psh_batch() -> bool
	{
		using namespace cases::polarized;
		using C = psh::Coefficients<3>;
		auto f = frame(.6, .81);
		auto b = psh::Basis<3>::make(f).value();
		auto r = sh::Rotation::make(3, cases::harmonics::rotation()).value();
		psh::Zonal<3> z;
		z.add(.5, .4, {1, .3, psh::Complex{.4, .2}}).value();
		C sky{};
		sky.data[0] = 2 * std::sqrt(std::numbers::pi);
		sky.data[32] = .3;
		const auto pair = examples::analyzer_intensity(sky, f).value() +
		                  examples::analyzer_intensity(sky, *f.twist(std::numbers::pi / 2)).value();
		if (std::abs(pair - 1) > 1.e-14)
			return false;
		for (bool soa : {false, true})
		{
			constexpr std::size_t n = 7, rows = C::size;
			std::array<double, n * rows * 2> src{}, dst{};
			const std::size_t row = soa ? n * 2 : 2, col = soa ? 2 : rows * 2;
			auto input = MatrixView<const double>::make(std::span<const double>{src}, rows, n, row, col).value();
			auto out = MatrixView<double>::make(std::span{dst}, rows, n, row, col).value();
			auto light = MatrixView<double>::make(std::span{dst}, 4, n, row, col).value();
			auto alias = MatrixView<double>::make(std::span{src}, rows, n, row, col).value();
			for (std::size_t i = 0; i < rows; i++)
				for (std::size_t j = 0; j < n; j++)
					alias(i, j) = std::sin(double(i * n + j) * .31);
			if (batch::rotate_psh<3>(r, input, alias) || batch::filter_psh(z, input, alias) ||
			    batch::evaluate_psh(b, input, out))
				return false;
			for (unsigned op = 0; op < 3; op++)
			{
				dst.fill(-42);
				if (op == 0 && !batch::evaluate_psh(b, input, light))
					return false;
				if (op == 1 && !batch::rotate_psh<3>(r, input, out))
					return false;
				if (op == 2 && !batch::filter_psh(z, input, out))
					return false;
				for (std::size_t j = 0; j < n; j++)
				{
					C x{};
					for (std::size_t i = 0; i < rows; i++)
						x.data[i] = input(i, j);
					auto sample = b.evaluate(x).value();
					auto expect = op == 1 ? psh::rotate(r, x).value() : z.apply(x).value();
					if (!op)
						expect.data = {sample.i, sample.q, sample.u, sample.v};
					for (std::size_t i = 0; i < (op ? rows : 4); i++)
						if (!(std::abs(expect.data[i] - out(i, j)) < 1e-13))
							return false;
				}
				for (std::size_t i = 1; i < dst.size(); i += 2)
					if (dst[i] != -42)
						return false;
			}
			alias(rows - 1, n - 1) = NAN;
			auto copy = dst;
			if (batch::evaluate_psh(b, input, light) || batch::rotate_psh<3>(r, input, out) ||
			    batch::filter_psh(z, input, out) || dst != copy)
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
