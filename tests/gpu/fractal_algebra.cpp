#include <cstring>

#include "almond/math/gpu/fractal_algebra.hpp"
#include "fractal_cases.hpp"

namespace gpu_tests
{
	void fractal_algebra(Suite& suite, const std::string& kind)
	{
		using namespace almond::math;
		using namespace numbers;
		namespace api = gpu::fractals;
		using fractals::ProductOrder;
		using Q = linalg::Quat<float>;
		using O = Octonion<float>;
		using B = BiQuat<float>;
		using C = Complex<float>;
		using M = Multicomplex<float, 2>;
		using T = Multicomplex<float, 3>;
		using S = SplitQuat<float>;
		constexpr unsigned count = 19;
		std::array<api::AlgebraInput, count> input{};
		std::array<api::AlgebraState, count> refs{};
		unsigned i = 0;
		auto add = [&]<class N>(N z, N d, N c, unsigned limit = 3, ProductOrder order = ProductOrder::square, N a = {},
		                        N b = {})
		{
			fractals::AlgebraicMap<N> map{c, order, a, b};
			auto& in = input.at(i);
			in = api::pack_algebra(map, z, d, 600 + i, limit ? 1u : 0u, limit);
			require(in.valid(api::algebra<N>), "invalid algebra exchange");
			const auto result = fractals::algebraic_orbit(map, z, limit);
			for (unsigned k = 0; k < result.index; ++k)
			{
				d = map.directional(z, d);
				z = map(z);
			}
			refs[i] = {1, in.kind,  in.id,    unsigned(result.index), api::Status(result.stop),
			           0, in.lanes, in.order, api::components(z),     api::components(d)};
			++i;
		};
		Q one{1, 0, 0, 0}, qi{0, 1, 0, 0}, qj{0, 0, 1, 0}, qk{0, 0, 0, 1};
		const M m{{1, 2}, {3, 4}}, n{{5, 6}, {7, 8}};
		const T t{m, n};
		const Q q{1, 2, 3, 4}, r{5, 6, 7, 8};
		const O ell{Q{}, one};
		add(C{.25f, .125f}, C{1}, C{-.25f});
		add(Dual<float>{0, 10}, Dual<float>{1}, Dual<float>{});
		add(SplitComplex<float>{.25f, .5f}, SplitComplex<float>{0, 1}, SplitComplex<float>{});
		add(qi, qj, Q{});
		add(S{0, 10, 10, 0}, S{1, 0, 0, 0}, S{});
		add(m * C{.03125f}, n, M{});
		add(B{qi * .25f, qj * .25f}, B{q, r}, B{});
		add(t * mc::embed<2>(.015625f), t, T{});
		add(O{q, r} * .015625f, O{r, q}, O{});
		add(B{q, r}, B{r, q}, B{}, 0);
		add(t, T{n, m}, T{}, 0);
		add(O{q, r}, O{r, q}, O{}, 0);
		add(one + qi, qj, qk, 2, ProductOrder::left, qj);
		add(one + qi, qj, qk, 2, ProductOrder::sandwich, qj);
		add(O{one + qj}, O{qi}, O{}, 1, ProductOrder::two_sided, O{qi}, -ell);
		add(O{one + qj}, O{qi}, O{}, 1, ProductOrder::right_grouped, O{qi}, -ell);
		add(Q{}, qi, 3.f * one);
		add(O{}, O{}, O{}, 0);
		input[i - 1].lanes = 5;
		refs[i - 1].lanes = 5;
		refs[i - 1].status = api::Status::invalid;
		add(Q{}, qi, Q{}, 0);
		input[i - 1].dz[1] = std::numeric_limits<float>::infinity();
		refs[i - 1].dz = {};
		refs[i - 1].derivative_status = 3;
		require(i == count && !input[9].valid(api::Algebra::octonion) &&
		            !input[count - 2].valid(api::Algebra::octonion),
		        "exchange type mismatch");
		require(refs[3].dz == api::Components{} && refs[4].z == api::Components{} && refs[14].z[7] == 2 &&
		            refs[15].z[7] == -2,
		        "product convention");
		for (unsigned j = 0; j < 8; ++j)
			for (unsigned k : {9u, 10u, 11u})
				require(refs[k].z[j] == float(j + 1), "marker");
		Words data(4 + sizeof(input) / 4);
		data[0] = count;
		std::memcpy(data.data() + 4, input.data(), sizeof(input));
		const auto path = "precise-column/" + kind + "/fractal_algebra.spv";
		for (std::string mode : {"whole", "split"})
		{
			const std::array parts{Dispatch{1, 1}, Dispatch{2, 1}}, whole{Dispatch{0, 1}, Dispatch{0, 1}};
			Pipeline job{suite.root / path};
			job.resident =
				mode == "whole" ? std::span<const Dispatch>{whole}.first(1) : std::span<const Dispatch>{parts};
			std::cout << "fractal\t" << path << "\t" << count << "\t" << mode << '\n';
			auto result = suite.run(job, data, count * 24, count);
			for (unsigned k = 0; k < count; ++k)
			{
				const auto ref = std::bit_cast<std::array<unsigned, 24>>(refs[k]);
				for (unsigned j = 0; j < 24; ++j)
				{
					const auto id = "fractal-algebra-" + std::to_string(j);
					auto value = [&](unsigned x) -> double
					{
						return j < 8 ? double(x) : double(std::bit_cast<float>(x));
					};
					suite.check({id, kind + "/" + mode, j < 8 ? Rule::category : Rule::numeric}, k, value(ref[j]),
					            value(result[24 * k + j]), value(ref[j]));
				}
			}
		}
	}
} // namespace gpu_tests
