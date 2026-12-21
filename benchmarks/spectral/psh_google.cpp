#include "../../tests/cases/polarized.hpp"
#include "../../tests/cases/sh_workload.hpp"
#include "almond/math/batch/psh.hpp"
#include "google.hpp"
namespace spectral_controls
{
	namespace
	{
		using namespace almond::math;
		using C = psh::Coefficients<3>;
		using B = psh::Basis<3>;
		enum class Kind
		{
			eval,
			rotate,
			filter
		};
		enum class Layout
		{
			scalar,
			aos,
			soa
		};
		template <std::size_t N>
		struct Fields
		{
			std::array<C, N> scalar{};
			std::array<double, N * C::size> planes{}, interleaved{};
			Fields()
			{
				for (std::size_t j = 0; j < N; j++)
					for (std::size_t i = 0; i < C::size; i++)
						planes[i * N + j] = interleaved[j * C::size + i] = scalar[j].data[i] =
							std::sin(double(i * N + j) * .173);
			}
		};
		template <std::size_t N>
		const auto& fields()
		{
			static Fields<N> data;
			return data;
		}
		template <Kind K, std::size_t N, Layout layout>
		struct PolarCase
		{
			static constexpr auto rows = K == Kind::eval ? 4uz : C::size;
			static constexpr std::size_t setup_allocations = K == Kind::rotate ? 4 : 1,
										 required_bytes = N * rows * sizeof(double), calls = N,
										 model_flops = N * (K == Kind::eval   ? 160 :
										                    K == Kind::rotate ? 632 :
										                                        104);
			struct Plan
			{
				std::pmr::vector<double> out;
				std::optional<B> basis;
				std::optional<sh::Rotation> rotation;
				psh::Zonal<3> kernel;
			};
			static auto prepare(std::pmr::memory_resource& memory)
			{
				Plan p{std::pmr::vector<double>(N * rows, &memory), {}, {}, {}};
				if constexpr (K == Kind::eval)
				{
					auto frame = polarization::Frame<>::along(tests::cases::harmonics::direction(17)).value();
					p.basis = B::make(frame).value();
				}
				if constexpr (K == Kind::rotate)
					p.rotation = sh::Rotation::make(3, tests::cases::harmonics::rotation(), memory).value();
				if constexpr (K == Kind::filter)
					for (auto [z, w] : calculus::quadrature::rule5<double>)
						p.kernel.add(z, w, {1 + z, z * z, psh::Complex{1 + z, .5}}).value();
				return p;
			}
			static auto one(const Plan& p, const C& x)
			{
				if constexpr (K == Kind::eval)
				{
					auto y = p.basis->evaluate(x).value();
					return std::array{y.i, y.q, y.u, y.v};
				}
				else if constexpr (K == Kind::rotate)
					return psh::rotate(*p.rotation, x).value().data;
				else
					return p.kernel.apply(x).value().data;
			}
			static auto run(Plan& p, cost::Counts* observer = nullptr) -> std::span<const double>
			{
				auto& f = fields<N>();
				if constexpr (layout == Layout::scalar)
				{
					for (std::size_t j = 0; j < N; j++)
					{
						auto y = one(p, f.scalar[j]);
						std::copy(y.begin(), y.end(), p.out.data() + j * rows);
					}
				}
				else
				{
					constexpr bool soa = layout == Layout::soa;
					auto input = MatrixView<const double>::make(std::span{soa ? f.planes : f.interleaved}, C::size, N,
					                                            soa ? N : 1, soa ? 1 : C::size)
					                 .value();
					auto output =
						MatrixView<double>::make(std::span{p.out}, rows, N, soa ? N : 1, soa ? 1 : rows).value();
					if constexpr (K == Kind::eval)
						batch::evaluate_psh(*p.basis, input, output).value();
					if constexpr (K == Kind::rotate)
						batch::rotate_psh<3>(*p.rotation, input, output).value();
					if constexpr (K == Kind::filter)
						batch::filter_psh(p.kernel, input, output).value();
				}
				if (observer)
					observer->calls += calls;
				return p.out;
			}
			static bool correct(std::span<const double> y)
			{
				auto p = prepare(*std::pmr::get_default_resource());
				for (std::size_t j = 0; j < N; j++)
				{
					auto expected = one(p, fields<N>().scalar[j]);
					for (std::size_t i = 0; i < rows; i++)
						if (!(std::abs(y[layout == Layout::soa ? i * N + j : j * rows + i] - expected[i]) < 1e-12))
							return false;
				}
				return true;
			}
		};
		template <Kind K, std::size_t N>
		auto polar_cases(const std::string& kind)
		{
			auto path = "psh/" + kind + "/" + std::to_string(N);
			return stages<PolarCase<K, N, Layout::scalar>>(path + "/scalar") &&
			       stages<PolarCase<K, N, Layout::aos>>(path + "/aos") &&
			       stages<PolarCase<K, N, Layout::soa>>(path + "/soa");
		}
		template <Kind K>
		auto channels(const std::string& kind)
		{
			return polar_cases<K, 1>(kind) && polar_cases<K, 3>(kind) && polar_cases<K, 16>(kind) &&
			       polar_cases<K, 128>(kind);
		}
		const auto registered =
			channels<Kind::eval>("eval") && channels<Kind::rotate>("rotate") && channels<Kind::filter>("filter");
	} // namespace
} // namespace spectral_controls
