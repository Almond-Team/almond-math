#include "../../tests/cases/harmonics.hpp"
#include "../../tests/cases/sh_workload.hpp"
#include "google.hpp"

namespace spectral_controls
{
	namespace
	{
		using namespace almond::math;
		namespace h = tests::cases::harmonics;
		enum class Operation
		{
			eval,
			rotate,
			project
		};
		enum class LayoutSH
		{
			aos,
			soa,
			block
		};
		struct Data
		{
			std::array<double, h::count * 3uz> points{}, axes{};
			std::array<double, h::count * 16uz> coefficients{}, bands{}, rotated{};
			std::array<double, h::count> signal{};
			std::array<double, 16> expected{};
			Data()
			{
				const auto rotation = h::rotation();
				for (unsigned i = 0; i < h::count; ++i)
				{
					const auto d = h::direction(i);
					for (unsigned k = 0; k < 3; ++k)
						points[3 * i + k] = axes[k * h::count + i] = d.coordinates()[k];
					signal[i] = h::signal(d);
					for (unsigned l = 0; l <= 3; ++l)
						for (int m = -int(l); m <= int(l); ++m)
						{
							const auto k = *sh::index(l, m);
							const auto y = h::reference(d, l, m);
							coefficients[16uz * i + k] = bands[k * h::count + i] = y;
							rotated[16uz * i + k] = h::reference(h::D{rotation.apply(d.coordinates())}, l, m);
							expected[k] += signal[i] * h::weight * y;
						}
				}
			}
		};
		const auto& fixture()
		{
			static Data data;
			return data;
		}

		template <Operation op, LayoutSH layout>
		struct HarmonicCase
		{
			static constexpr std::size_t calls = h::count;
			static constexpr bool rotating = op == Operation::rotate, projecting = op == Operation::project;
			static constexpr bool aos = layout == LayoutSH::aos;
			static constexpr std::size_t block = layout == LayoutSH::block ? 64 : (rotating ? calls : 1);
			static constexpr std::size_t outputs = rotating ? 16 * calls : projecting ? 16 : calls;
			static constexpr std::size_t setup_allocations = rotating ? 4 : 1,
										 required_bytes = outputs * sizeof(double);
			// Mode dot products, rotation block products or weighted accumulation only.
			static constexpr std::size_t model_flops = calls * (rotating ? 168 : projecting ? 33 : 32);
			struct Plan
			{
				std::pmr::vector<double> out;
				std::optional<sh::Rotation> rotation;
			};
			static auto prepare(std::pmr::memory_resource& memory)
			{
				Plan p{std::pmr::vector<double>(outputs, &memory), {}};
				if constexpr (rotating)
					p.rotation = sh::Rotation::make(3, h::rotation(), memory).value();
				return p;
			}
			static auto run(Plan& plan, cost::Counts* observer = nullptr) -> std::span<const double>
			{
				const auto& data = fixture();
				const auto c = h::coefficients();
				if constexpr (projecting)
					std::ranges::fill(plan.out, 0.);
				for (std::size_t start = 0; start < calls; start += block)
				{
					if constexpr (rotating)
					{
						constexpr std::size_t row = aos ? 1 : calls, col = aos ? 16 : 1;
						auto input = std::span<const double>{aos ? data.coefficients : data.bands}.subspan(start * col);
						auto output = std::span{plan.out}.subspan(start * col);
						plan.rotation
							->apply(*MatrixView<const double>::make(input, 16, block, row, col),
							        *MatrixView<double>::make(output, 16, block, row, col))
							.value();
					}
					else
					{
						std::array<std::array<double, block>, 16> basis;
						for (std::size_t j = 0; j < block; ++j)
						{
							const auto i = start + j;
							const auto read = [&](unsigned k)
							{
								return aos ? data.points[3 * i + k] : data.axes[k * calls + i];
							};
							const auto y = sh::low_basis(h::D{linalg::make_vec(read(0), read(1), read(2))}).value();
							for (unsigned k = 0; k < 16; ++k)
								basis[k][j] = y[k];
						}
						if constexpr (projecting)
						{
							for (unsigned k = 0; k < 16; ++k)
							{
								double x = 0;
								for (std::size_t j = 0; j < block; ++j)
									x += basis[k][j] * (data.signal[start + j] * h::weight);
								plan.out[k] += x;
							}
						}
						else
						{
							std::array<double, block> result{};
							for (unsigned k = 0; k < 16; ++k)
								for (std::size_t j = 0; j < block; ++j)
									result[j] += basis[k][j] * c[k];
							std::copy_n(result.data(), block, plan.out.data() + start);
						}
					}
				}
				if (observer)
					observer->calls += calls;
				return plan.out;
			}
			static bool correct(std::span<const double> y)
			{
				const auto& f = fixture();
				for (std::size_t k = 0; k < outputs; ++k)
				{
					double expected;
					if constexpr (rotating)
						expected = f.rotated[aos ? k : (k % calls) * 16 + k / calls];
					else if constexpr (projecting)
						expected = f.expected[k];
					else
						expected = f.signal[k];
					if (!std::isfinite(y[k]) || std::abs(y[k] - expected) > 1e-11)
						return false;
				}
				return true;
			}
		};
		template <Operation Op>
		auto layouts(const std::string& name)
		{
			return stages<HarmonicCase<Op, LayoutSH::aos>>(name + "/aos") &&
			       stages<HarmonicCase<Op, LayoutSH::soa>>(name + "/soa") &&
			       stages<HarmonicCase<Op, LayoutSH::block>>(name + "/block");
		}
		const auto registered = layouts<Operation::eval>("sh/eval") && layouts<Operation::rotate>("sh/rotate") &&
		                        layouts<Operation::project>("sh/project");
	} // namespace
} // namespace spectral_controls
