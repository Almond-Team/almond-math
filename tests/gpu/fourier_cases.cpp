#include "../cases/fourier.hpp"
#include "almond/math/gpu/fft.hpp"
#include "fft_host.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	namespace
	{
		using namespace almond::math;
		using namespace almond::math::tests::cases::fourier;
		void exchange(Suite& s, const Path& dir)
		{
			const auto pair = gpu::Format{gpu::Layout::std430, 2}.field();
			for (unsigned n : {6u, 7u})
			{
				using namespace gpu::fft;
				Description desc{{n, 1, 1},
				                 2,
				                 {Transform::r2c, spectral::Direction::forward, Normalization::backward,
				                  storage::Placement::allow_exact}};
				auto plan = gpu::fft::Plan::make(desc, Limits{}).value();
				require(plan.input_view().stride[3] == 8 && plan.output_view().stride[3] == 4 &&
				        plan.result().bytes == 64);
				require(!gpu::fft::Plan::make(desc, Limits{}, View{{1, 8, 8, 7}}));
				Bindings regions{};
				for (U i = 0; i < 6; i++)
					regions[i] = {i, 0, plan.lifetime(Slot(i)).bytes};
				regions[1].buffer = regions[0].buffer;
				require(plan.validate(regions, {}).has_value());
				const auto row = 2 * (n / 2 + 1) + 2;
				Words in(2uz * row, 0xdeadbeefu);
				for (unsigned i = 0; i < 2; i++)
					for (unsigned j = 0; j < n; j++)
						in[i * row + j] = std::bit_cast<unsigned>(float(100 * i + 3 * j) - 1.5f);
				auto out = s.run({dir / "fft_exchange.spv", 64, pair, gpu::Format{}.field()}, in, in.size(), 2 * n);
				for (unsigned i = 0; i < 2; i++)
					for (unsigned j = 0; j < row; j++)
					{
						const auto k = i * row + j;
						const auto ref = j < n ? in[k] : 0xcdcdcdcdu;
						s.check({"fft-io", "padded", Rule::category}, k, ref, out[k], ref);
					}
			}
		}
		void local(Suite& s, const Path& dir)
		{
			const auto pair = gpu::Format{gpu::Layout::std430, 2}.field();
			for (unsigned n : {1u, 7u, 16u, 63u, 64u, 65u, 1024u})
				for (auto sign : signs)
				{
					auto x = signal<float>(n, sign);
					std::vector<C<double>> a(n), ref(n);
					Words in;
					auto append = [&](C<float> v)
					{
						in.push_back(std::bit_cast<unsigned>(v.real));
						in.push_back(std::bit_cast<unsigned>(v.imaginary));
					};
					for (unsigned i = 0; i < n; i++)
					{
						append(x[i]);
						a[i] = {x[i].real, x[i].imaginary};
					}
					for (unsigned i = 0; i < n; i++)
					{
						const double theta = (sign == spectral::Direction::forward ? -2 : 2) * std::numbers::pi * i / n;
						append({float(std::cos(theta)), float(std::sin(theta))});
					}
					dft<double>(a, ref, sign, Normalization::none).value();
					auto out = s.run({dir / "fft_local.spv", 64, pair, pair}, in, 2uz * n, n);
					for (unsigned i = 0; i < n; i++)
					{
						for (unsigned part = 0; part < 2; part++)
						{
							auto value = part ? ref[i].imaginary : ref[i].real;
							const auto k = 2 * i + part;
							s.check({"fft-local", "stockham", Rule::numeric, 2.e-6 * std::sqrt(double(n)), 2.e-5}, k,
							        value, std::bit_cast<float>(out[k]), value);
						}
					}
				}
		}
		void checked_half(Suite& s, const Path& dir)
		{
			using namespace gpu::fft;
			const auto ctx = s.host.context();
			for (U n : {7u, 8u})
			{
				Description d{{n, 3, 2}, 2, {Transform::c2r, spectral::Direction::inverse}};
				auto plan = Plan::make(d, ctx.caps).value();
				Words in(plan.lifetime(Slot::input).bytes / 4);
				auto pitch = n / 2 + 1;
				auto check = [&](U k, float val, U flag)
				{
					in.at(k) = std::bit_cast<U>(val);
					auto bad = device::execute(ctx, dir, plan, in);
					require(bad.status == flag && std::ranges::all_of(bad.result,
					                                                  [](auto word)
					                                                  {
																		  return word == 0xcdcdcdcdu;
																	  }),
					        "checked C2R must not publish");
					in.at(k) = 0;
				};
				check(1, 1, 2);
				check(2 * pitch, 1, 2);
				check(2 * pitch * 6 + 1, 1, 2);
				if (n % 2 == 0)
				{
					check(n + 1, 1, 2);
					check(2 * pitch + n, 1, 2);
				}
				check(2, std::numeric_limits<float>::infinity(), 1);
				in[0] = std::bit_cast<U>(1.f);
				in[2uz * pitch * 6] = std::bit_cast<U>(-1.f);
				d.trusted_half = true;
				auto trusted = Plan::make(d, ctx.caps).value();
				auto valid = device::execute(ctx, dir, plan, in);
				auto fast = device::execute(ctx, dir, trusted, in);
				require(!valid.status && !fast.status && valid.result == fast.result, "trusted spectrum");
				for (U j = 0; j < 12 * n; j++)
					require(std::abs(std::bit_cast<float>(valid.result[j]) -
					                 (j < 6 * n ? 1.f : -1.f) / static_cast<float>(6 * n)) < 1.e-6f,
					        "independent real batches");
				s.check({"fft-checked", "hermitian", Rule::numeric}, n, 0, valid.status, 0);
			}
		}
		void fused(Suite& s, const Path& dir)
		{
			using namespace gpu::fft;
			const auto ctx = s.host.context();
			if (ctx.caps.group_width >= 256)
				std::cout << "fft-lanes\t256\n";
			// Include a partially occupied tile, a late invalid workgroup and
			// a prime with padding. No earlier group may publish a valid prefix.
			for (auto shape : {std::array{1u, 1u, 1u}, std::array{63u, 1u, 1u}, std::array{1024u, 1u, 1u},
			                   std::array{1920u, 5u, 1u}, std::array{1009u, 9u, 1u}, std::array{65536u, 1u, 1u}})
			{
				Description desc{shape};
				auto plan = Plan::make(desc, ctx.caps).value();
				Words in(plan.lifetime(Slot::input).bytes / 4);
				in.back() = std::bit_cast<U>(std::numeric_limits<float>::quiet_NaN());
				auto bad = device::execute(ctx, dir, plan, in);
				require(bad.status == 1 && std::ranges::all_of(bad.result,
				                                               [](auto x)
				                                               {
																   return x == 0xcdcdcdcdu;
															   }),
				        "invalid fused input published");
				in.back() = 0;
				in[0] = std::bit_cast<U>(1.f);
				for (auto mode : {device::BlockMode::generic, device::BlockMode::specialized})
				{
					auto run = device::execute(ctx, dir, plan, in, 2, false, false, mode);
					require(!run.status, "stale error");
					for (std::size_t i = 0; i < run.result.size(); ++i)
						require(std::abs(std::bit_cast<float>(run.result[i]) - (i % 2 ? 0.f : 1.f)) < 2.e-6f,
						        "fused impulse");
				}
				for (const auto& pass : plan.passes())
					if (pass.workgroup_size == 256)
						std::cout << "dispatch\t"
						          << (dir / (pass.kernel == Kernel::short_line ? "fft_short.spv" : "fft_wide.spv"))
						                 .lexically_relative(s.root)
						                 .generic_string()
						          << '\t' << pass.params.groups * 256 << "\t256\n";
				s.check({"fft-checked", "fused", Rule::numeric}, shape[0], 0, 0, 0);
			}
			for (U n : {1u, 64u, 2048u, 65536u})
			{
				Description desc{{n, 1, 1}, 1, {Transform::c2r, spectral::Direction::inverse}};
				auto plan = Plan::make(desc, ctx.caps).value();
				Words in(plan.lifetime(Slot::input).bytes / 4);
				in.back() = std::bit_cast<U>(1.f);
				auto bad = device::execute(ctx, dir, plan, in);
				require(bad.status == 2 && std::ranges::all_of(bad.result,
				                                               [](auto x)
				                                               {
																   return x == 0xcdcdcdcdu;
															   }),
				        "invalid endpoint published");
			}
		}
		void replay(Suite& s, const Path& dir)
		{
			using namespace gpu::fft;
			device::Cleanup live;
			auto ctx = s.host.context();
			const auto alloc = ctx.allocate;
			unsigned allocations = 0;
			ctx.allocate = [&](device::Cleanup&, VkDeviceSize bytes, std::size_t stride, unsigned shift)
			{
				++allocations;
				return alloc(live, bytes, stride, shift);
			};
			auto plan = Plan::make({{256, 1, 1}, 3}, ctx.caps).value();
			for (unsigned instance = 0; instance < 2; instance++)
			{
				Words input(2uz * 256 * 3);
				for (unsigned b = 0; b < 3; b++)
					input[b * 512uz] = std::bit_cast<U>(float(instance * 3 + b + 1));
				auto run = device::execute(ctx, dir, plan, input, 5);
				require(!run.status && allocations == 6 * (instance + 1), "workspace allocation count");
				for (unsigned i = 1; i < 5; i++)
					require(run.timings[i].setup == 0 && run.timings[i].upload == 0, "plan replay cost");
				for (unsigned j = 0; j < 3 * 256; j++)
					require(run.result[2uz * j] == input[j / 256 * 512uz] &&
					            std::bit_cast<float>(run.result[2 * j + 1]) == 0,
					        "workspace isolation");
			}
		}
		void chain(Suite& s, const Path& dir)
		{
			const auto ctx = s.host.context();
			for (unsigned n : {16u, 65u, 4096u})
			{
				gpu::fft::Description desc{{n, 1, 1}};
				desc.fuse_io = false;
				auto plan = gpu::fft::Plan::make(desc, ctx.caps).value();
				Words in(2uz * n);
				in[2] = std::bit_cast<unsigned>(1.f);
				auto run = device::execute(ctx, dir, plan, in, 2);
				require(run.status == 0, "FFT chain status");
				auto embedded = device::execute(ctx, dir, plan, in, 1, false, true);
				require(!embedded.status && embedded.dispatches == run.dispatches + 2, "application passes");
				for (std::size_t i = 0; i < run.result.size(); ++i)
					require(std::abs(std::bit_cast<float>(embedded.result[i]) -
					                 .5f * std::bit_cast<float>(run.result[i])) < 1e-6f,
					        "application FFT scale");
				for (auto kernel : {gpu::fft::Kernel::stockham, gpu::fft::Kernel::pack})
				{
					auto it = std::ranges::find(plan.passes(), kernel, &gpu::fft::Pass::kernel);
					require(it != plan.passes().end());
					std::cout << "dispatch\t"
					          << (dir / (kernel == gpu::fft::Kernel::stockham ? "fft_blocks.spv" : "fft_transfer.spv"))
					                 .lexically_relative(s.root)
					                 .generic_string()
					          << '\t' << it->params.groups * 64 << '\t' << 64 << '\n';
				}
				double worst = 0;
				for (unsigned i = 0; i < n; i++)
				{
					const auto t = -2 * std::numbers::pi * i / n;
					const double error = std::hypot(std::bit_cast<float>(run.result[2uz * i]) - std::cos(t),
					                                std::bit_cast<float>(run.result[2 * i + 1]) - std::sin(t));
					require(std::isfinite(error), "FFT finite");
					worst = std::max(worst, error);
				}
				s.check({"fft-chain", "impulse", Rule::residual, 2.e-6}, n, 0, worst, 0);
			}
		}
	} // namespace
	void fourier_cases(Suite& s)
	{
		for (auto variant : {"source", "ir"})
		{
			const auto dir = s.root / "precise-column" / variant;
			exchange(s, dir);
			local(s, dir);
			chain(s, dir);
			checked_half(s, dir);
			fused(s, dir);
			replay(s, dir);
		}
	}
} // namespace gpu_tests
