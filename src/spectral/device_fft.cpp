#include <bit>
#include <numbers>
#include <optional>

#include "almond/math/gpu/fft.hpp"
#include "almond/math/spectral/fft/plan.hpp"
#include "device_factors.hpp"
namespace almond::math::gpu::fft
{
	namespace
	{
		using namespace spectral::fft_detail;
		using C = numbers::Complex<float>;
		constexpr U width = 64;
		constexpr U max_radix = 1024;
		void require(bool valid, NumericError error = NumericError::out_of_range)
		{
			if (!valid)
				throw error;
		}
		auto checked(Bytes x) -> U
		{
			require(x <= UINT32_MAX);
			return static_cast<U>(x);
		}
		auto rounded(Bytes n, Bytes align) -> Bytes
		{
			require(n <= UINT64_MAX - (align - 1));
			return (n + align - 1) & ~(align - 1);
		}
		auto ceiling(U n, U d) -> U
		{
			return (n - 1) / d + 1;
		}
		auto pair(double phase) -> C
		{
			return {float(std::cos(phase)), float(std::sin(phase))};
		}
		auto extent(Description desc, View& view, bool input) -> Bytes
		{
			using enum spectral::Transform;
			auto kind = desc.transform.kind;
			const bool real = input ? kind == r2c : kind == c2r;
			const bool padded = desc.transform.placement == storage::Placement::allow_exact;
			auto [x, y, z] = desc.shape;
			if (kind != c2c && (!real || padded))
				x = checked(Bytes(x / 2 + 1) * (real ? 2 : 1));
			std::array<U, 4> lengths{x, y, z, desc.batch};
			if (view.stride == std::array<U, 4>{})
			{
				view.stride = {1, x, checked(Bytes(x) * y), checked(Bytes(x) * y * z)};
			}
			if (padded && real)
				require(view.stride[0] == 1, NumericError::invalid_argument);
			std::array<U, 4> order{0, 1, 2, 3};
			std::ranges::sort(order,
			                  [&](U a, U b)
			                  {
								  return view.stride[a] < view.stride[b];
							  });
			Bytes size = 1;
			for (auto i : order)
			{
				require(view.stride[i] > 0, NumericError::invalid_argument);
				if (lengths[i] > 1)
				{
					require(view.stride[i] >= size, NumericError::invalid_argument);
					size = checked(size + Bytes(lengths[i] - 1) * view.stride[i]);
				}
			}
			return Bytes(checked(size * (real ? 1 : 2))) * 4;
		}
	} // namespace
	struct Schedule
	{
		Plan& p;
		U total;
		Slot live = Slot::input;
		Bytes live_bytes{};
		Parameters common{};
		auto& life(Slot slot)
		{
			return p.storage_[static_cast<U>(slot)];
		}
		void use(Use u, std::size_t pass)
		{
			auto& record = life(u.slot);
			const bool first = record.first == SIZE_MAX;
			auto previous = Access::write;
			if (!first)
			{
				for (auto b : p.passes_[record.last].bindings)
					if (b.slot == u.slot)
						previous = b.access;
			}
			if (first || previous != Access::read || u.access != Access::read)
				p.edges_.push_back({first ? Edge::external : record.last, pass, u.slot, previous, u.access,
				                    std::max(record.bytes, u.bytes)});
			if (first)
				record.first = pass;
			record.last = pass;
			record.alignment = p.limits_.alignment;
			record.bytes = std::max(record.bytes, u.bytes);
		}
		void emit(Kernel op, U items, Parameters args, Bytes bytes)
		{
			require(items && bytes <= p.limits_.range);
			const auto target = (op == Kernel::store || op == Kernel::identity || op == Kernel::short_line) ?
			                        Slot::output :
			                    live == Slot::ping ? Slot::pong :
			                                         Slot::ping;
			const auto& cap = p.limits_.groups;
			const U groups = op == Kernel::stockham ? items : ceiling(items, width);
			const auto nx = std::min(groups, cap[0]);
			const auto ny = std::min(ceiling(groups, nx), cap[1]);
			const auto nz = ceiling(ceiling(groups, nx), ny);
			require(nz <= cap[2] && Bytes(nx) * ny * nz <= UINT32_MAX);
			args.op = static_cast<U>(op);
			args.groups = groups;
			args.gx = nx;
			args.gy = ny;
			const auto status = (op == Kernel::reset || op == Kernel::identity || op == Kernel::short_line) ?
			                        Access::write :
			                    op == Kernel::pack ? Access::read_write :
			                                         Access::read;
			Pass pass{op,
			          {nx, ny, nz},
			          {{{live, Access::read, live_bytes},
			            {target, Access::write, bytes},
			            {Slot::tables, Access::read, 0},
			            {Slot::status, status, 4}}},
			          args};
			if (op == Kernel::short_line || (op == Kernel::stockham && args.radix > max_radix))
				pass.workgroup_size = 256;
			p.passes_.push_back(pass);
			if (op != Kernel::reset)
			{
				live = target;
				live_bytes = bytes;
			}
		}
		auto reserve_table(U n) -> U
		{
			const auto base = checked(p.tables_.size());
			const auto end = checked(Bytes(base) + n);
			require(Bytes(end) * 8 <= p.limits_.range);
			p.tables_.resize(end);
			return base;
		}
		// Each nibble selects one register butterfly. More than four stages
		// use the generic local transform, as do pipelines without specialization.
		static void tile(Parameters& a)
		{
			U left = a.radix, stages = 0, bits = 0, smallest = 9;
			for (U r : {8u, 7u, 6u, 5u, 4u, 9u, 3u, 2u})
				// Prefer 4 x 4 to 8 x 2, and 6 x 6 to 4 x 3 x 3.
				while (left % r == 0 && !(r == 8 && left == 16))
				{
					left /= r;
					smallest = std::min(smallest, r);
					if (stages < 4)
						bits |= r << (4 * stages);
					++stages;
				}
			a.aux = stages <= 4 && left == 1 ? bits : 0;
			a.reserved = 1;
			// Group neighboring columns, limiting both inactive lanes and shared memory.
			if (a.aux)
				a.reserved = std::max(1u, width / (a.radix / smallest));
			if (a.radix >= 128 && std::has_single_bit(a.radix) && (a.stride > 1 || a.length > a.radix))
				a.reserved = max_radix / a.radix;
			if (a.radix > max_radix)
			{
				// Interior stages exchange in place. Put the widest butterflies
				// there so the entire read set fits in one 256-lane group.
				std::array<U, 4> order{};
				if (!a.aux)
					return;
				for (U i = 0; i < stages; i++)
					order[i] = (bits >> (4 * i)) & 15;
				std::ranges::sort(order, std::greater<>{});
				std::swap(order[0], order[stages - 2]);
				for (U i = 1; i + 1 < stages; ++i)
					if (a.radix / order[i] > 256)
					{
						a.aux = 0;
						return;
					}
				a.aux = order[0] | (order[1] << 4) | (order[2] << 8) | (order[3] << 12);
				a.reserved = 1;
			}
		}
		void phases(U n, U count, U stride, bool inverse, std::optional<U> multiplier = {})
		{
			U limit = stride == 1 ? p.limits_.contiguous : p.limits_.strided;
			// A single compact real line has no neighboring rows to run in
			// parallel. Split its half-size FFT even when one group could hold it.
			if (p.desc_.balanced && (common.flags & 4096u) && n <= limit && p.limits_.strided >= 7)
				limit = std::min(limit, max_radix / 2);
			if (limit > max_radix)
			{
				Parameters candidate{};
				candidate.radix = n;
				if (n > max_radix && n <= limit)
					tile(candidate);
				if (!candidate.aux)
					limit = max_radix;
			}
			if (stride > 1 && p.desc_.balanced && n >= 512 && n <= max_radix && std::has_single_bit(n))
				limit = std::min(limit, 64u);
			auto parts = split(n, limit, p.limits_.strided, p.desc_.balanced);
			require(parts.has_value(), NumericError::unavailable);
			// Bound the transverse stride when both parts would span a full workgroup.
			if (p.desc_.balanced && std::has_single_bit(n) && parts->count == 2 && parts->lengths[0] >= 512 &&
			    parts->lengths[1] >= 512)
			{
				parts->count = 3;
				parts->lengths[0] = n / 4096;
				parts->lengths[1] = 64;
				parts->lengths[2] = 64;
			}
			Parameters a = common;
			a.length = n;
			a.stride = stride;
			a.previous = 1;
			a.count = count;
			a.root = reserve_table(n);
			const double step = (inverse ? 2. : -2.) * std::numbers::pi / double(n);
			for (U j = 0; j < n; j++)
				p.tables_[a.root + j] = pair(step * double(j));
			for (std::size_t k = 0; k < parts->count; k++)
			{
				a.radix = checked(parts->lengths[k]);
				// The two convolution FFTs have opposite signs irrespective of the outer transform.
				if (inverse)
					a.flags |= 32u;
				if (multiplier && k == 0)
				{
					a.flags |= 64u;
					a.padded = *multiplier;
				}
				else
					a.flags &= ~64u;
				tile(a);
				if (a.previous != 1 && !p.desc_.fuse_phase)
					emit(Kernel::phase, count, a, Bytes(count) * 8);
				emit(Kernel::stockham, ceiling(count / a.radix, a.reserved), a, Bytes(count) * 8);
				a.previous *= a.radix;
			}
		}
		void blue(U n, U stride, bool inverse)
		{
			const auto m = padding(n, p.limits_.range / 8 / (total / n));
			require(m.has_value());
			Parameters a = common;
			a.padded = checked(*m);
			a.length = n;
			a.stride = stride;
			a.count = checked(Bytes(total / n) * a.padded);
			a.aux = reserve_table(n);
			a.root = reserve_table(a.padded);
			using D = numbers::Complex<double>;
			std::vector<D> chirp(a.padded), spectrum(a.padded);
			const auto theta = (inverse ? 1. : -1.) * std::numbers::pi / double(n);
			for (U j = 0; j < n; j++)
			{
				const auto phase = theta * double((Bytes(j) * j) % (Bytes(n) * 2));
				p.tables_[a.aux + j] = pair(phase);
				chirp[j] = {std::cos(phase), -std::sin(phase)};
				if (j)
					chirp[a.padded - j] = chirp[j];
			}
			auto plan = spectral::Plan<double>::make(a.padded);
			require(plan.has_value());
			std::vector<D> scratch(plan->scratch_size());
			require(plan->execute(chirp, spectrum, scratch).has_value());
			for (U j = 0; j < a.padded; j++)
			{
				const auto v = spectrum[j] * (1. / double(a.padded));
				p.tables_[a.root + j] = {float(v.real), float(v.imaginary)};
			}
			const bool merge = p.desc_.fuse_phase && total >= 8192 && a.padded <= p.limits_.contiguous;
			if (!merge)
				emit(Kernel::prepare_chirp, a.count, a, Bytes(a.count) * 8);
			const auto first = p.passes_.size();
			phases(a.padded, a.count, 1, false);
			// The inverse transform reads each frequency exactly once. Apply the
			// chirp spectrum on that load instead of materializing another buffer.
			if (!p.desc_.fuse_phase)
				emit(Kernel::multiply, a.count, a, Bytes(a.count) * 8);
			phases(a.padded, a.count, 1, true, p.desc_.fuse_phase ? std::optional{a.root} : std::nullopt);
			a.count = total;
			if (merge)
			{
				// Map directly between an unpadded line and its convolution FFT.
				auto attach = [&](Pass& pass, U flag)
				{
					pass.params.flags |= flag;
					pass.params.sx = n;
					pass.params.sy = stride;
					pass.params.sz = a.aux;
				};
				attach(p.passes_[first], 1024u);
				attach(p.passes_.back(), 2048u);
				live_bytes = Bytes(total) * 8;
				p.passes_.back().bindings[1].bytes = live_bytes;
			}
			else
				emit(Kernel::extract, total, a, Bytes(total) * 8);
		}
		void build()
		{
			const auto& desc = p.desc_;
			const auto opts = desc.transform;
			const auto& l = p.limits_;
			require(l.group_width >= width && l.local_bytes >= max_radix * 16 && l.bindings >= 4 &&
			            l.push_bytes >= sizeof(Parameters) && l.contiguous >= 2 && l.strided >= 2 &&
			            std::has_single_bit(l.alignment) && l.groups[0] && l.groups[1] && l.groups[2],
			        NumericError::unavailable);
			require(desc.batch && std::isfinite(desc.tolerance) && desc.tolerance >= 0, NumericError::invalid_argument);
			auto [x, y, z] = desc.shape;
			require(x && y && z, NumericError::zero_length);
			const auto points = checked(Bytes(checked(Bytes(x) * y)) * z);
			total = checked(Bytes(points) * desc.batch);
			require(Bytes(total) * 8 <= l.range && total <= UINT32_MAX / 2);
			auto key = spectral::Layout<float, 3>::make({x, y, z}, Index<3>{2, 1, 0}, opts);
			require(key.has_value(), NumericError::invalid_argument);
			live_bytes = extent(desc, p.input_, true);
			auto out = extent(desc, p.output_, false);
			require(live_bytes <= l.range && out <= l.range);
			auto& a = common;
			a.x = x;
			a.y = y;
			a.z = z;
			a.count = total;
			const bool inverse = opts.direction == spectral::Direction::inverse;
			a.flags = U(opts.kind) | (inverse ? 4u : 0u) | (desc.trusted_half ? 8u : 0u) | (desc.fuse_phase ? 16u : 0u);
			a.scale = std::bit_cast<U>(key->scale());
			a.tolerance = std::bit_cast<U>(desc.tolerance);
			auto set = [&](View v)
			{
				a.sx = v.stride[0];
				a.sy = v.stride[1];
				a.sz = v.stride[2];
				a.sb = v.stride[3];
			};
			const auto logical = total;
			auto dense = [&](View v, U pitch)
			{
				return v.stride == std::array<U, 4>{1, pitch, pitch * y, pitch * y * z};
			};
			const auto pitch = x / 2 + 1;
			const auto lines = logical / x;
			const auto paired = x * ceiling(lines, 2);
			const auto half = pitch * lines;
			// Do not mix independent batches. An odd final row gets a zero partner.
			const bool forward = opts.kind == spectral::Transform::r2c;
			if (desc.fuse_io && x > 1 && lines == 1 && x <= std::min(max_radix, l.contiguous) && l.group_width >= 256 &&
			    smooth(x) && dense(p.input_, opts.kind == spectral::Transform::c2r ? pitch : x) &&
			    dense(p.output_, forward ? pitch : x))
			{
				Parameters local = a;
				local.length = local.radix = x;
				local.stride = local.previous = 1;
				if (inverse)
					local.flags |= 32u;
				tile(local);
				bool fits = local.aux != 0;
				for (U code = local.aux; code; code >>= 4)
					fits = fits && x / (code & 15u) <= 256;
				if (fits)
				{
					reserve_table(x);
					const double step = (inverse ? 2. : -2.) * std::numbers::pi / double(x);
					for (U k = 0; k < x; ++k)
						p.tables_[k] = pair(step * k);
					emit(Kernel::short_line, 1, local, out);
					finish();
					return;
				}
			}
			if (desc.compact_real && opts.kind != spectral::Transform::c2c && lines == 1 && x >= 2048 && !(x % 2) &&
			    smooth(x) && dense(p.input_, forward ? x : pitch) && dense(p.output_, forward ? pitch : x))
			{
				a.flags |= 4096u;
				a.root = reserve_table(pitch);
				const double step = (inverse ? 2. : -2.) * std::numbers::pi / double(x);
				for (U k = 0; k < pitch; ++k)
					p.tables_[a.root + k] = pair(step * k);
				a.count = x / 2;
				emit(Kernel::reset, 1, a, 4);
				emit(Kernel::pack, a.count, a, Bytes(a.count) * 8);
				phases(x / 2, a.count, 1, inverse);
				if (forward)
					++a.count;
				emit(Kernel::store, a.count, a, out);
				finish();
				return;
			}
			const bool compact = desc.compact_real && opts.kind != spectral::Transform::c2c && x >= 8 && y * z > 1 &&
			                     (desc.batch == 1 || (y * z) % 2 == 0) && dense(p.input_, forward ? x : pitch) &&
			                     dense(p.output_, forward ? pitch : x);
			if (compact)
			{
				a.flags |= 128u;
				a.aux = logical;
				total = forward ? paired : half;
			}
			set(p.input_);
			if (logical == 1 && desc.fuse_io)
			{
				emit(Kernel::identity, 1, a, out);
				finish();
				return;
			}
			emit(Kernel::reset, 1, a, 4);
			a.count = total;
			emit(Kernel::pack, total, a, Bytes(total) * 8);
			auto axis = [&](U n, U step)
			{
				if (n == 1)
					return;
				auto permute = desc.transpose && step > 1;
				auto transpose = [&](U rows, U columns)
				{
					auto params = a;
					params.length = rows;
					params.stride = columns;
					emit(Kernel::transpose, total, params, Bytes(total) * 8);
				};
				if (permute)
					transpose(n, step);
				const auto stride = permute ? 1u : step;
				if (smooth(n))
					phases(n, total, stride, inverse);
				else
					blue(n, stride, inverse);
				if (permute)
					transpose(step, n);
			};
			// The complex packing joins two spatial rows. Separate them before
			// transforming y/z on the way out and after y/z on the way back.
			if (!compact || forward)
				axis(x, 1);
			auto convert = [&](U count)
			{
				total = count;
				a.count = total;
				emit(Kernel::real_rows, total, a, Bytes(total) * 8);
			};
			if (compact && forward)
				convert(half);
			const U step = compact ? pitch : x;
			axis(y, step);
			axis(z, step * y);
			if (compact && !forward)
			{
				convert(paired);
				axis(x, 1);
			}
			set(p.output_);
			a.count = total;
			a.aux = logical;
			emit(Kernel::store, total, a, out);
			auto& passes = p.passes_;
			// A separate dispatch between validation and publication is essential:
			// no workgroup may commit until every input has been checked.
			if (desc.fuse_io && logical >= 4096 && opts.kind == spectral::Transform::c2c && dense(p.input_, x) &&
			    dense(p.output_, x) && passes.size() >= 5 && passes[2].kernel == Kernel::stockham &&
			    passes[passes.size() - 2].kernel == Kernel::stockham)
			{
				auto& first = passes[2];
				first.params.flags |= 256u;
				first.bindings[0] = passes[1].bindings[0];
				first.bindings[3].access = Access::read_write;
				passes[0].bindings[1].slot = first.bindings[1].slot;
				auto& last = passes[passes.size() - 2];
				last.params.flags |= 512u;
				last.bindings[1] = passes.back().bindings[1];
				passes.pop_back();
				passes.erase(passes.begin() + 1);
			}
			finish();
		}
		void finish()
		{
			const auto& l = p.limits_;
			if (p.tables_.empty())
				p.tables_.push_back(C{1.f});
			for (std::size_t i = 0; i < p.passes_.size(); ++i)
			{
				auto& pass = p.passes_[i];
				pass.bindings[2].bytes = Bytes(p.tables_.size()) * 8;
				for (auto u : pass.bindings)
					use(u, i);
			}
			for (auto slot : {Slot::ping, Slot::pong, Slot::status})
			{
				auto& region = life(slot);
				if (!region.bytes)
					continue;
				region.offset = rounded(p.workspace_, l.alignment);
				require(region.bytes <= UINT64_MAX - region.offset);
				p.workspace_ = region.offset + region.bytes;
			}
			for (auto slot : {Slot::output, Slot::status})
			{
				const auto& region = life(slot);
				p.edges_.push_back({region.last, Edge::external, slot,
				                    slot == Slot::status ? Access::read_write : Access::write, Access::read,
				                    region.bytes});
			}
		}
	};
	auto Plan::make(Description desc, Limits limits, View input, View output, Bytes budget)
		-> std::expected<Plan, NumericError>
	{
		Plan plan;
		plan.desc_ = desc;
		limits.contiguous = std::min(limits.contiguous, limits.group_width >= 256 ? 2048u : max_radix);
		limits.strided = std::min(limits.strided, max_radix);
		plan.limits_ = limits;
		plan.input_ = input;
		plan.output_ = output;
		try
		{
			Schedule{plan, 0}.build();
			if (plan.workspace_ > budget)
				return std::unexpected(NumericError::out_of_range);
		}
		catch (NumericError e)
		{
			return std::unexpected(e);
		}
		catch (const std::bad_alloc&)
		{
			return std::unexpected(NumericError::unavailable);
		}
		return plan;
	}
	auto Plan::validate(const Bindings& bindings, const Limits& limits) const noexcept
		-> std::expected<void, NumericError>
	{
		auto current = limits;
		current.contiguous = std::min(current.contiguous, current.group_width >= 256 ? 2048u : max_radix);
		current.strided = std::min(current.strided, max_radix);
		if (current != limits_ || passes_.empty())
			return std::unexpected(NumericError::unavailable);
		for (std::size_t i = 0; i < storage_.size(); i++)
		{
			auto a = bindings[i];
			const auto n = storage_[i].bytes;
			if (!n)
				continue;
			if (a.offset % limits_.alignment || a.bytes < n || a.offset > UINT64_MAX - a.bytes)
				return std::unexpected(NumericError::out_of_range);
			for (std::size_t j = 0; j < i; j++)
			{
				auto b = bindings[j];
				const auto m = storage_[j].bytes;
				if (!m || a.buffer != b.buffer || a.offset + n <= b.offset || b.offset + m <= a.offset)
					continue;
				if (j != 0 || i != 1 || a.offset != b.offset || n != m ||
				    desc_.transform.placement != storage::Placement::allow_exact)
					return std::unexpected(NumericError::invalid_argument);
				const bool real = desc_.transform.kind != spectral::Transform::c2c;
				for (unsigned k = 0; k < 4; k++)
				{
					Bytes x = input_.stride[k], y = output_.stride[k];
					if (real && k > 0)
						(desc_.transform.kind == spectral::Transform::r2c ? y : x) *= 2;
					if (x != y)
						return std::unexpected(NumericError::invalid_argument);
				}
			}
		}
		return {};
	}
} // namespace almond::math::gpu::fft
