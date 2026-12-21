#include <bit>
#include <numbers>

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
		void use(Use u)
		{
			const auto pass = p.passes_.size();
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
			const auto target = op == Kernel::store ? Slot::output : live == Slot::ping ? Slot::pong : Slot::ping;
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
			const auto status = op == Kernel::reset ? Access::write :
			                    op == Kernel::pack  ? Access::read_write :
			                                          Access::read;
			Pass pass{op,
			          {nx, ny, nz},
			          {{{live, Access::read, live_bytes},
			            {target, Access::write, bytes},
			            {Slot::tables, Access::read, 0},
			            {Slot::status, status, 4}}},
			          args};
			for (auto u : pass.bindings)
				use(u);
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
		void phases(U n, U count, U stride, bool inverse)
		{
			auto parts =
				split(n, stride == 1 ? p.limits_.contiguous : p.limits_.strided, p.limits_.strided, p.desc_.balanced);
			require(parts.has_value(), NumericError::unavailable);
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
				if (a.previous != 1 && !p.desc_.fuse_phase)
					emit(Kernel::phase, count, a, Bytes(count) * 8);
				emit(Kernel::stockham, count / a.radix, a, Bytes(count) * 8);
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
			emit(Kernel::prepare_chirp, a.count, a, Bytes(a.count) * 8);
			phases(a.padded, a.count, 1, false);
			emit(Kernel::multiply, a.count, a, Bytes(a.count) * 8);
			phases(a.padded, a.count, 1, true);
			a.count = total;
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
			set(p.input_);
			emit(Kernel::reset, 1, a, 4);
			emit(Kernel::pack, total, a, Bytes(total) * 8);
			U step = 1;
			for (auto n : desc.shape)
			{
				if (n == 1)
					continue;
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
				step *= n;
			}
			if (p.tables_.empty())
				p.tables_.push_back(C{1.f});
			set(p.output_);
			emit(Kernel::store, total, a, out);
			const auto bytes = Bytes(p.tables_.size()) * 8;
			life(Slot::tables).bytes = bytes;
			for (auto& pass : p.passes_)
				pass.bindings[2].bytes = bytes;
			for (auto& barrier : p.edges_)
				if (barrier.slot == Slot::tables)
					barrier.bytes = bytes;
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
		limits.contiguous = std::min(limits.contiguous, max_radix);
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
		current.contiguous = std::min(current.contiguous, max_radix);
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
