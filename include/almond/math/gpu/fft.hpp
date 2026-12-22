#pragma once
#include <array>
#include <cstdint>
#include <vector>

#include "almond/math/spectral/fft/layout.hpp"
namespace almond::math::gpu::fft
{
	using U = std::uint32_t;
	using Bytes = std::uint64_t;
	/// The first dimension is fastest. All three axes are transformed, use 1 for missing axes.
	struct Description
	{
		std::array<U, 3> shape{1, 1, 1};
		U batch{1};
		spectral::Options transform{};
		bool trusted_half{}, transpose{}, balanced{true}, fuse_phase{true};
		float tolerance{0};
		/// Pair adjacent real rows within a transform and carry only the half spectrum across axes.
		bool compact_real{true};
		/// Keep pack and store separate when an application wants to reuse these passes.
		bool fuse_io{true};
	};
	struct Limits
	{
		std::array<U, 3> groups{65535, 65535, 65535};
		U group_width{64}, local_bytes{16384}, bindings{4}, push_bytes{128};
		U contiguous{1024}, strided{1024};
		Bytes range{1u << 27}, alignment{16};
		std::array<std::uint8_t, 16> device{};
		auto operator==(const Limits&) const -> bool = default;
	};
	/// Strides in logical elements (one FP32 or a pair), offsets and capacities in bytes.
	struct View
	{
		std::array<U, 4> stride{};
	};
	enum class Slot : U
	{
		input,
		output,
		ping,
		pong,
		tables,
		status
	};
	enum class Kernel : U
	{
		reset,
		pack,
		stockham,
		phase,
		prepare_chirp,
		multiply,
		extract,
		transpose,
		store,
		real_rows,
		identity,
		short_line
	};
	enum class Access : U
	{
		read,
		write,
		read_write
	};
	struct Use
	{
		Slot slot;
		Access access;
		Bytes bytes;
	};
	struct Range
	{
		U buffer{};
		Bytes offset{}, bytes{};
	};
	using Bindings = std::array<Range, 6>;
	struct Lifetime
	{
		Bytes bytes{}, alignment{}, offset{};
		std::size_t first{SIZE_MAX}, last{};
	};
	struct Edge
	{
		static constexpr auto external = SIZE_MAX;
		std::size_t from, to;
		Slot slot;
		Access before, after;
		Bytes bytes;
	};
	/// ABI between the application and Slang. Offsets in the table are complex pair indices.
	struct Parameters
	{
		U op{}, count{}, length{}, stride{};
		U previous{}, radix{}, base{}, groups{};
		U x{}, y{}, z{}, flags{};
		U sx{}, sy{}, sz{}, sb{};
		U root{}, aux{}, padded{}, reserved{};
		U gx{}, gy{}, scale{}, tolerance{};
	};
	static_assert(sizeof(Parameters) == 96);
	struct Pass
	{
		Kernel kernel;
		std::array<U, 3> grid;
		std::array<Use, 4> bindings;
		Parameters params;
		U workgroup_size{64};

		/// IDs 0..4 for fft_transfer. Shape and real packing are invariant across an axis sequence.
		[[nodiscard]] constexpr auto transfer_constants() const noexcept -> std::array<U, 5>
		{
			return {params.op, params.x, params.y, params.z, params.flags & (3u | 8u | 128u | 4096u)};
		}
		/// Optional uint32 specialization constants for Stockham and short_line, IDs 0..6.
		/// Pipeline cache keys must include the complete tuple. Tables remain per dispatch.
		[[nodiscard]] constexpr auto block_constants() const noexcept -> std::array<U, 7>
		{
			return {params.length,
			        params.radix,
			        params.previous,
			        params.stride,
			        kernel == Kernel::short_line ? params.flags : params.flags & (112u | 0xf00u),
			        params.aux,
			        params.reserved};
		}
	};
	struct Schedule;
	class Plan
	{
	public:
		[[nodiscard]] static auto make(Description desc, Limits limits, View input = {}, View output = {},
		                               Bytes budget = UINT64_MAX) -> std::expected<Plan, NumericError>;
		[[nodiscard]] auto validate(const Bindings& bindings, const Limits& limits) const noexcept
			-> std::expected<void, NumericError>;
		[[nodiscard]] auto passes() const& noexcept -> std::span<const Pass>
		{
			return passes_;
		}
		[[nodiscard]] auto dependencies() const& noexcept -> std::span<const Edge>
		{
			return edges_;
		}
		[[nodiscard]] auto tables() const& noexcept -> std::span<const numbers::Complex<float>>
		{
			return tables_;
		}
		auto passes() const&& = delete;
		auto dependencies() const&& = delete;
		auto tables() const&& = delete;
		[[nodiscard]] auto lifetime(Slot s) const noexcept
		{
			return storage_[static_cast<U>(s)];
		}
		[[nodiscard]] auto workspace_bytes() const noexcept
		{
			return workspace_;
		}
		[[nodiscard]] auto result() const noexcept -> Use
		{
			return {Slot::output, Access::write, lifetime(Slot::output).bytes};
		}
		[[nodiscard]] auto description() const noexcept
		{
			return desc_;
		}
		[[nodiscard]] auto input_view() const noexcept
		{
			return input_;
		}
		[[nodiscard]] auto output_view() const noexcept
		{
			return output_;
		}

	private:
		friend struct Schedule;
		Plan() = default;
		Description desc_;
		Limits limits_;
		View input_, output_;
		std::array<Lifetime, 6> storage_{};
		std::vector<Pass> passes_;
		std::vector<Edge> edges_;
		std::vector<numbers::Complex<float>> tables_;
		Bytes workspace_{};
	};
} // namespace almond::math::gpu::fft
