#pragma once

#include <limits>
#include <string_view>

#include "almond/math/gpu/layout.hpp"

namespace almond::math::gpu::gs
{
	inline constexpr std::uint32_t schema_version = 1;
	enum class Record
	{
		identity,
		disc,
		motion,
		appearance,
		gradient,
		factor4,
		conditional,
		projected,
		covariance3,
		covariance2,
		particle,
		sample,
		view
	};
	enum class Axes
	{
		xyz_time_direction,
		direction_time_xyz
	};
	struct Schema
	{
		std::uint32_t version = schema_version;
		Axes axes = Axes::xyz_time_direction;
		Major major = Major::column;
		constexpr auto operator==(const Schema&) const -> bool = default;
	};
	enum class Error
	{
		version,
		axes,
		layout,
		limit,
		overflow,
		alignment,
		range,
		overlap
	};
	/// Physical layout is independent of CPU object representation. See gs/records.slang.
	inline auto field(Record kind, Major order = Major::column) -> Field
	{
		constexpr auto storage = Layout::std430;
		const auto f = Format{}.field(), u = Format{}.field(Scalar::uint);
		const auto v = Format{storage, 4}.field(), m = Format{storage, 4, 4, order}.field();
		const auto key = record(storage, {u, u, u, u});
		const auto screen = record(storage, {f, f, f});
		switch (kind)
		{
			case Record::identity:
				return key;
			case Record::disc:
				return record(storage, {v, v, v});
			case Record::motion:
				return record(storage, {v, v});
			// Slang lowers a fixed array member through a wrapper containing
			// the SPIR-V array at offset zero. Preserve both levels for reflection.
			case Record::appearance:
				return record(storage, {record(storage, {array(v, storage, 12)})});
			case Record::gradient:
				return record(storage, {v, record(storage, {array(v, storage, 3)})});
			case Record::factor4:
				return record(storage, {m});
			case Record::conditional:
				return record(storage, {m, m});
			case Record::projected:
				return record(storage, {screen, f, v});
			case Record::covariance3:
				return record(storage, {f, f, f, f, f, f});
			case Record::covariance2:
				return screen;
			case Record::particle:
				return record(storage, {key, v, v, v});
			case Record::sample:
			case Record::view:
				return record(storage, {key, v, v});
		}
		return {};
	}
	inline auto validate(Record kind, Schema supplied, Major order, std::size_t stride) -> std::expected<void, Error>
	{
		if (supplied.version != schema_version)
			return std::unexpected(Error::version);
		if (supplied.axes != Axes::xyz_time_direction)
			return std::unexpected(Error::axes);
		const auto format = array(field(kind, order), Layout::std430);
		if (!stride || supplied.major != order || stride != format.array_stride)
			return std::unexpected(Error::layout);
		return {};
	}

	struct alignas(16) Identity
	{
		std::uint32_t version = schema_version, id{}, generation{}, active = 1;
	};
	struct alignas(16) Particle
	{
		Identity key;
		Float4 center_alpha, velocity_time, dc;
	};
	struct alignas(16) Sample
	{
		Identity key;
		Float4 center_alpha, dc;
	};
	struct alignas(16) ViewSample
	{
		Identity key;
		Float4 pixel_depth_alpha, premultiplied;
	};
	/// Camera = position XYZ and common signed focal length. Parallel optical axes along +Z.
	struct alignas(16) Parameters
	{
		std::uint32_t count, generation;
		float time;
		std::uint32_t eye;
		Float4 camera;
	};
	static_assert(sizeof(Identity) == 16 && sizeof(Particle) == 64 && sizeof(Sample) == 48 && sizeof(ViewSample) == 48);
	static_assert(sizeof(Parameters) == 32 && offsetof(Parameters, camera) == 16 && offsetof(Particle, dc) == 48);

	enum class Slot : unsigned
	{
		input,
		scratch,
		output
	};
	struct Failure
	{
		Slot slot;
		Error reason;
	};
	struct Limits
	{
		std::uint64_t storage_range, alignment;
		std::uint32_t groups_x, lanes, bindings, push_bytes;
	};
	struct Range
	{
		std::uint32_t buffer;
		std::uint64_t offset, capacity;
	};
	struct Pass
	{
		std::string_view program;
		Slot read, write;
		unsigned lanes, groups, tail, eye;
		// Zero-based producer bitmask. The two eyes write disjoint ranges.
		unsigned dependencies;
	};
	struct Plan
	{
		std::array<std::uint64_t, 3> bytes{};
		std::array<Pass, 3> passes{};
		unsigned count{};
		constexpr auto validate(const std::array<Range, 3>& bindings, Limits limits) const
			-> std::expected<void, Failure>
		{
			for (unsigned i = 0; i < 3 && count; ++i)
			{
				auto r = bindings[i];
				auto slot = static_cast<Slot>(i);
				if (!limits.alignment || r.offset % limits.alignment || r.offset % 16)
					return std::unexpected(Failure{slot, Error::alignment});
				if (r.offset > r.capacity || bytes[i] > r.capacity - r.offset || bytes[i] > limits.storage_range)
					return std::unexpected(Failure{slot, Error::range});
				for (unsigned j = 0; j < i; ++j)
					if (r.buffer == bindings[j].buffer && r.offset < bindings[j].offset + bytes[j] &&
					    bindings[j].offset < r.offset + bytes[i])
						return std::unexpected(Failure{slot, Error::overlap});
			}
			return {};
		}
	};
	/// One time sample shared by two projections. No resources are created or owned.
	constexpr auto plan(std::uint64_t n, Limits caps) -> std::expected<Plan, Failure>
	{
		Plan result{};
		if (!n)
			return result;
		if (n > std::numeric_limits<std::uint32_t>::max() / 2)
			return std::unexpected(Failure{Slot::output, Error::overflow});
		if (caps.lanes < 64 || caps.bindings < 2 || caps.push_bytes < sizeof(Parameters) ||
		    (n + 31) / 32 > caps.groups_x)
			return std::unexpected(Failure{Slot::input, Error::limit});
		result.bytes = {n * sizeof(Particle), n * sizeof(Sample), 2 * n * sizeof(ViewSample)};
		for (unsigned i = 0; i < 3; ++i)
			if (result.bytes[i] > caps.storage_range)
				return std::unexpected(Failure{static_cast<Slot>(i), Error::range});
		const auto size = static_cast<unsigned>(n);
		result.passes[0] = {"splat_sample", Slot::input, Slot::scratch, 64, (size + 63) / 64, size % 64, 0, 0};
		for (unsigned eye = 0; eye < 2; ++eye)
			result.passes[eye + 1] = {"splat_view",     Slot::scratch, Slot::output, 32,
			                          (size + 31) / 32, size % 32,     eye,          1};
		result.count = 3;
		return result;
	}
} // namespace almond::math::gpu::gs
