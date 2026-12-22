#pragma once

#include <limits>

#include "almond/math/gpu/layout.hpp"
#include "almond/math/interop/spirv/validate.hpp"

namespace almond::math::interop::spirv
{
	enum class Stage
	{
		compute,
		vertex,
		fragment
	};
	enum class Convention
	{
		unknown,
		slang,
		native
	};
	enum class Error
	{
		invalid,
		unsupported,
		entry,
		missing,
		ambiguous,
		resource,
		reflection,
		unresolved,
		insufficient,
		overflow
	};
	struct Query
	{
		Stage stage;
		std::string entry;
		std::uint32_t set, binding;
		gpu::Resource resource;
		Convention convention = Convention::unknown;
	};
	struct Failure
	{
		Error code;
		std::string detail;
	};
	struct Inspection
	{
		Query query;
		gpu::Block raw, logical;
		std::array<unsigned, 3> local_size{};
		std::optional<gpu::Field> push_constants;
		std::size_t buffer_count{};
	};
	struct Difference
	{
		std::string path, property, expected, actual;
	};
	/// Validate and parse the module once. Results follow query order or report the first failure.
	[[nodiscard]] auto inspect_many(std::span<const std::uint32_t> words, std::span<const Query> queries)
		-> std::expected<std::vector<Inspection>, Failure>;
	[[nodiscard]] auto inspect(std::span<const std::uint32_t> words, const Query& query)
		-> std::expected<Inspection, Failure>;
	[[nodiscard]] auto compare(const gpu::Block& expected, const Inspection& actual) -> std::vector<Difference>;
	[[nodiscard]] auto required_bytes(const gpu::Field& block, std::size_t count, std::size_t available)
		-> std::expected<std::size_t, Error>;
} // namespace almond::math::interop::spirv
