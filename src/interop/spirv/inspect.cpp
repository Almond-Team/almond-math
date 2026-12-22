#include <spirv_cross/spirv_cross.hpp>

#include "almond/math/interop/spirv/inspect.hpp"

namespace almond::math::interop::spirv
{
	namespace
	{
		using namespace gpu;
		using Compiler = spirv_cross::Compiler;
		using Type = spirv_cross::SPIRType;
		auto stage(Stage s) -> spv::ExecutionModel
		{
			switch (s)
			{
				case Stage::compute:
					return spv::ExecutionModelGLCompute;
				case Stage::vertex:
					return spv::ExecutionModelVertex;
				case Stage::fragment:
					return spv::ExecutionModelFragment;
			}
			return spv::ExecutionModelMax;
		}
		auto scalar(Type::BaseType type) -> Scalar
		{
			switch (type)
			{
				case Type::Struct:
					return Scalar::structure;
				case Type::Float:
				case Type::Double:
				case Type::Half:
					return Scalar::fp;
				case Type::Int:
				case Type::Int64:
				case Type::Short:
				case Type::SByte:
					return Scalar::sint;
				case Type::UInt:
				case Type::UInt64:
				case Type::UShort:
				case Type::UByte:
					return Scalar::uint;
				default:
					throw Failure{Error::unsupported, "scalar type"};
			}
		}

		auto members(const Compiler& c, const Type& parent, Layout layout, Convention convention) -> Field
		{
			Field result;
			result.alignment = layout == Layout::std140 ? 16 : 1;
			for (unsigned i = 0; i < parent.member_types.size(); ++i)
			{
				const auto& t = c.get_type(parent.member_types[i]);
				Field child;
				child.scalar = scalar(t.basetype);
				if (t.basetype == Type::Struct)
					child = members(c, t, layout, convention);
				else
				{
					child.bits = t.width;
					child.columns = t.columns;
					child.rows = t.vecsize;
					child.size = t.vecsize * t.width / 8;
					auto lanes = t.vecsize;
					if (t.columns > 1)
					{
						const auto row = c.has_member_decoration(parent.self, i, spv::DecorationRowMajor);
						const auto column = c.has_member_decoration(parent.self, i, spv::DecorationColMajor);
						if (row == column || !c.has_member_decoration(parent.self, i, spv::DecorationMatrixStride))
							throw Failure{Error::reflection, "missing major or matrix stride"};
						child.major = row ? Major::row : Major::column;
						child.matrix_stride = c.type_struct_member_matrix_stride(parent, i);
						child.size = *child.matrix_stride * (row ? t.vecsize : t.columns);
						lanes = row ? t.columns : t.vecsize;
						if (convention == Convention::slang)
						{
							std::swap(child.columns, child.rows);
							child.major = row ? Major::column : Major::row;
						}
					}
					child.alignment = (lanes == 3 ? 4 : lanes) * t.width / 8;
					if (layout == Layout::std140 && t.columns > 1)
						child.alignment = std::max<std::size_t>(16, child.alignment);
				}
				child.offset = c.type_struct_member_offset(parent, i);
				if (!t.array.empty())
				{
					if (t.array.size() > 1)
						throw Failure{Error::unsupported, "multidimensional array"};
					child.array_stride = c.type_struct_member_array_stride(parent, i);
					if (layout == Layout::std140)
						child.alignment = std::max<std::size_t>(16, child.alignment);
					if (!t.array_size_literal.front())
						child.length = Length::specialized;
					else if (t.array.front() == 0)
						child.length = Length::runtime;
					else
					{
						child.length = Length::fixed;
						child.count = t.array.front();
					}
					child.size = child.count.value_or(0) * *child.array_stride;
				}
				result.alignment = std::max(result.alignment, child.alignment);
				result.size = std::max(result.size, child.offset + child.size);
				result.members.push_back(std::move(child));
			}
			return result;
		}

		auto describe(auto n) -> std::string
		{
			if constexpr (requires { n.has_value(); })
				return n ? describe(*n) : "absent";
			else if constexpr (std::is_enum_v<decltype(n)>)
				return std::to_string(static_cast<unsigned>(n));
			else
				return std::to_string(n);
		}
		void property(std::vector<Difference>& out, const std::string& path, const char* key, const auto& wanted,
		              const auto& actual)
		{
			if (wanted != actual)
				out.push_back({path, key, describe(wanted), describe(actual)});
		}
		void diff(std::vector<Difference>& out, const std::string& path, const Field& a, const Field& b,
		          Convention convention)
		{
			auto test = [&](const char* name, auto member)
			{
				property(out, path, name, a.*member, b.*member);
			};
			test("Offset", &Field::offset);
			test("Scalar", &Field::scalar);
			test("Width", &Field::bits);
			test("Rows", &Field::rows);
			test("Columns", &Field::columns);
			test("Length", &Field::length);
			test("Count", &Field::count);
			test("ArrayStride", &Field::array_stride);
			test("MatrixStride", &Field::matrix_stride);
			test("Major", &Field::major);
			if (b.length == Length::specialized)
				out.push_back({path, "Count", "resolved", "specialized"});
			if (b.major && convention == Convention::unknown)
				out.push_back({path, "Convention", "specified", "unknown"});
			property(out, path, "Members", a.members.size(), b.members.size());
			for (std::size_t i = 0; i < std::min(a.members.size(), b.members.size()); ++i)
				diff(out, path + "[" + std::to_string(i) + "]", a.members[i], b.members[i], convention);
			test("Size", &Field::size);
			test("Alignment", &Field::alignment);
		}
	} // namespace

	auto inspect(std::span<const std::uint32_t> words, const Query& q) -> std::expected<Inspection, Failure>
	{
		auto results = inspect_many(words, {&q, 1});
		if (!results)
			return std::unexpected(results.error());
		return std::move(results->front());
	}
	auto inspect_many(std::span<const std::uint32_t> words, std::span<const Query> queries)
		-> std::expected<std::vector<Inspection>, Failure>
	{
		auto valid = validate(words);
		if (!valid)
			return std::unexpected(Failure{Error::invalid, valid.error()});
		try
		{
			Compiler c{words.data(), words.size()};
			std::vector<Inspection> results;
			results.reserve(queries.size());
			const auto entries = c.get_entry_points_and_stages();
			for (const auto& q : queries)
			{
				const auto model = stage(q.stage);
				if (!std::ranges::any_of(entries,
				                         [&](auto& e)
				                         {
											 return e.name == q.entry && e.execution_model == model;
										 }))
					return std::unexpected(Failure{Error::entry, q.entry});
				c.set_entry_point(q.entry, model);
				const auto resources = c.get_shader_resources(c.get_active_interface_variables());
				std::optional<spirv_cross::Resource> selected;
				Resource found{};
				auto scan = [&](const auto& list, Resource kind)
				{
					for (const auto& item : list)
					{
						if (!c.has_decoration(item.id, spv::DecorationDescriptorSet) ||
						    !c.has_decoration(item.id, spv::DecorationBinding) ||
						    c.get_decoration(item.id, spv::DecorationDescriptorSet) != q.set ||
						    c.get_decoration(item.id, spv::DecorationBinding) != q.binding)
							continue;
						if (selected)
							throw Failure{Error::ambiguous, "multiple active blocks"};
						selected = item;
						found = kind;
					}
				};
				scan(resources.storage_buffers, Resource::storage);
				scan(resources.uniform_buffers, Resource::uniform);
				if (!selected)
					return std::unexpected(Failure{Error::missing, "no active block"});
				if (q.resource != found)
					return std::unexpected(Failure{Error::resource, "descriptor class"});
				const auto& type = c.get_type(selected->base_type_id);
				const auto layout = found == Resource::storage ? Layout::std430 : Layout::std140;
				Inspection result{q,
				                  {found, layout, members(c, type, layout, Convention::native)},
				                  {found, layout, members(c, type, layout, q.convention)}};
				result.buffer_count = resources.storage_buffers.size() + resources.uniform_buffers.size();
				if (q.stage == Stage::compute)
				{
					for (unsigned axis = 0; axis < 3; ++axis)
						result.local_size[axis] = c.get_execution_mode_argument(spv::ExecutionModeLocalSize, axis);
				}
				if (resources.push_constant_buffers.size() == 1)
					result.push_constants = members(c, c.get_type(resources.push_constant_buffers.front().base_type_id),
					                                Layout::std430, q.convention);
				results.push_back(std::move(result));
			}
			return results;
		}
		catch (const Failure& failure)
		{
			return std::unexpected(failure);
		}
		catch (const std::exception& e)
		{
			return std::unexpected(Failure{Error::reflection, e.what()});
		}
	}

	auto compare(const gpu::Block& expected, const Inspection& actual) -> std::vector<Difference>
	{
		std::vector<Difference> out;
		const auto& q = actual.query;
		const auto path = q.entry + "/set" + std::to_string(q.set) + "/binding" + std::to_string(q.binding);
		property(out, path, "Resource", expected.resource, actual.logical.resource);
		property(out, path, "Layout", expected.layout, actual.logical.layout);
		diff(out, path, expected.record, actual.logical.record, q.convention);
		return out;
	}

	auto required_bytes(const gpu::Field& block, std::size_t count, std::size_t available)
		-> std::expected<std::size_t, Error>
	{
		if (block.length == gpu::Length::specialized)
			return std::unexpected(Error::unresolved);
		auto size = block.size;
		for (const auto& f : block.members)
		{
			// Members describe one element, even when the runtime array is empty.
			const auto capacity = block.length == gpu::Length::runtime ? block.array_stride.value_or(0) : available;
			auto child = required_bytes(f, count, capacity);
			if (!child)
				return std::unexpected(child.error());
			if (*child > std::numeric_limits<std::size_t>::max() - f.offset)
				return std::unexpected(Error::overflow);
			size = std::max(size, f.offset + *child);
		}
		if (block.length == gpu::Length::runtime)
		{
			if (!block.array_stride || !*block.array_stride)
				return std::unexpected(Error::unresolved);
			if (size > *block.array_stride)
				return std::unexpected(Error::insufficient);
			if (count > std::numeric_limits<std::size_t>::max() / *block.array_stride)
				return std::unexpected(Error::overflow);
			size = count * *block.array_stride;
		}
		if (size > available)
			return std::unexpected(Error::insufficient);
		return size;
	}
} // namespace almond::math::interop::spirv
