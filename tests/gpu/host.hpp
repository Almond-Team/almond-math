#pragma once
#include <iostream>
#include <memory>
#include <optional>
#include <span>

#include "almond/math/gpu/layout.hpp"
#include "check.hpp"

namespace gpu_tests
{
	struct Pipeline
	{
		Path shader;
		unsigned group = 64;
		almond::math::gpu::Field input = almond::math::gpu::Format{}.field(almond::math::gpu::Scalar::uint);
		almond::math::gpu::Field output = input;
		unsigned binding = 0;
	};
	struct Times
	{
		double upload{}, submit{}, wait{}, read{};
		std::optional<double> gpu;
	};
	struct Device
	{
		std::string uuid;
		bool hardware, compute;
	};
	inline auto eligible(const Device& d, std::string_view uuid) -> bool
	{
		return d.hardware && d.compute && (uuid.empty() || uuid == d.uuid);
	}
	class Host
	{
		struct Impl;
		std::unique_ptr<Impl> state;

	public:
		Host(const std::string& uuid, bool validation, bool timestamps);
		~Host();
		Host(const Host&) = delete;
		auto operator=(const Host&) -> Host& = delete;
		auto run(const Pipeline& pipeline, std::span<const std::uint32_t> input, std::size_t output_words,
		         unsigned count, Times* times = nullptr) -> Words;
		void finish();
	};
} // namespace gpu_tests
