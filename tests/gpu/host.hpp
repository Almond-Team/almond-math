#pragma once
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <span>

#include "almond/math/gpu/layout.hpp"
#include "check.hpp"

namespace gpu_tests
{
	namespace device
	{
		struct Context;
	}
	struct Dispatch
	{
		unsigned parameter, groups;
	};
	struct Pipeline
	{
		Path shader;
		unsigned group = 64;
		almond::math::gpu::Field input = almond::math::gpu::Format{}.field(almond::math::gpu::Scalar::uint);
		almond::math::gpu::Field output = input;
		unsigned binding = 0;
		std::span<const Dispatch> resident{};
	};
	struct Times
	{
		double upload{}, submit{}, wait{}, read{};
		std::optional<double> gpu;
		double setup{}, exchange{};
	};
	struct Series
	{
		unsigned passes, samples;
		std::function<void(Words&)> pack;
		std::function<void(const Words&, const Times&)> check;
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
		auto context() const -> device::Context;
		void xyz(const Pipeline&, unsigned count, const Series&);
		void repeat(const Pipeline&, std::size_t input_words, std::size_t output_words, unsigned count, const Series&);
	};
} // namespace gpu_tests
