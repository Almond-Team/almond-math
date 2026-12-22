#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>

namespace demo
{
	struct Label
	{
		int x, y;
		std::string text;
		unsigned color = 0xffc7d7e3;
	};
	using Pixel = std::uint32_t;
	struct Event
	{
		enum Type
		{
			key,
			click,
			hover,
			drag,
			scroll,
			resize,
			character
		} type;
		int x{}, y{};
	};
	class Window
	{
		struct Host;
		std::unique_ptr<Host> host;

	public:
		Window();
		~Window();
		auto poll() -> bool;
		auto event() -> std::optional<Event>;
		auto width() const -> unsigned;
		auto height() const -> unsigned;
		void title(const std::string& value);
		auto present(std::span<const Pixel> bgra) -> bool;
		void exercise();
		void resize(unsigned width, unsigned height);
		void annotate(std::span<Pixel> image, std::initializer_list<Label> lines) const;
		void compute(const std::filesystem::path& shader, std::span<const std::byte> input, std::span<std::byte> output,
		             unsigned groups, unsigned push);
	};
} // namespace demo
