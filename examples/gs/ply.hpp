#pragma once

#include <bit>
#include <charconv>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "almond/math/gs/appearance.hpp"
#include "almond/math/gs/parameters.hpp"

namespace demo::ply
{
	namespace gs = almond::math::gs;
	using Space = almond::math::geometry::frame::View;
	struct Vertex
	{
		gs::Physical<float, Space> shape;
		gs::SHCoefficients<float> color;
	};
	struct Scene
	{
		unsigned degree{};
		std::vector<Vertex> vertices;
	};

	// Graphdeco exports the three DC coefficients before three contiguous
	// arrays of non-DC modes. File parsing belongs only to the client.
	inline auto properties(unsigned rest) -> std::vector<std::string>
	{
		std::vector<std::string> names{"x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"};
		for (unsigned j = 0; j < rest; ++j)
			names.push_back("f_rest_" + std::to_string(j));
		for (auto tail : {"opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"})
			names.emplace_back(tail);
		return names;
	}
	inline auto read(std::istream& in) -> Scene
	{
		auto check = [](bool pass, const std::string& field)
		{
			if (!pass)
				throw std::runtime_error("Invalid Graphdeco PLY " + field);
		};
		std::size_t headerBytes{};
		auto line = [&]()
		{
			std::string row;
			char ch{};
			while (in.get(ch))
			{
				check(++headerBytes <= 65536, "header size");
				if (ch == '\n')
					break;
				row += ch;
			}
			check(bool(in), "header terminator");
			if (!row.empty() && row.back() == '\r')
				row.pop_back();
			return row;
		};
		check(line() == "ply", "signature");
		const auto format = line();
		const bool binary = format == "format binary_little_endian 1.0";
		check(format == "format ascii 1.0" || binary, "format");
		std::vector<std::string> names;
		std::size_t count{};
		for (;;)
		{
			auto row = line();
			if (row == "end_header")
				break;
			if (row.starts_with("comment ") || row.starts_with("obj_info "))
				continue;
			if (row.starts_with("element vertex ") && !count)
			{
				auto end = row.data() + row.size();
				auto r = std::from_chars(row.data() + 15, end, count);
				check(r.ec == std::errc{} && r.ptr == end && count > 0 && count <= 10'000'000, "vertex count");
				continue;
			}
			check(count && names.size() < 62 && row.starts_with("property float "), "property type or count");
			names.push_back(row.substr(15));
		}
		check(names.size() >= 17, "missing channels");
		const auto rest = static_cast<unsigned>(names.size() - 17);
		Scene scene;
		while (scene.degree <= 3 && 3 * scene.degree * (scene.degree + 2) != rest)
			++scene.degree;
		check(scene.degree <= 3, "f_rest count");
		const auto expected = properties(rest);
		for (std::size_t c = 0; c < names.size(); ++c)
			check(names[c] == expected[c], "channel " + expected[c] + " (found " + names[c] + ")");
		const auto start = in.tellg();
		in.seekg(0, std::ios::end);
		auto available = in.tellg() - start;
		in.seekg(start);
		const auto bytes = count * names.size() * (binary ? 4 : 2);
		check(bool(in) && available >= 0, "payload stream");
		if (static_cast<std::size_t>(available) + (binary ? 0 : 1) < bytes)
		{
			auto property = binary ? static_cast<std::size_t>(available) / 4 % names.size() : names.size() - 1;
			throw std::runtime_error("Truncated Graphdeco PLY payload at " + names[property]);
		}
		if (binary)
			check(static_cast<std::size_t>(available) == bytes, "binary payload length");
		scene.vertices.reserve(count);
		for (std::size_t i = 0; i < count; ++i)
		{
			std::array<float, 62> values{};
			if (binary)
			{
				static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
				in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(names.size() * 4));
			}
			std::istringstream ascii;
			if (!binary)
			{
				std::array<char, 8194> row{};
				in.getline(row.data(), row.size());
				check(bool(in) && in.gcount() <= 8193, "ASCII row size or missing row");
				ascii.str(row.data());
			}
			for (std::size_t j = 0; j < names.size(); ++j)
			{
				if (!binary)
					ascii >> values[j];
				if ((binary ? !in : !ascii) || !std::isfinite(values[j]))
					throw std::runtime_error("Graphdeco PLY row " + std::to_string(i) + " channel " + names[j]);
			}
			if (!binary)
				check((ascii >> std::ws).eof(), "extra ASCII channel");
			const auto o = 9 + rest;
			gs::Parameters<float, Space> p;
			p.center = almond::math::geometry::Point<float, Space>{
				almond::math::linalg::make_vec<float, Space>(values[0], values[1], values[2])};
			p.logit = values[o];
			for (unsigned k = 0; k < 3; ++k)
				p.log_scale[k] = values[o + 1 + k];
			for (unsigned k = 0; k < 4; ++k)
				p.quaternion[k] = values[o + 4 + k];
			auto physical = gs::activate(p);
			if (!physical)
				throw std::runtime_error("Graphdeco PLY row " + std::to_string(i) + " scale/rot");
			auto& out = scene.vertices.emplace_back(Vertex{*physical, {}});
			for (unsigned channel = 0; channel < 3; ++channel)
			{
				out.color[0][channel] = values[6 + channel];
				for (unsigned j = 0; j < rest / 3; ++j)
					out.color[1 + j][channel] = values[9 + channel * (rest / 3) + j];
			}
		}
		if (!binary)
			check((in >> std::ws).eof(), "trailing rows");
		return scene;
	}
	inline auto load(const std::string& path) -> Scene
	{
		std::ifstream input(path, std::ios::binary);
		if (!input)
			throw std::runtime_error("Cannot open Graphdeco PLY " + path);
		return read(input);
	}
} // namespace demo::ply
