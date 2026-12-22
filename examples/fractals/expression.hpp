#pragma once

#include <array>
#include <cctype>
#include <charconv>
#include <numbers>
#include <string>

#include "almond/math/fractals/complex_maps.hpp"
#include "almond/math/gpu/fractal_formula.hpp"

namespace demo::formula
{
	namespace math = almond::math;
	namespace api = math::gpu::fractals;
	using Complex = math::numbers::Complex<double>;
	using State = math::fractals::Memory<double>;
	struct Arguments
	{
		Complex c{-.745, .113};
		double a = .35, b = .1;
	};
	struct Error
	{
		size_t at;
		std::string reason;
	};
	struct Op
	{
		char code;
		double value{};
		size_t left{}, right{}, position{};
	};
	struct Program
	{
		std::array<Op, 64> ops{};
		size_t count{};
		auto step(State state, Arguments p) const -> std::expected<State, Error>
		{
			using namespace math::numbers;
			std::array<Complex, 64> stack;
			for (size_t i = 0; i < count; ++i)
			{
				auto [code, x, l, r, pos] = ops[i];
				Complex v{};
				switch (code)
				{
					case 'z':
						v = state.z;
						break;
					case 'c':
						v = p.c;
						break;
					case 'p':
						v = state.previous;
						break;
					case 'a':
						v = {p.a, 0};
						break;
					case 'b':
						v = {p.b, 0};
						break;
					case 'i':
						v = {0, 1};
						break;
					case '#':
						v = {x, 0};
						break;
					case '+':
						v = stack[l] + stack[r];
						break;
					case '-':
						v = stack[l] - stack[r];
						break;
					case '*':
						v = stack[l] * stack[r];
						break;
					case '~':
						v = -stack[l];
						break;
					case 'j':
						v = conjugate(stack[l]);
						break;
					default:
						{
							auto result = code == '/' ? try_solve_right(stack[r], stack[l]) :
							              code == '^' ? try_powi(stack[l], int(x)) :
							              code == 's' ? try_sin(stack[l]) :
							              code == 'k' ? try_cos(stack[l]) :
							                            try_exp(stack[l]);
							if (!result)
								return std::unexpected(Error{pos, "singular or out of range"});
							v = *result;
						}
				}
				if (!is_finite(v))
					return std::unexpected(Error{pos, "non-finite result"});
				stack[i] = v;
			}
			if (!count)
				return std::unexpected(Error{0, "empty"});
			return State{stack[count - 1], state.z};
		}

		auto shader(Arguments p) const -> std::pair<api::Recurrence, float>
		{
			auto pattern = [&](std::string_view s)
			{
				if (s.size() != count)
					return false;
				for (size_t i = 0; i < count; ++i)
					if (ops[i].code != s[i])
						return false;
				return true;
			};
			using enum api::Recurrence;
			if (pattern("z^c+") && ops[1].value == 2)
				return {square, 0};
			if (pattern("zj^c+") && ops[2].value == 2)
				return {conjugate_square, 0};
			if ((pattern("z^c+ap*+") || pattern("z^c+bp*+") || pattern("z^c+#p*+")) && ops[1].value == 2)
				return {phoenix, float(ops[4].code == 'a' ? p.a : ops[4].code == 'b' ? p.b : ops[4].value)};
			return {custom, 0};
		}
	};
	class Parser
	{
		std::string_view s;
		size_t at{};
		Program out;
		explicit Parser(std::string_view text) : s(text) {}
		void spaces()
		{
			while (at < s.size() && (s[at] == ' ' || s[at] == '\t'))
				++at;
		}
		auto take(char c) -> bool
		{
			spaces();
			if (at == s.size() || s[at] != c)
				return false;
			++at;
			return true;
		}
		auto emit(char code, size_t pos, double value = 0, size_t l = 0, size_t r = 0) -> size_t
		{
			if (out.count == out.ops.size())
				throw Error{pos, "operation limit 64"};
			out.ops[out.count] = {code, value, l, r, pos};
			return out.count++;
		}
		auto parse(unsigned level, int minimum = 0) -> size_t
		{
			spaces();
			if (level >= 20)
				throw Error{at, "nesting limit 20"};
			size_t pos = at, left = 0;
			if (take('-'))
				left = emit('~', pos, 0, parse(level + 1, 3));
			else if (take('('))
			{
				left = parse(level + 1);
				if (!take(')'))
					throw Error{at, "expected )"};
			}
			else if (at < s.size() && (std::isdigit((unsigned char)s[at]) || s[at] == '.'))
			{
				double x;
				auto [end, ec] = std::from_chars(s.data() + at, s.data() + s.size(), x);
				if (ec != std::errc{} || !std::isfinite(x))
					throw Error{pos, "invalid number"};
				at = size_t(end - s.data());
				left = emit('#', pos, x);
			}
			else
			{
				while (at < s.size() && std::isalpha((unsigned char)s[at]))
					++at;
				auto name = s.substr(pos, at - pos);
				if (name == "prev")
					left = emit('p', pos);
				else if (name == "pi")
					left = emit('#', pos, std::numbers::pi);
				else if (name.size() == 1 && std::string_view("zcabi").find(name[0]) != std::string_view::npos)
					left = emit(name[0], pos);
				else if (name == "conj" || name == "cos" || name == "sin" || name == "exp")
				{
					if (!take('('))
						throw Error{at, "expected ("};
					auto child = parse(level + 1);
					if (!take(')'))
						throw Error{at, "expected )"};
					left = emit(name == "conj" ? 'j' : name == "cos" ? 'k' : name.front(), pos, 0, child);
				}
				else
					throw Error{pos, name.empty() ? "expected operand" : "unknown name"};
			}
			for (;;)
			{
				spaces();
				if (at == s.size())
					break;
				char op = s[at];
				int precedence = op == '+' || op == '-' ? 1 : op == '*' || op == '/' ? 2 : op == '^' ? 3 : 0;
				if (!precedence || precedence < minimum)
					break;
				auto start = at++;
				if (op == '^')
				{
					spaces();
					int exponent = 0;
					auto [end, ec] = std::from_chars(s.data() + at, s.data() + s.size(), exponent);
					if (ec != std::errc{} || exponent < -32 || exponent > 32)
						throw Error{at, "expected integer exponent in [-32,32]"};
					at = size_t(end - s.data());
					left = emit(op, start, exponent, left);
					if (take('^'))
						throw Error{at - 1, "group powers explicitly"};
				}
				else
				{
					auto right = parse(level + 1, precedence + 1);
					left = emit(op, start, 0, left, right);
				}
			}
			return left;
		}

	public:
		static auto compile(std::string_view s) -> std::expected<Program, Error>
		{
			if (s.size() > 256)
				return std::unexpected(Error{256, "text limit 256"});
			Parser p(s);
			try
			{
				p.parse(0);
				if (p.at != s.size())
					throw Error{p.at, "unexpected token"};
				return p.out;
			}
			catch (const Error& e)
			{
				return std::unexpected(e);
			}
		}
	};
	struct Editor
	{
		std::string source = "z^2+c";
		Program program = Parser::compile(source).value();
		size_t revision = 1;
		auto replace(std::string text) -> std::expected<void, Error>
		{
			auto p = Parser::compile(text);
			if (!p)
				return std::unexpected(p.error());
			source = std::move(text);
			program = *p;
			++revision;
			return {};
		}
	};
} // namespace demo::formula
