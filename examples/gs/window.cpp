#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <windows.h>

#include "window.hpp"
namespace demo
{
	namespace
	{
		constexpr UINT render_request = WM_APP + 4;
		struct Display
		{
			Controls controls;
			unsigned long long requested = 0;
			unsigned width{}, height{};
			std::vector<unsigned> pixels;
			bool queued{}, smoke{}, failed{}, playing{};
			std::chrono::steady_clock::time_point last;
			bool publish(unsigned long long ticket, const Frame& frame)
			{
				if (ticket != requested)
					return false;
				if (!frame.width || !frame.height || frame.width != controls.width || frame.height != controls.height ||
				    frame.rgba.size() != size_t(frame.width) * frame.height)
					throw std::runtime_error("Incomplete frame");
				std::vector<unsigned> next(frame.rgba.size());
				bool any = false;
				for (size_t i = 0; i < next.size(); i++)
				{
					const auto& p = frame.rgba[i];
					if (!(p[3] >= 0 && p[3] <= 1.00001f))
						throw std::runtime_error("Invalid opacity");
					any |= p[3] > 0;
					unsigned pixel = 0;
					for (unsigned c = 0; c < 3; c++)
					{
						if (!std::isfinite(p[c]))
							throw std::runtime_error("Invalid color");
						float linear = std::clamp(p[c] + (1 - p[3]) * (.009f + .006f * c), 0.f, 1.f);
						auto code =
							linear <= .0031308f ? linear * 12.92f : 1.055f * std::pow(linear, 1.f / 2.4f) - .055f;
						pixel = (pixel << 8) | unsigned(255 * code + .5f);
					}
					next[i] = pixel;
				}
				if (controls.check && !any)
					throw std::runtime_error("Empty reference scene");
				width = frame.width;
				height = frame.height;
				pixels.swap(next);
				return true;
			}
			void request(HWND w)
			{
				++requested;
				if (!queued)
				{
					queued = true;
					PostMessageW(w, render_request, 0, 0);
				}
			}
			void resolution(unsigned full_width, unsigned full_height)
			{
				const unsigned divisor = 1 + controls.presses['Q'] % 2;
				controls.width = std::max(1u, full_width / divisor);
				controls.height = std::max(1u, full_height / divisor);
			}
			void resize(HWND w)
			{
				RECT rect;
				GetClientRect(w, &rect);
				resolution(unsigned(rect.right), unsigned(rect.bottom));
				request(w);
			}
		};
		LRESULT CALLBACK handler(HWND w, UINT message, WPARAM key, LPARAM l)
		{
			if (message == WM_NCCREATE)
				SetWindowLongPtrW(w, GWLP_USERDATA,
				                  reinterpret_cast<LONG_PTR>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams));
			auto* display = reinterpret_cast<Display*>(GetWindowLongPtrW(w, GWLP_USERDATA));
			if (!display)
				return DefWindowProcW(w, message, key, l);
			auto& d = *display;
			auto& c = d.controls;
			switch (message)
			{
				case WM_SIZE:
					if (key != SIZE_MINIMIZED)
						d.resize(w);
					return 0;
				case WM_ERASEBKGND:
					return 1;
				case WM_KEYDOWN:
					if (key == VK_ESCAPE)
					{
						DestroyWindow(w);
						return 0;
					}
					if (key < 256)
						++c.presses[key];
					if (key == VK_LEFT || key == VK_RIGHT)
						c.angle += key == VK_RIGHT ? .12f : -.12f;
					if (key == VK_UP || key == VK_DOWN)
						c.zoom = std::clamp(c.zoom * (key == VK_UP ? 1.12f : 1.f / 1.12f), .2f, 4.f);
					if (key == VK_OEM_PLUS || key == VK_OEM_MINUS)
						c.time += (key == VK_OEM_PLUS ? .1f : -.1f);
					if (key == VK_SPACE)
					{
						d.playing = !d.playing;
						d.last = std::chrono::steady_clock::now();
					}
					if (key == 'Q')
						d.resize(w);
					else
						d.request(w);
					return 0;
				case WM_TIMER:
					if (d.playing)
					{
						auto now = std::chrono::steady_clock::now();
						c.time += std::chrono::duration<float>(now - d.last).count();
						d.last = now;
						d.request(w);
					}
					return 0;
				case render_request:
					{
						d.queued = false;
						const auto revision = d.requested;
						try
						{
							auto result = draw(c);
							if (d.publish(revision, result))
							{
								auto title = "Almond GS  |  " + std::to_string(d.width) + " x " +
								             std::to_string(d.height) + "  |  " + result.info;
								SetWindowTextA(w, title.c_str());
								InvalidateRect(w, nullptr, FALSE);
								UpdateWindow(w);
							}
						}
						catch (const std::exception& e)
						{
							d.failed = true;
							std::cerr << e.what() << '\n';
							SetWindowTextA(w, e.what());
						}
						if (d.smoke)
							PostMessageW(w, WM_CLOSE, 0, 0);
						return 0;
					}
				case WM_PAINT:
					{
						PAINTSTRUCT paint;
						auto dc = BeginPaint(w, &paint);
						if (!d.pixels.empty())
						{
							RECT r;
							GetClientRect(w, &r);
							BITMAPINFO b{};
							auto& h = b.bmiHeader;
							h.biSize = sizeof h;
							h.biWidth = LONG(d.width);
							h.biHeight = -LONG(d.height);
							h.biPlanes = 1;
							h.biBitCount = 32;
							StretchDIBits(dc, 0, 0, r.right, r.bottom, 0, 0, d.width, d.height, d.pixels.data(), &b,
							              DIB_RGB_COLORS, SRCCOPY);
						}
						EndPaint(w, &paint);
						return 0;
					}
				case WM_DESTROY:
					PostQuitMessage(0);
					return 0;
			}
			return DefWindowProcW(w, message, key, l);
		}
	} // namespace
	int application(int argc, char** argv)
	{
		Display d{};
		auto& c = d.controls;
		std::string output;
		for (int i = 1; i < argc; i++)
		{
			std::string arg = argv[i];
			auto value = [&]()
			{
				if (i + 1 >= argc)
					throw std::runtime_error("Missing option value");
				return std::string(argv[++i]);
			};
			if (arg == "--check")
				c.check = true;
			else if (arg == "--smoke")
				d.smoke = true;
			else if (arg == "--file")
				c.file = value();
			else if (arg == "--output")
				output = value();
			else if (arg == "--angle")
				c.angle = std::stof(value());
			else if (arg == "--time")
				c.time = std::stof(value());
			else if (arg == "--keys")
			{
				for (unsigned char key : value())
					++c.presses[key];
			}
			else if (arg == "--width")
				c.width = std::stoul(value());
			else if (arg == "--height")
				c.height = std::stoul(value());
			else
				throw std::runtime_error("Unknown option " + arg);
		}
		if (!c.width || !c.height || c.width > 8192 || c.height > 8192 || !std::isfinite(c.time) ||
		    !std::isfinite(c.angle))
			throw std::runtime_error("Invalid controls");
		if (c.check || !output.empty())
		{
			d.resolution(c.width, c.height);
			auto frame = draw(c);
			++d.requested;
			if (!d.publish(1, frame) || d.publish(0, Frame{}))
				return 1;
			unsigned long long checksum = 0;
			for (auto p : d.pixels)
				checksum = checksum * 31 + p;
			std::cout << d.width << " x " << d.height << " checksum=" << checksum << " " << frame.info << '\n';
			if (!output.empty())
			{
				std::ofstream file(output, std::ios::binary);
				file << "P6\n" << d.width << " " << d.height << "\n255\n";
				for (auto p : d.pixels)
					for (auto shift : {16, 8, 0})
						file.put(char((p >> shift) & 255));
				if (!file.flush())
					return 1;
			}
			return 0;
		}
		auto instance = GetModuleHandleW(nullptr);
		WNDCLASSW wc{};
		wc.hInstance = instance;
		wc.lpfnWndProc = handler;
		wc.lpszClassName = L"GS_Example";
		wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
		if (!RegisterClassW(&wc))
			return 1;
		RECT size{0, 0, LONG(c.width), LONG(c.height)};
		AdjustWindowRect(&size, WS_OVERLAPPEDWINDOW, FALSE);
		auto w = CreateWindowW(wc.lpszClassName, L"Almond GS", WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
		                       size.right - size.left, size.bottom - size.top, nullptr, nullptr, instance, &d);
		if (!w)
			return 1;
		ShowWindow(w, SW_SHOW);
		SetTimer(w, 1, 16, nullptr);
		MSG m;
		while (GetMessageW(&m, nullptr, 0, 0) > 0)
		{
			TranslateMessage(&m);
			DispatchMessageW(&m);
		}
		return d.failed || d.pixels.empty() ? 1 : 0;
	}
} // namespace demo
int main(int argc, char** argv)
try
{
	return demo::application(argc, argv);
}
catch (const std::exception& e)
{
	std::cerr << e.what() << '\n';
	return 1;
}
