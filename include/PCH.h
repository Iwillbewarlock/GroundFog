#pragma once

#include "RE/Skyrim.h"
#include "REL/Relocation.h"
#include "SKSE/SKSE.h"
#include "SKSE/Logger.h"

#include <d3d11.h>
#include <d3dcompiler.h>

#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

using namespace std::literals;

namespace logger = SKSE::log;

// A path for a log line. path::string() throws for a path outside the system code page (a user or game folder
// in another script), and a log line's arguments are evaluated even without a log file.
inline std::string PathText(const std::filesystem::path& a_path)
{
	return SKSE::stl::utf16_to_utf8(a_path.wstring()).value_or("?");
}

// windows.h (minwindef.h) defines near and far as empty macros: a local named "near" then fails to compile in odd
// ways (hit three times on 2026-11-08). Nothing here uses the 16-bit pointer keywords.
#undef near
#undef far
