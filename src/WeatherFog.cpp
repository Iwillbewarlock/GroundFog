#include "PCH.h"

#include "WeatherFog.h"

#include "CsLinearRules.h"
#include "EditorID.h"
#include "GameFog.h"
#include "Settings.h"
#include "WeatherRules.h"

#include <charconv>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>

#include <winver.h>

namespace WeatherFog
{
	namespace
	{
		std::mutex                                   g_lock;    // guards the table and the CS factor
		std::unordered_map<RE::FormID, float>        g_factor;  // weather -> factor
		std::unordered_map<RE::FormID, std::string>  g_name;    // weather -> EditorID (for logs)
		// Written on the main thread (Build), read on the render thread. Settings scalars that Build reads may be
		// re-read by an ini reload at the same moment; aligned float stores do not tear on x64, a reload only
		// mixes old and new values for one Build, and the reload queues another Build.
		std::atomic<float>                           g_csFactor{ 1.0f };
		std::atomic<Renderer>                        g_renderer{ Renderer::kVanilla };
		std::atomic<int>                             g_autoColorSpace{ 0 };
		CsFogState                                   g_csFogState{};          // guarded by g_lock
		std::atomic<bool>                            g_resetSmooth{ false };   // a game was loaded
		std::chrono::steady_clock::time_point        g_lastCsCheck{};          // render thread only
		std::filesystem::file_time_type              g_csWriteTime{};          // render thread only
		bool                                         g_csChecked{ false };     // render thread only
		bool                                         g_csExisted{ false };     // render thread only
		std::atomic<bool>                            g_pending{ false };
		float                                        g_smoothed{ -1.0f };   // render thread only
		std::chrono::steady_clock::time_point        g_lastTime{};
		constexpr float                              kSmoothSeconds = 3.0f;

		// Community Shaders' settings files as the game sees them (MO2 maps overwrite into Data). Absolute, next to
		// the game exe: a relative path depends on the working folder the launcher left (Settings.cpp IniPath).
		const std::filesystem::path& CsDir()
		{
			static const std::filesystem::path dir = [] {
				wchar_t     exe[MAX_PATH]{};
				const DWORD n = GetModuleFileNameW(nullptr, exe, MAX_PATH);
				const std::filesystem::path base =
					(n > 0 && n < MAX_PATH) ? std::filesystem::path(exe).parent_path() : std::filesystem::current_path();
				return base / L"Data" / L"SKSE" / L"Plugins" / L"CommunityShaders";
			}();
			return dir;
		}
		std::filesystem::path CsSettings() { return CsDir() / L"SettingsUser.json"; }
		std::filesystem::path CsDefault() { return CsDir() / L"SettingsDefault.json"; }

		void DetectRenderer()
		{
			const bool cs = GetModuleHandleW(L"CommunityShaders.dll") != nullptr;
			const HMODULE d3d = GetModuleHandleW(L"d3d11.dll");
			const bool enb = d3d && GetProcAddress(d3d, "ENBGetSDKVersion") != nullptr;
			// ENB first: Community Shaders stays loaded but switches its features off when it finds ENB.
			g_renderer = enb ? Renderer::kENB : cs ? Renderer::kCommunityShaders : Renderer::kVanilla;
			logger::info("weather fog: renderer {} (Community Shaders {}, ENB {})",
				enb ? "ENB" : cs ? "Community Shaders" : "vanilla", cs ? "loaded" : "not loaded", enb ? "found" : "not found");
		}

		std::string ReadText(const std::filesystem::path& a_path)
		{
			std::ifstream file(a_path, std::ios::binary);
			if (!file) {
				return {};
			}
			std::stringstream ss;
			ss << file.rdbuf();
			return ss.str();
		}

		// CS height fog density relative to the ini reference, when CS draws the fog; and whether CS Linear Lighting is on.
		// Community Shaders builds with pre-exposure (dev, 2026-11: Shaders/**/PreExposure.hlsli) store the scene colour
		// times an exposure factor while Linear Lighting is on. That factor is in CS's own constant buffer and has no
		// public read, so the fog's light cannot follow it yet: this only finds such a build, once, and says so.
		bool CsPreExposes()
		{
			static const bool found = [] {
				std::error_code       ec;
				const auto            shaders = CsDir().parent_path().parent_path().parent_path() / L"Shaders";
				constexpr int         kMostFiles = 20000;   // a bound on the walk, far above a CS install (hundreds of files)
				int                   seen = 0;
				for (std::filesystem::recursive_directory_iterator it(shaders, std::filesystem::directory_options::skip_permission_denied, ec), end;
					 !ec && it != end && seen < kMostFiles; it.increment(ec), ++seen) {
					if (_wcsicmp(it->path().filename().c_str(), L"PreExposure.hlsli") == 0) {
						return true;
					}
				}
				return false;
			}();
			return found;
		}

		// A module's file version from its own version resource (no path, no second open of the file): 1.9.0.0 for CS 1.9,
		// 2.0.0.0 for Bottled Shaders 2.0.3, 2.13-2.19 for Open Shaders. Only a label and a fallback: the same DLL name and
		// overlapping versions for all, so the DLL's strings tell the builds apart (CsLinearRules.h).
		std::pair<int, std::string> ModuleVersion(HMODULE a_module)
		{
			const std::pair<int, std::string> unknown{ -1, "unknown" };
			constexpr ULONG_PTR               kVersionType = 16;   // RT_VERSION
			const auto    id = reinterpret_cast<LPCWSTR>(static_cast<ULONG_PTR>(VS_VERSION_INFO));
			const HRSRC   found = a_module ? FindResourceW(a_module, id, reinterpret_cast<LPCWSTR>(kVersionType)) : nullptr;
			const HGLOBAL loaded = found ? LoadResource(a_module, found) : nullptr;
			const void*   bytes = loaded ? LockResource(loaded) : nullptr;
			const DWORD   size = found ? SizeofResource(a_module, found) : 0;
			// VerQueryValueW takes no length and trusts the block: it must hold the root header (wLength, wValueLength,
			// wType), the key L"VS_VERSION_INFO" and a VS_FIXEDFILEINFO, and its own length must fit what is there.
			constexpr wchar_t kKey[] = L"VS_VERSION_INFO";   // with its terminating zero
			constexpr DWORD   kKeyOffset = 3 * sizeof(WORD);
			constexpr DWORD   kValueOffset = 40;   // the key's end (6 + 32 bytes) rounded up to a DWORD boundary
			constexpr DWORD   kLeast = kValueOffset + sizeof(VS_FIXEDFILEINFO);
			if (!bytes || size < kLeast) {
				return unknown;
			}
			// VerQueryValueW may write into the block it is given: a copy, never the loaded image.
			std::vector<std::byte> copy(static_cast<const std::byte*>(bytes), static_cast<const std::byte*>(bytes) + size);
			WORD                   header[3]{};   // wLength, wValueLength, wType
			std::memcpy(header, copy.data(), sizeof(header));
			if (header[0] < kLeast || header[0] > size || header[1] < sizeof(VS_FIXEDFILEINFO) ||
				std::memcmp(copy.data() + kKeyOffset, kKey, sizeof(kKey)) != 0) {
				return unknown;
			}
			VS_FIXEDFILEINFO* info = nullptr;
			UINT              length = 0;
			if (!VerQueryValueW(copy.data(), L"\\", reinterpret_cast<void**>(&info), &length) || !info || length < sizeof(VS_FIXEDFILEINFO) ||
				reinterpret_cast<const std::byte*>(info) < copy.data() ||
				reinterpret_cast<const std::byte*>(info) + sizeof(VS_FIXEDFILEINFO) > copy.data() + copy.size() || info->dwSignature != VS_FFI_SIGNATURE) {
				return unknown;
			}
			const int major = HIWORD(info->dwFileVersionMS);
			return { major, std::format("{}.{}.{}.{}", major, LOWORD(info->dwFileVersionMS), HIWORD(info->dwFileVersionLS),
								LOWORD(info->dwFileVersionLS)) };
		}

		// Searches a loaded image section by section for the strings CsLinearRules tells the CS builds by. Reads only
		// committed, readable pages inside each section's size and the image's size; a section split into regions of
		// different protection is searched in its readable runs. Not searched (searched false) when the image cannot be
		// walked.
		CsLinearRules::DllStrings ModuleStrings(HMODULE a_module)
		{
			CsLinearRules::DllStrings found;
			if (!a_module) {
				return found;
			}
			constexpr DWORD kReadable =
				PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
			const auto* base = reinterpret_cast<const std::uint8_t*>(a_module);
			// The headers are read only inside the readable region they start.
			MEMORY_BASIC_INFORMATION head{};
			if (VirtualQuery(base, &head, sizeof(head)) != sizeof(head) || head.State != MEM_COMMIT || (head.Protect & kReadable) == 0 ||
				(head.Protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0) {
				return {};
			}
			const std::size_t headRegion = static_cast<std::size_t>(static_cast<const std::uint8_t*>(head.BaseAddress) + head.RegionSize - base);
			const auto*       dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
			if (headRegion < sizeof(IMAGE_DOS_HEADER) || dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 ||
				static_cast<std::size_t>(dos->e_lfanew) + sizeof(IMAGE_NT_HEADERS) > headRegion) {
				return {};
			}
			const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
			if (nt->Signature != IMAGE_NT_SIGNATURE) {
				return {};
			}
			const std::size_t imageSize = nt->OptionalHeader.SizeOfImage;
			const std::size_t headersEnd = static_cast<std::size_t>(dos->e_lfanew) + offsetof(IMAGE_NT_HEADERS, OptionalHeader) +
			                               nt->FileHeader.SizeOfOptionalHeader + nt->FileHeader.NumberOfSections * sizeof(IMAGE_SECTION_HEADER);
			if (headersEnd > headRegion || headersEnd > imageSize) {
				return {};
			}
			const IMAGE_SECTION_HEADER* section = IMAGE_FIRST_SECTION(nt);
			for (WORD i = 0; i < nt->FileHeader.NumberOfSections; ++i, ++section) {
				const std::size_t start = section->VirtualAddress;
				const std::size_t size = section->Misc.VirtualSize != 0 ? section->Misc.VirtualSize : section->SizeOfRawData;
				if (start >= imageSize || size == 0) {
					continue;
				}
				const std::size_t end = std::min(start + size, imageSize);
				const auto search = [&](std::size_t a_from, std::size_t a_to) {
					CsLinearRules::SearchDllBytes(std::string_view(reinterpret_cast<const char*>(base + a_from), a_to - a_from), found);
				};
				std::size_t run = start;   // start of the current readable run
				for (std::size_t p = start; p < end;) {
					MEMORY_BASIC_INFORMATION mbi{};
					if (VirtualQuery(base + p, &mbi, sizeof(mbi)) != sizeof(mbi)) {
						return {};
					}
					const auto        regionEnd = static_cast<std::size_t>(static_cast<const std::uint8_t*>(mbi.BaseAddress) + mbi.RegionSize - base);
					const std::size_t next = std::min(regionEnd, end);
					if (next <= p) {
						return {};
					}
					const bool readable = mbi.State == MEM_COMMIT && (mbi.Protect & kReadable) != 0 && (mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS)) == 0;
					if (!readable) {
						if (p > run) {
							search(run, p);
						}
						run = next;
					}
					p = next;
				}
				if (end > run) {
					search(run, end);
				}
			}
			return found;
		}

		const std::pair<int, std::string>& CsVersion()
		{
			static const std::pair<int, std::string> version = ModuleVersion(GetModuleHandleW(L"CommunityShaders.dll"));
			return version;
		}

		// Searched once, at the first read; the loaded DLL does not change while the game runs.
		const CsLinearRules::DllStrings& CsDllStrings()
		{
			static const CsLinearRules::DllStrings strings = [] {
				const auto s = ModuleStrings(GetModuleHandleW(L"CommunityShaders.dll"));
				if (s.searched) {
					logger::info("weather fog: CommunityShaders.dll {}: \"{}\" {}, \"{}\" {}, \"{}\" {}", CsVersion().second, CsLinearRules::kModeString,
						s.mode ? "found" : "not found", CsLinearRules::kSwitchString, s.linearSwitch ? "found" : "not found",
						CsLinearRules::kWithE11String, s.withEffects11 ? "found" : "not found");
				} else {
					logger::info("weather fog: CommunityShaders.dll {} could not be searched", CsVersion().second);
				}
				return s;
			}();
			return strings;
		}

		// What CS's Effects 11 preset search finds (it scans once, at boot: Effects11.cpp SetupResources), read once,
		// with SettingsUser.json as at the first read (CS reads Presets.activePackId once, at boot).
		CsLinearRules::File CsEffects11Preset(std::string_view a_user)
		{
			static const CsLinearRules::File preset = [&] {
				const std::filesystem::path data = CsDir().parent_path().parent_path().parent_path();
				const auto disk = CsLinearRules::ReadPresetDisk(CsDir(), data, data.parent_path(), a_user, CsLinearRules::SkipsCodePagePaths(CsDllStrings()));
				const auto  found = CsLinearRules::Effects11Preset(disk);
				const char* text = found == CsLinearRules::File::kMissing ? "none" :
				                   found == CsLinearRules::File::kUnknown ? "unknown (a preset pack that may hold one, or a read error)" :
				                   disk.activeLibraryPreset               ? "found (the library preset Presets.activePackId names)" :
				                                                            "found";
				logger::info("weather fog: CS Effects 11 preset on disk: {}", text);
				return found;
			}();
			return preset;
		}

		// A CS feature's ini (Data/Shaders/Features): without it CS does not load the feature (Feature.cpp Load).
		CsLinearRules::File CsFeatureIni(const wchar_t* a_name)
		{
			std::error_code ec;
			const bool      found = std::filesystem::exists(CsDir().parent_path().parent_path().parent_path() / L"Shaders" / L"Features" / a_name, ec);
			return ec ? CsLinearRules::File::kUnknown : found ? CsLinearRules::File::kPresent : CsLinearRules::File::kMissing;
		}

		void ReadCommunityShaders()
		{
			float csFactor = 1.0f;
			int   colorSpace = 0;
			if (g_renderer.load() != Renderer::kCommunityShaders) {
				{
					const std::scoped_lock lock(g_lock);
					g_csFogState = {};
				}
				g_csFactor = csFactor;
				g_autoColorSpace = colorSpace;
				return;
			}
			const std::string def = ReadText(CsDefault());
			const std::string user = ReadText(CsSettings());
			// Linear Lighting: the rule follows the CS build (CsLinearRules.h); CS 1.9 and Open Shaders are read as before.
			CsLinearRules::Input in;
			in.user = user;
			in.def = def;
			in.dllStrings = CsDllStrings();
			in.versionMajor = CsVersion().first;
			in.versionText = CsVersion().second;
			in.postProcessingIni = CsFeatureIni(L"PostProcessing.ini");
			in.linearLightingIni = CsFeatureIni(L"LinearLighting.ini");
			in.effects11Ini = CsFeatureIni(L"Effects11.ini");
			in.effects11Preset = CsEffects11Preset(user);
			const auto ll = CsLinearRules::Decide(in);
			const bool llOn = ll.on;
			colorSpace = llOn ? 1 : 0;
			logger::info("weather fog: CS Linear Lighting {} ({}{}{})", llOn ? "on" : "off", ll.reason, ll.assumed.empty() ? "" : "; assumed: ", ll.assumed);
			if (static bool said = false; !said && llOn && CsPreExposes()) {
				said = true;
				logger::warn("weather fog: this Community Shaders build pre-exposes the scene (PreExposure.hlsli found) and Linear "
							 "Lighting is on: the fog's brightness is not matched to it yet and may look too bright or too dark");
			}
			if (def.empty() && user.empty()) {
				{
					const std::scoped_lock lock(g_lock);
					g_csFogState = {};
					g_csFogState.csLoaded = true;
				}
				logger::info("weather fog: CS settings not readable ({}, {}); CS height fog link off (Linear Lighting as above)", PathText(CsDefault()),
					PathText(CsSettings()));
				g_csFactor = csFactor;
				g_autoColorSpace = colorSpace;
				return;
			}
			// Fallbacks are CS's struct defaults (ExponentialHeightFog.h; boot list: not disabled).
			using CsLinearRules::CsValue;
			// CS 2.0's Feature::Load also requires this Data/Shaders/Features manifest, including bundled features.
			// Match Linear Lighting: a failed filesystem query is unknown, not proof that the feature is absent.
			const bool   ehfInstalled = CsFeatureIni(L"ExponentialHeightFog.ini") != CsLinearRules::File::kMissing;
			const bool   ehfDisabledAtBoot = CsValue(def, user, "Disable at Boot", "ExponentialHeightFog", 0.0) != 0.0;
			const bool   ehfOn = ehfInstalled && !ehfDisabledAtBoot && CsValue(def, user, "Exponential Height Fog", "enabled", 0.0) != 0.0;
			const double density = CsValue(def, user, "Exponential Height Fog", "fogDensity", 0.005);
			const double noVanilla = CsValue(def, user, "Exponential Height Fog", "disableVanillaFog", 1.0);
			const bool   useVanilla = CsValue(def, user, "Exponential Height Fog", "useVanillaFogSettings", 1.0) != 0.0;
			const bool   volOn = ehfOn && CsValue(def, user, "Exponential Height Fog", "volumetricFogEnabled", 0.0) != 0.0;
			const double volLocal = CsValue(def, user, "Exponential Height Fog", "volumetricLocalLightScatteringIntensity", 1.0);
			const double density2 = CsValue(def, user, "Exponential Height Fog", "fogDensity2", 0.0);
			const double volNoise = CsValue(def, user, "Exponential Height Fog", "volumetricFogNoiseScale", 0.0);
			CsFogState st{};
			st.csLoaded = true;
			st.heightFogOn = ehfOn;
			st.volumetricOn = volOn;
			st.volumetricLocalLight = volOn && volLocal > 0.01;
			st.secondLayerOn = ehfOn && density2 > 1.0e-5;
			st.volumetricNoiseOn = volOn && volNoise > 1.0e-6;
			st.useVanillaFog = useVanilla;
			st.fogDensity = static_cast<float>(density);
			{
				const std::scoped_lock lock(g_lock);
				g_csFogState = st;
			}
			if (Settings::weatherFollowCs && ehfOn && Settings::weatherCsReference > 0.0f) {
				if (Settings::weatherCsAutoCompat) {
					// With CsAutoCompat, do not amplify by unused fogDensity when CS follows vanilla fog settings,
					// and keep manual density scaling gently bounded so thick CS height fog does not double-stack.
					csFactor = useVanilla ? 1.0f : std::clamp(static_cast<float>(density) / Settings::weatherCsReference, 0.5f, 1.25f);
				} else {
					csFactor = std::clamp(static_cast<float>(density) / Settings::weatherCsReference, 0.0f, 4.0f);
				}
			}
			g_csFactor = csFactor;
			g_autoColorSpace = colorSpace;
			logger::info("weather fog: CS height fog {} (density {:.4f}, vanilla fog {}, useVanilla {}, volFog {}, volLights {}, layer2 {}, volNoise {}), CS factor {:.2f}, CsAutoCompat {}",
				ehfOn ? "on" : "off", density, noVanilla != 0.0 ? "off" : "on", useVanilla ? "on" : "off",
				volOn ? "on" : "off", st.volumetricLocalLight ? "on" : "off", st.secondLayerOn ? "on" : "off",
				st.volumetricNoiseOn ? "on" : "off", csFactor, Settings::weatherCsAutoCompat ? "on" : "off");
			if (st.secondLayerOn || st.volumetricNoiseOn) {
				logger::warn("weather fog: CS Exponential Height Fog has {} enabled; this visually overlaps GroundFog's 3D ground layer (recommended: set CS Second Fog Layer density / Volumetric Noise scale to 0)",
					st.secondLayerOn && st.volumetricNoiseOn ? "Second Fog Layer and Volumetric Noise" : (st.secondLayerOn ? "Second Fog Layer" : "Volumetric Noise"));
			}
		}

		WeatherRules::Params MakeParams()
		{
			WeatherRules::Params p;
			int bad = 0;
			p.rules = WeatherRules::ParseRules(Settings::GetString("Weather", "Rules", WeatherRules::kDefaultRules), &bad);
			if (bad > 0) {
				logger::warn("weather fog: {} entries of [Weather] Rules are not 'word:number' and were skipped", bad);
			}
			for (const auto& [key, value] : Settings::Section("WeatherOverrides")) {
				float f = 0.0f;
				if (!WeatherRules::ParseFloat(value, f)) {
					logger::warn("weather fog: [WeatherOverrides] {} = '{}' is not a number; skipped", key, value);
					continue;
				}
				p.overrides.push_back({ WeatherRules::NormalizeOverrideKey(key), f });
			}
			p.flagPleasant = Settings::weatherFlagPleasant;
			p.flagCloudy = Settings::weatherFlagCloudy;
			p.flagRainy = Settings::weatherFlagRainy;
			p.flagSnow = Settings::weatherFlagSnow;
			p.farReference = Settings::weatherFarReference;
			return p;
		}

		// WeatherRules::DayFogShare for the sky now (user 2026-11-14 under Azurite's SkyrimFog at 06:00: "일반 안개 없이
		// 땅안개만 있으니 이상하네"). Both distances carry GameFogScale, so the ratio does not.
		float DayFogShare(const RE::Sky* a_sky)
		{
			if (!a_sky || !a_sky->currentWeather) {
				return 1.0f;
			}
			const float now = a_sky->currentWeather->fogData.dayFar;
			const float last = a_sky->lastWeather ? a_sky->lastWeather->fogData.dayFar : now;
			return WeatherRules::DayFogShare(now, last, a_sky->currentWeatherPct, a_sky->fogFar);
		}

		float FactorOf(const RE::TESWeather* a_w)
		{
			if (!a_w) {
				return 1.0f;
			}
			const auto it = g_factor.find(a_w->GetFormID());
			return it == g_factor.end() ? 1.0f : it->second;
		}
	}

	void Build()
	{
		DetectRenderer();
		auto* data = RE::TESDataHandler::GetSingleton();
		if (!data) {
			return;
		}
		const auto params = MakeParams();
		std::unordered_map<RE::FormID, float>       factors;
		std::unordered_map<RE::FormID, std::string> names;
		int noEditorId = 0;
		for (auto* w : data->GetFormArray<RE::TESWeather>()) {
			if (!w) {
				continue;
			}
			WeatherRules::Weather info;
			info.editorID = EditorIDOf(w);
			if (const auto* file = w->GetFile(0)) {
				info.plugin = std::string(file->GetFilename());
			}
			info.localFormID = w->GetLocalFormID();
			const auto flags = w->data.flags;
			info.pleasant = flags.any(RE::TESWeather::WeatherDataFlag::kPleasant);
			info.cloudy = flags.any(RE::TESWeather::WeatherDataFlag::kCloudy);
			info.rainy = flags.any(RE::TESWeather::WeatherDataFlag::kRainy);
			info.snow = flags.any(RE::TESWeather::WeatherDataFlag::kSnow);
			info.dayFar = w->fogData.dayFar / std::max(GameFog::ScaleFor(w), 0.01f);
			const auto r = WeatherRules::FactorFor(info, params);
			noEditorId += info.editorID.empty() ? 1 : 0;
			factors[w->GetFormID()] = r.factor;
			names[w->GetFormID()] = info.editorID.empty() ? std::format("{}|{:06X}", info.plugin, info.localFormID) : info.editorID;
			logger::info("weather fog: {:<32} {}|{:06X} flags {}{}{}{} dayFar {:>7.0f} -> {:.2f} ({})", names[w->GetFormID()], info.plugin,
				info.localFormID, info.pleasant ? "P" : "-", info.cloudy ? "C" : "-", info.rainy ? "R" : "-", info.snow ? "S" : "-", info.dayFar,
				r.factor, r.how);
		}
		ReadCommunityShaders();
		{
			const std::scoped_lock lock(g_lock);
			g_factor = std::move(factors);
			g_name = std::move(names);
		}
		logger::info("weather fog: {} weathers, {} without an EditorID (they fall back to flags; po3 Tweaks or a similar EditorID mod fixes that)",
			g_factor.size(), noEditorId);
	}

	void RequestBuild()
	{
		if (g_pending.exchange(true)) {
			return;
		}
		if (const auto* tasks = SKSE::GetTaskInterface()) {
			tasks->AddTask([]() {
				g_pending = false;
				Build();
			});
		} else {
			g_pending = false;
		}
	}

	// CS settings changed on disk (CS menu save, or the file created or removed): rebuild. Runs even with the weather
	// link off, because the automatic colour space comes from the same file. Limit: CS's in-memory per-weather
	// values are not followed.
	void WatchCsSettings()
	{
		const auto t = std::chrono::steady_clock::now();
		if (g_renderer.load() != Renderer::kCommunityShaders || t - g_lastCsCheck <= std::chrono::seconds(5)) {
			return;
		}
		g_lastCsCheck = t;
		std::error_code ec;
		const auto      wt = std::filesystem::last_write_time(CsSettings(), ec);
		const bool      exists = !ec;
		// The first check also rebuilds once: the file may have changed between the startup Build and this check
		// (e.g. a CS menu save indoors, where the fog does not run).
		if (!g_csChecked || exists != g_csExisted || (exists && wt != g_csWriteTime)) {
			RequestBuild();
		}
		g_csChecked = true;
		g_csExisted = exists;
		if (exists) {
			g_csWriteTime = wt;
		}
	}

	float CurrentFactor()
	{
		if (!Settings::weatherFog) {
			return 1.0f;
		}
		float target = 1.0f;
		if (auto* sky = RE::Sky::GetSingleton()) {
			const std::scoped_lock lock(g_lock);
			const float now = FactorOf(sky->currentWeather);
			const float last = sky->lastWeather ? FactorOf(sky->lastWeather) : now;
			const float pct = std::clamp(std::isfinite(sky->currentWeatherPct) ? sky->currentWeatherPct : 1.0f, 0.0f, 1.0f);
			target = WeatherRules::ApplyDayShare(last + (now - last) * pct, DayFogShare(sky)) * g_csFactor.load();
		}
		const auto t = std::chrono::steady_clock::now();
		if (g_resetSmooth.exchange(false)) {
			g_smoothed = -1.0f;   // a loaded game starts at its own weather, not a blend from the last one
		}
		if (g_smoothed < 0.0f) {
			g_smoothed = target;
		} else {
			const float dt = std::min(std::chrono::duration<float>(t - g_lastTime).count(), 1.0f);
			g_smoothed += (target - g_smoothed) * (1.0f - std::exp(-dt / kSmoothSeconds));
		}
		g_lastTime = t;
		return g_smoothed;
	}

	float CsFactor()
	{
		return Settings::weatherFog ? g_csFactor.load() : 1.0f;
	}

	std::string Describe()
	{
		auto* sky = RE::Sky::GetSingleton();
		if (!sky) {
			return "no sky";
		}
		const std::scoped_lock lock(g_lock);
		auto name = [&](const RE::TESWeather* a_w) -> std::string {
			if (!a_w) return "none";
			const auto it = g_name.find(a_w->GetFormID());
			return it == g_name.end() ? std::format("{:08X}", a_w->GetFormID()) : it->second;
		};
		return std::format("weather {} ({:.2f}) <- {} ({:.2f}) at {:.0f}%, game fog far {:.0f} (day share {:.2f}), CS x{:.2f}, applied {:.2f}",
			name(sky->currentWeather), FactorOf(sky->currentWeather), name(sky->lastWeather), FactorOf(sky->lastWeather),
			sky->currentWeatherPct * 100.0f, sky->fogFar, DayFogShare(sky), g_csFactor.load(), g_smoothed);
	}

	CsFogState GetCsFogState()
	{
		const std::scoped_lock lock(g_lock);
		return g_csFogState;
	}

	int      AutoColorSpace() { return g_autoColorSpace.load(); }
	void     OnGameLoad() { g_resetSmooth = true; }
}
