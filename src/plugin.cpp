#include "PCH.h"

#include "FogRenderer.h"
#include "GameFog.h"
#include "WeatherFog.h"
#include "Hooks.h"
#include "IndoorProbe.h"
#include "InteriorGate.h"
#include "SelfTest.h"
#include "WindField.h"
#include "Settings.h"
#include "Menu.h"
#include "ShaderCache.h"

namespace
{
	void SetupLog()
	{
		auto path = logger::log_directory();
		if (!path) {
			return;
		}
		*path /= "GroundFog.log";
		// A log folder that cannot be written, or a path outside the system code page, throws here: the plugin then
		// runs without a log file instead of failing to load (GPT review 2026-11-25).
		try {
			auto sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>(path->string(), true);
			auto log = std::make_shared<spdlog::logger>("global", std::move(sink));
			log->set_level(spdlog::level::info);
			log->flush_on(spdlog::level::info);
			spdlog::set_default_logger(std::move(log));
			spdlog::set_pattern("[%H:%M:%S.%e] [%l] %v");
		} catch (const std::exception& e) {
			OutputDebugStringA(("GroundFog: no log file: "s + e.what() + "\n").c_str());
		}
	}

	bool g_running = false;   // hooks installed at load (Enable was 1)

	// With Enable = 0 at load only the settings page is registered: nothing else is installed (Codex review 2026-11-17:
	// the page vanished with it, so it could not switch the fog back on).
	void OnMessageOff(SKSE::MessagingInterface::Message* a_msg)
	{
		if (a_msg->type == SKSE::MessagingInterface::kDataLoaded) {
			Menu::Register(false);
		}
	}

	void OnMessage(SKSE::MessagingInterface::Message* a_msg)
	{
		switch (a_msg->type) {
		case SKSE::MessagingInterface::kDataLoaded:
			WindField::RegisterEvents();
			if (IndoorProbe::Active()) IndoorProbe::Register();   // as kept at game start by Hooks::Install
			if (InteriorGate::Active()) InteriorGate::Register();   // likewise ([Interior] Enable)
			// Asked for here, written by the first frame's render hook on the main thread (GameFog::RunPending): this
			// message can arrive on the game's loading thread. 1 = records untouched.
			GameFog::RequestApply(Settings::gameFogScale);
			WeatherFog::Build();
			SelfTest::ReportLoad();
			Menu::Register(g_running);
			break;
		case SKSE::MessagingInterface::kPreLoadGame:
		case SKSE::MessagingInterface::kNewGame:
			FogRenderer::Reset();
			WindField::Reset();
			if (IndoorProbe::Active()) IndoorProbe::Reset();   // [Debug] IndoorProbe: a load into the same interior is measured again
			if (InteriorGate::Active()) InteriorGate::Reset();   // and decided again
			break;
		case SKSE::MessagingInterface::kPostLoadGame:
			// Again once the load is done: a Tick between kPreLoadGame and the real cell swap could have decided the old cell
			// (same id as the loaded one) from the state before the load (code review of caff8ba). The gate only.
			if (InteriorGate::Active()) InteriorGate::Reset();
			break;
		default:
			break;
		}
	}
}

SKSEPluginInfo(
	.Version = REL::Version{ 0, 4, 2, 0 },
	.Name = "GroundFog"sv,
	.RuntimeCompatibility = SKSE::VersionIndependence::AddressLibrary)

SKSEPluginLoad(const SKSE::LoadInterface* a_skse)
{
	SetupLog();
	// Skyrim VR is runtime 1.4.x. Each build knows only its own game's addresses, so each declines the other game
	// before anything looks one up.
	const bool vrRuntime = a_skse->RuntimeVersion()[0] == 1 && a_skse->RuntimeVersion()[1] == 4;
#if defined(EXCLUSIVE_SKYRIM_VR)
	if (!vrRuntime) {
		logger::error("this is the Skyrim VR build of GroundFog (runtime {} is not VR); install the SE/AE file instead. Not loaded",
			a_skse->RuntimeVersion().string());
		return false;
	}
#else
	if (vrRuntime) {
		logger::error("this GroundFog build does not support Skyrim VR (runtime {}); install the VR file instead. Not loaded",
			a_skse->RuntimeVersion().string());
		return false;
	}
#endif
	SKSE::Init(a_skse, false);  // false: keep our own log set up above
#if defined(EXCLUSIVE_SKYRIM_VR)
	logger::info("GroundFog 0.4.2 (Skyrim VR) loading on runtime {}", a_skse->RuntimeVersion().string());
#else
	logger::info("GroundFog 0.4.2 loading on runtime {}", a_skse->RuntimeVersion().string());
#endif

	Settings::Load();
	if (Settings::enable) {
		// As early as possible: the renderer's first draw comes before kDataLoaded (in game 2026-11-08: 2.6 s on the render
		// thread with nothing cached yet). D3DCompile needs no device.
		// the shipped shaders (Data/SKSE/Plugins/GroundFogShaders, made at build time), then the code kept between starts
		// beside the log (outside MO2's virtual folders, so nothing lands in overwrite)
		{
			wchar_t     exe[MAX_PATH]{};
			const DWORD n = GetModuleFileNameW(nullptr, exe, MAX_PATH);
			if (n > 0 && n < MAX_PATH) {
				ShaderCache::SetShippedDir(std::filesystem::path(exe).parent_path() / L"Data" / L"SKSE" / L"Plugins" / L"GroundFogShaders");
			}
		}
		if (auto dir = logger::log_directory()) {
			*dir /= "GroundFogShaderCache";
			if (!ShaderCache::SetDiskDir(*dir)) {
				logger::warn("shader disk cache: {} could not be made; shaders are compiled at every start", dir->string());
			}
		}
		FogRenderer::PrecompileShaders();
	}
	Settings::LogAll();
	if (!Settings::enable) {
		logger::info("Enable=0 in GroundFog.ini: nothing installed but the settings page");
		if (auto* messaging = SKSE::GetMessagingInterface()) {
			messaging->RegisterListener(OnMessageOff);
		}
		return true;
	}
	g_running = true;

	Hooks::Install();
	WindField::Install();

	if (auto* messaging = SKSE::GetMessagingInterface(); !messaging || !messaging->RegisterListener(OnMessage)) {
		logger::warn("could not register the SKSE message listener; save loads will not reset the height cache");
	}
	return true;
}
