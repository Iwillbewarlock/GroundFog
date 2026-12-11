#pragma once

// Stylized fog textures (Data/SKSE/Plugins/GroundFogTextures): PNG files decoded with WIC into R8G8B8A8_UNORM
// textures the raymarch reads (RaymarchShaders.h t26 StylizedMaskTex, t27 StylizedLutTex).
//   stylized_mask.png  512 x 512 RGBA, seamless, every channel averaging 0.5: R ribbons, G swirls (rotated 90 degrees),
//                      B wisp tips, A crevice shade ([Render] StylizedMaskStrength)
//   stylized_lut.png   256 x 96 RGB(A), sRGB, three 32-row bands: outdoor day, indoor dungeon, dusk / night
//                      ([Render] StylizedLutStrength)
// UNORM, not _SRGB: the mask is data and the composite decodes the ramp itself. The pixels are straight (not
// premultiplied) RGBA, so the mask's A channel never scales its R, G and B. Header-only: the plugin (FogRenderer.cpp)
// and the offline check (FogShaderCheck) include it; both link windowscodecs.lib and ole32.lib.
// A missing or broken file gives false and null pointers, never an exception.

// The plugin's PCH.h #undefs windows.h's empty near / far macros; SDK headers that spell FAR as far need them back while
// they are read (push/pop restores the previous state, defined or not).
#pragma push_macro("near")
#pragma push_macro("far")
#ifndef near
#	define near
#endif
#ifndef far
#	define far
#endif
#include <d3d11.h>
#include <objbase.h>   // CoInitializeEx (WIN32_LEAN_AND_MEAN keeps it out of windows.h)
#include <wincodec.h>
#include <wrl/client.h>
#pragma pop_macro("far")
#pragma pop_macro("near")

#include <cstdint>
#include <filesystem>
#include <system_error>
#include <vector>

namespace StylizedTextures
{
	inline constexpr UINT kMaxSide = D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION;   // 16384

	// Decodes an image file (PNG or any format WIC reads) into tightly packed straight RGBA8, rows top to bottom.
	// False (a_pixels empty, a_w = a_h = 0) if the file is missing, unreadable, empty or larger than kMaxSide.
	// COM is initialised (multithreaded) for the call if the thread has none; a thread already in another apartment
	// (RPC_E_CHANGED_MODE) is used as it is, and COM is shut down again only if this call started it.
	inline bool DecodeRgba8(const std::filesystem::path& a_path, std::vector<std::uint8_t>& a_pixels, UINT& a_w, UINT& a_h)
	{
		a_pixels.clear();
		a_w = a_h = 0;
		std::error_code ec;
		if (!std::filesystem::is_regular_file(a_path, ec)) {
			return false;
		}
		const HRESULT hrCo = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
		struct ComScope
		{
			bool uninit;
			~ComScope()
			{
				if (uninit) CoUninitialize();
			}
		} comScope{ hrCo == S_OK || hrCo == S_FALSE };
		bool ok = false;
		{
			using Microsoft::WRL::ComPtr;
			ComPtr<IWICImagingFactory>    factory;
			ComPtr<IWICBitmapDecoder>     decoder;
			ComPtr<IWICBitmapFrameDecode> frame;
			ComPtr<IWICFormatConverter>   converter;
			UINT                          w = 0, h = 0;
			if (SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(factory.GetAddressOf()))) &&
				SUCCEEDED(factory->CreateDecoderFromFilename(a_path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, decoder.GetAddressOf())) &&
				SUCCEEDED(decoder->GetFrame(0, frame.GetAddressOf())) && SUCCEEDED(frame->GetSize(&w, &h)) &&
				w > 0 && h > 0 && w <= kMaxSide && h <= kMaxSide &&
				SUCCEEDED(factory->CreateFormatConverter(converter.GetAddressOf())) &&
				SUCCEEDED(converter->Initialize(frame.Get(), GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom))) {
				const UINT stride = w * 4u;
				const UINT size = stride * h;   // <= 16384 * 4 * 16384 = 2^30, fits UINT
				try {
					a_pixels.resize(size);
				} catch (...) {
					a_pixels.clear();
					return false;
				}
				if (SUCCEEDED(converter->CopyPixels(nullptr, stride, size, a_pixels.data()))) {
					a_w = w;
					a_h = h;
					ok = true;
				} else {
					a_pixels.clear();
				}
			}
		}   // COM objects released before comScope.~ComScope() calls CoUninitialize
		return ok;
	}

	// Loads an image file into an immutable R8G8B8A8_UNORM texture and its shader view. a_tex and a_srv are overwritten
	// (not released): null on failure, else new references the caller releases. a_w / a_h (optional) get the size.
	inline bool LoadTexture(ID3D11Device* a_device, const std::filesystem::path& a_path, ID3D11Texture2D*& a_tex, ID3D11ShaderResourceView*& a_srv,
		UINT* a_w = nullptr, UINT* a_h = nullptr)
	{
		a_tex = nullptr;
		a_srv = nullptr;
		if (a_w) *a_w = 0;
		if (a_h) *a_h = 0;
		if (!a_device) {
			return false;
		}
		std::vector<std::uint8_t> pixels;
		UINT                      w = 0, h = 0;
		if (!DecodeRgba8(a_path, pixels, w, h)) {
			return false;
		}
		D3D11_TEXTURE2D_DESC desc{};
		desc.Width = w;
		desc.Height = h;
		desc.MipLevels = 1;
		desc.ArraySize = 1;
		desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
		desc.SampleDesc.Count = 1;
		desc.Usage = D3D11_USAGE_IMMUTABLE;
		desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
		const D3D11_SUBRESOURCE_DATA init{ pixels.data(), w * 4u, 0 };
		if (FAILED(a_device->CreateTexture2D(&desc, &init, &a_tex))) {
			a_tex = nullptr;
			return false;
		}
		if (FAILED(a_device->CreateShaderResourceView(a_tex, nullptr, &a_srv))) {
			a_srv = nullptr;
			a_tex->Release();
			a_tex = nullptr;
			return false;
		}
		if (a_w) *a_w = w;
		if (a_h) *a_h = h;
		return true;
	}

	// One file and its texture, reloaded when the file's modification time changes (or it appears / disappears).
	struct Slot
	{
		ID3D11Texture2D*                tex{ nullptr };
		ID3D11ShaderResourceView*       srv{ nullptr };
		std::filesystem::file_time_type time{};
		bool                            seen{ false };   // the file existed at the last check (srv may still be null: it did not decode)
		UINT                            w{ 0 };
		UINT                            h{ 0 };

		void Release()
		{
			if (srv) srv->Release();
			if (tex) tex->Release();
			srv = nullptr;
			tex = nullptr;
			w = h = 0;
		}

		// True if the texture changed (loaded, replaced or dropped). A file that fails to decode is not retried until its
		// time changes, so a broken file costs one attempt, not one per check.
		bool Refresh(ID3D11Device* a_device, const std::filesystem::path& a_path)
		{
			std::error_code ec;
			const bool      exists = std::filesystem::is_regular_file(a_path, ec);
			const auto      t = exists ? std::filesystem::last_write_time(a_path, ec) : std::filesystem::file_time_type{};
			if (!exists || ec) {
				const bool had = seen || srv;
				Release();
				seen = false;
				time = {};
				return had;
			}
			if (seen && t == time) {
				return false;
			}
			ID3D11Texture2D*          newTex = nullptr;
			ID3D11ShaderResourceView* newSrv = nullptr;
			UINT                      newW = 0, newH = 0;
			if (LoadTexture(a_device, a_path, newTex, newSrv, &newW, &newH)) {
				Release();
				tex = newTex;
				srv = newSrv;
				w = newW;
				h = newH;
				seen = true;
				time = t;
				return true;
			}
			// Transient read/decode/GPU error: keep the previously loaded SRV alive and leave seen/time unchanged
			// when we had one, or record failure once if none was loaded yet.
			if (!srv) {
				seen = true;
				time = t;
			}
			return false;
		}
	};

	inline constexpr const wchar_t* kFolder = L"GroundFogTextures";
	inline constexpr const wchar_t* kMaskFile = L"stylized_mask.png";
	inline constexpr const wchar_t* kLutFile = L"stylized_lut.png";

	// The two stylized textures under <plugin folder>/GroundFogTextures. Not thread-safe: one owner (the render thread).
	struct Set
	{
		Slot mask;
		Slot lut;

		// Checks both files' times and reloads what changed. Returns true if either texture changed.
		bool ReloadIfChanged(ID3D11Device* a_device, const std::filesystem::path& a_pluginDir)
		{
			const std::filesystem::path dir = a_pluginDir / kFolder;
			const bool                  m = mask.Refresh(a_device, dir / kMaskFile);
			const bool                  l = lut.Refresh(a_device, dir / kLutFile);
			return m || l;
		}

		ID3D11ShaderResourceView* MaskSrv() const { return mask.srv; }
		ID3D11ShaderResourceView* LutSrv() const { return lut.srv; }

		void Release()
		{
			mask.Release();
			lut.Release();
			mask.seen = lut.seen = false;
			mask.time = lut.time = {};
		}
	};
}
