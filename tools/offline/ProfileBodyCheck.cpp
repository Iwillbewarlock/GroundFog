// Offline check of the low layer's body profile (BodyProfile, RaymarchShaders GROUNDFOG_PROFILE_CORE), on WARP:
//   1. BodyProfile 0 golden hashes: every shipped reader of the low-layer profile on fixed inputs (the SunCols kernel, the
//      march in 7 configurations from 4 cameras, the glow pass over it, the sink and drop marches, GrassCover, and the
//      composite core's FogSigmaAt and GlowSigmaAt), each output's float bytes hashed (FNV-1a 64) against the value recorded
//      at 52e5f0b, where profile 0 was still bit for bit 36d6062 (the scratch harness of 04de24c). They pin the 0.4.1 look
//      while the soft profiles change. Re-record one only when its profile-0 output is meant to change, and say why. As
//      RaymarchCheck's TC0 hash: the result of this PC's d3dcompiler_47 and WARP, another Windows build may give others.
//   2. The glow's fog read is continuous across the plain top (review of 52e5f0b, Neon): GlowSigmaAt takes the plain profile
//      under col.x and the full fluff read over it; with profile 2 the plain read is 0 at col.x and the full one is not.
//      Also (review 2 of 52e5f0b): every sample finite and >= 0, the full read itself from the plain top up, the plain
//      profile under the band, fog on the billows over the top; BodyProfile 0, 1, 2 x TopClumps 0, 1, 2.
//   3. The soft tops' pieces (review 2 of 52e5f0b): BillowShadeSpan at profiles 1 and 2 (continuous at the plain top, 0 at
//      the billow's top), FluffWisp at profiles 1 and 2 (0 at the top, > 0 in the band; profile 0 full strength at the
//      top), FluffTop with TopClumps 2 (finite, within its +-kFluffBillow range, reaching both ends).
// Called from FogShaderCheck's main. Limits set before the first run (item 2: 0.02 x the column's mean density; the others
// as each check says).

#include "FogSightMath.h"
#include "NoiseVolume.h"
#include "RaymarchShaders.h"

#include <DirectXMath.h>
#include <d3d11.h>
#include <d3d11shader.h>
#include <d3dcompiler.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace
{
	using namespace DirectX;

	int                  g_fail = 0;
	ID3D11Device*        g_dev = nullptr;
	ID3D11DeviceContext* g_ctx = nullptr;
	constexpr int        kGrid = 64;
	constexpr float      kExtent = 8192.0f;
	constexpr float      kOrigin = -4096.0f;

	void Check(bool a_ok, const char* a_name, const std::string& a_detail)
	{
		std::printf("%s %s : %s\n", a_ok ? "PASS" : "FAIL", a_name, a_detail.c_str());
		if (!a_ok) ++g_fail;
	}

	std::string F(double a_v)
	{
		char b[40];
		std::snprintf(b, sizeof(b), "%.6f", a_v);
		return b;
	}

	std::string Hex(std::uint64_t a_v)
	{
		char b[24];
		std::snprintf(b, sizeof(b), "%016llx", static_cast<unsigned long long>(a_v));
		return b;
	}

	template <class T>
	void Rel(T*& a_p)
	{
		if (a_p) {
			a_p->Release();
			a_p = nullptr;
		}
	}

	struct Fnv
	{
		std::uint64_t h = 0xcbf29ce484222325ull;
		void          Add(const std::vector<float>& a_v)
		{
			const auto* b = reinterpret_cast<const unsigned char*>(a_v.data());
			for (std::size_t i = 0; i < a_v.size() * sizeof(float); ++i) h = (h ^ b[i]) * 0x100000001b3ull;
		}
	};

	ID3DBlob* Compile(const std::string& a_body, const char* a_target, const D3D_SHADER_MACRO* a_defs = nullptr)
	{
		const std::string src = std::string(RaymarchShaders::kCommon) + a_body;
		ID3DBlob *        code = nullptr, *err = nullptr;
		const HRESULT     hr = D3DCompile(src.data(), src.size(), "GroundFogRay", a_defs, nullptr, "main", a_target, D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &err);
		if (FAILED(hr)) {
			std::printf("FAIL profile body check: %s did not compile: %s\n", a_target, err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
			++g_fail;
			Rel(err);
			return nullptr;
		}
		Rel(err);
		return code;
	}

	ID3D11Texture2D* Tex2D(UINT a_w, UINT a_h, DXGI_FORMAT a_f, const void* a_init, UINT a_pitch, UINT a_bind, ID3D11ShaderResourceView** a_srv = nullptr,
		ID3D11RenderTargetView** a_rtv = nullptr, ID3D11UnorderedAccessView** a_uav = nullptr)
	{
		D3D11_TEXTURE2D_DESC d{};
		d.Width = a_w;
		d.Height = a_h;
		d.MipLevels = d.ArraySize = 1;
		d.Format = a_f;
		d.SampleDesc.Count = 1;
		d.BindFlags = a_bind;
		D3D11_SUBRESOURCE_DATA s{ a_init, a_pitch, 0 };
		ID3D11Texture2D*       t = nullptr;
		g_dev->CreateTexture2D(&d, a_init ? &s : nullptr, &t);
		if (a_srv) g_dev->CreateShaderResourceView(t, nullptr, a_srv);
		if (a_rtv) g_dev->CreateRenderTargetView(t, nullptr, a_rtv);
		if (a_uav) g_dev->CreateUnorderedAccessView(t, nullptr, a_uav);
		return t;
	}

	std::vector<float> Read(ID3D11Texture2D* a_t, UINT a_w, UINT a_h, UINT a_ch)
	{
		D3D11_TEXTURE2D_DESC d{};
		a_t->GetDesc(&d);
		d.Usage = D3D11_USAGE_STAGING;
		d.BindFlags = 0;
		d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
		ID3D11Texture2D* st = nullptr;
		g_dev->CreateTexture2D(&d, nullptr, &st);
		g_ctx->CopyResource(st, a_t);
		std::vector<float>       out(static_cast<std::size_t>(a_w) * a_h * a_ch);
		D3D11_MAPPED_SUBRESOURCE m{};
		g_ctx->Map(st, 0, D3D11_MAP_READ, 0, &m);
		for (UINT y = 0; y < a_h; ++y) std::memcpy(&out[static_cast<std::size_t>(y) * a_w * a_ch], static_cast<const char*>(m.pData) + y * m.RowPitch, sizeof(float) * a_w * a_ch);
		g_ctx->Unmap(st, 0);
		Rel(st);
		return out;
	}

	float Smooth(float a_x, float a_y, float a_s)   // a smooth deterministic field, 0 - 1
	{
		return 0.5f + 0.25f * std::sin(a_x / a_s * 1.7f + 0.3f) * std::cos(a_y / a_s * 1.3f - 0.7f) + 0.25f * std::sin((a_x + a_y) / a_s * 0.9f + 1.1f);
	}

	struct Scene
	{
		std::vector<float>         col, up, vel, fog;
		ID3D11ShaderResourceView * colSrv = nullptr, *upSrv = nullptr, *velSrv = nullptr, *fogSrv = nullptr, *noiseSrv = nullptr;
		ID3D11Texture2D *          colTex = nullptr, *upTex = nullptr, *velTex = nullptr, *fogTex = nullptr;
		ID3D11Texture3D*           noiseTex = nullptr;
		ID3D11SamplerState *       lin = nullptr, *wrap = nullptr, *cmp = nullptr;
		NoiseVolume::Stats         stats;
		~Scene()
		{
			Rel(colSrv), Rel(upSrv), Rel(velSrv), Rel(fogSrv), Rel(noiseSrv), Rel(colTex), Rel(upTex), Rel(velTex), Rel(fogTex), Rel(noiseTex);
			Rel(lin), Rel(wrap), Rel(cmp);
		}
	};

	// a_flatH > 0: level ground 0, every column H = a_flatH, W = H / 70, still air; else hills, a tall layer, wind, an
	// unknown texel and part-thinned fog (the hash scene)
	void MakeScene(Scene& s, float a_flatH)
	{
		const bool flat = a_flatH > 0.0f;
		s.col.resize(kGrid * kGrid * 4);
		s.up.assign(kGrid * kGrid * 2, 0.0f);
		s.vel.resize(kGrid * kGrid * 2);
		s.fog.resize(kGrid * kGrid * 2);
		for (int y = 0; y < kGrid; ++y) {
			for (int x = 0; x < kGrid; ++x) {
				const float wx = kOrigin + (x + 0.5f) * kExtent / kGrid, wy = kOrigin + (y + 0.5f) * kExtent / kGrid;
				const int   i = y * kGrid + x;
				const float n = Smooth(wx, wy, 900.0f);
				const float H = flat ? a_flatH : 120.0f + 300.0f * n;
				const float ground = flat ? 0.0f : 200.0f * Smooth(wx + 3000.0f, wy - 1200.0f, 1500.0f) - 60.0f;
				const float known = flat ? 1.0f : (x == 5 && y == 9 ? 0.0f : 1.0f);
				s.col[i * 4 + 0] = H;
				s.col[i * 4 + 1] = H / 70.0f * (flat ? 1.0f : 0.6f + 0.8f * Smooth(wy, wx, 400.0f)) * known;
				s.col[i * 4 + 2] = ground * known;
				s.col[i * 4 + 3] = known;
				if (!flat && n > 0.62f) {
					s.up[i * 2 + 0] = 500.0f * known;
					s.up[i * 2 + 1] = 2.0f * known;
				}
				s.vel[i * 2 + 0] = flat ? 0.0f : 30.0f + 90.0f * Smooth(wx, wy, 600.0f);
				s.vel[i * 2 + 1] = flat ? 0.0f : -20.0f + 40.0f * Smooth(wy, wx, 700.0f);
				s.fog[i * 2 + 0] = 1.0f;
				s.fog[i * 2 + 1] = flat ? 0.0f : -0.3f * Smooth(wx, wy, 500.0f);
			}
		}
		s.colTex = Tex2D(kGrid, kGrid, DXGI_FORMAT_R32G32B32A32_FLOAT, s.col.data(), kGrid * 16, D3D11_BIND_SHADER_RESOURCE, &s.colSrv);
		s.upTex = Tex2D(kGrid, kGrid, DXGI_FORMAT_R32G32_FLOAT, s.up.data(), kGrid * 8, D3D11_BIND_SHADER_RESOURCE, &s.upSrv);
		s.velTex = Tex2D(kGrid, kGrid, DXGI_FORMAT_R32G32_FLOAT, s.vel.data(), kGrid * 8, D3D11_BIND_SHADER_RESOURCE, &s.velSrv);
		s.fogTex = Tex2D(kGrid, kGrid, DXGI_FORMAT_R32G32_FLOAT, s.fog.data(), kGrid * 8, D3D11_BIND_SHADER_RESOURCE, &s.fogSrv);
		NoiseVolume::Create(g_dev, s.noiseTex, s.noiseSrv, s.wrap);
		s.stats = NoiseVolume::Measure(NoiseVolume::BuildValue());
		D3D11_SAMPLER_DESC sd{};
		sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
		sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
		sd.MaxLOD = D3D11_FLOAT32_MAX;
		g_dev->CreateSamplerState(&sd, &s.lin);
		sd.Filter = D3D11_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT;
		sd.ComparisonFunc = D3D11_COMPARISON_LESS_EQUAL;
		g_dev->CreateSamplerState(&sd, &s.cmp);
	}

	struct Cam
	{
		XMFLOAT3 eye, at;
		float    fovY;
	};

	// depth of the scene's column ground (nearest texel, 16-unit steps) and sky beyond
	std::vector<float> Depth(const XMMATRIX& a_vp, const XMMATRIX& a_inv, UINT a_w, UINT a_h, const Scene& s)
	{
		std::vector<float> d(static_cast<std::size_t>(a_w) * a_h, 1.0f);
		XMFLOAT4           e4;
		XMStoreFloat4(&e4, XMVector4Transform(XMVectorSet(0, 0, 1, 0), a_inv));
		const XMFLOAT3 eye{ e4.x / e4.w, e4.y / e4.w, e4.z / e4.w };
		for (UINT y = 0; y < a_h; ++y) {
			for (UINT x = 0; x < a_w; ++x) {
				const float nx = (x + 0.5f) / a_w * 2.0f - 1.0f, ny = 1.0f - (y + 0.5f) / a_h * 2.0f;
				XMFLOAT4    p;
				XMStoreFloat4(&p, XMVector4Transform(XMVectorSet(nx, ny, 0.5f, 1.0f), a_inv));
				XMFLOAT3    dir{ p.x / p.w - eye.x, p.y / p.w - eye.y, p.z / p.w - eye.z };
				const float len = std::sqrt(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
				dir = { dir.x / len, dir.y / len, dir.z / len };
				float t = -1.0f;
				for (float tt = 1.0f; tt < 20000.0f; tt += 16.0f) {
					const float wx = eye.x + dir.x * tt, wy = eye.y + dir.y * tt, wz = eye.z + dir.z * tt;
					const int   gx = static_cast<int>((wx - kOrigin) / kExtent * kGrid), gy = static_cast<int>((wy - kOrigin) / kExtent * kGrid);
					if (gx < 0 || gy < 0 || gx >= kGrid || gy >= kGrid) break;
					const int   i = gy * kGrid + gx;
					const float g = s.col[i * 4 + 3] > 0.5f ? s.col[i * 4 + 2] / s.col[i * 4 + 3] : -1e9f;
					if (wz <= g) {
						t = tt;
						break;
					}
				}
				if (t > 0.0f) {
					XMFLOAT4 c;
					XMStoreFloat4(&c, XMVector4Transform(XMVectorSet(eye.x + dir.x * t, eye.y + dir.y * t, eye.z + dir.z * t, 1.0f), a_vp));
					d[static_cast<std::size_t>(y) * a_w + x] = c.z / c.w;
				}
			}
		}
		return d;
	}

	void SetCam(RaymarchShaders::RayCB& a_rc, const Cam& a_c, UINT a_w, UINT a_h, XMMATRIX& a_vp, XMMATRIX& a_inv)
	{
		const XMMATRIX v = XMMatrixLookAtLH(XMLoadFloat3(&a_c.eye), XMLoadFloat3(&a_c.at), XMVectorSet(0, 0, 1, 0));
		const XMMATRIX p = XMMatrixPerspectiveFovLH(XMConvertToRadians(a_c.fovY), static_cast<float>(a_w) / a_h, 10.0f, 30000.0f);
		a_vp = v * p;
		a_inv = XMMatrixInverse(nullptr, a_vp);
		XMFLOAT4X4 inv;
		XMStoreFloat4x4(&inv, a_inv);
		std::memcpy(a_rc.invViewProj, &inv, sizeof(a_rc.invViewProj));
		a_rc.depth[2] = static_cast<float>(a_w);
		a_rc.depth[3] = static_cast<float>(a_h);
		a_rc.lowRes[0] = static_cast<float>(a_w);
		a_rc.lowRes[1] = static_cast<float>(a_h);
		a_rc.lowRes[2] = 1.0f;
	}

	// the shipped look's constants (Opacity 0.04, ProfileSteepness 1.5, Thickness 420, RaymarchSteps 24, SkySelfShade
	// 1.65), value noise with its statistics; a_body = BodyProfile
	RaymarchShaders::RayCB BaseRc(const Scene& s, float a_fluff, int a_topClumps, int a_body)
	{
		RaymarchShaders::RayCB rc{};
		rc.field[0] = kOrigin;
		rc.field[1] = kOrigin;
		rc.field[2] = kExtent;
		rc.field[3] = 1.0f;
		rc.box[0] = -300.0f;
		rc.box[1] = 420.0f * 2.8f + 200.0f;
		rc.box[2] = kExtent * 0.5f;
		rc.box[3] = 24.0f;
		rc.fog[0] = 0.04f;
		rc.fog[1] = 1.5f;
		rc.fluff[0] = a_fluff;
		rc.fluff[1] = a_fluff > 0.0f ? 1.65f : 0.0f;
		rc.fluff[2] = 420.0f;
		rc.fluff2[0] = 1.0f;
		rc.fluff2[1] = 1.0f;
		rc.fluff2[2] = 1.0f;
		rc.fluff3[0] = 30.0f;
		rc.fluff3[1] = 0.0f;
		rc.fluff3[2] = 20.0f;
		rc.flow[2] = s.stats.var[0];
		rc.flow[3] = s.stats.var[1];
		rc.flow2[0] = static_cast<float>(a_topClumps);
		rc.flow2[1] = s.stats.q10;
		rc.flow2[2] = s.stats.q90;
		rc.misc[3] = 13.7f;
		rc.farNoise[0] = 30.0f * 13.7f;
		rc.colorLow[0] = rc.colorLow[1] = rc.colorLow[2] = 0.5f;
		rc.colorHigh[0] = rc.colorHigh[1] = rc.colorHigh[2] = 0.9f;
		rc.body[0] = static_cast<float>(a_body);
		return rc;
	}

	void BindScene(bool a_cs, const Scene& s, ID3D11ShaderResourceView* a_depth, ID3D11ShaderResourceView* a_t2, ID3D11ShaderResourceView* a_sunCols)
	{
		ID3D11ShaderResourceView* r0[5]{ a_depth, s.colSrv, a_t2, nullptr, s.upSrv };
		ID3D11ShaderResourceView* rf[3]{ s.noiseSrv, s.velSrv, s.fogSrv };
		ID3D11SamplerState*       samps[3]{ s.lin, s.cmp, s.wrap };
		if (a_cs) {
			g_ctx->CSSetShaderResources(0, 5, r0);
			g_ctx->CSSetShaderResources(12, 1, &a_sunCols);
			g_ctx->CSSetShaderResources(14, 3, rf);
			g_ctx->CSSetSamplers(0, 3, samps);
		} else {
			g_ctx->PSSetShaderResources(0, 5, r0);
			g_ctx->PSSetShaderResources(12, 1, &a_sunCols);
			g_ctx->PSSetShaderResources(14, 3, rf);
			g_ctx->PSSetSamplers(0, 3, samps);
		}
	}

	std::vector<float> RunPs(ID3D11VertexShader* a_vs, ID3D11PixelShader* a_ps, ID3D11Buffer* a_cb, const RaymarchShaders::RayCB& a_rc, const Scene& s, UINT a_w, UINT a_h,
		const std::vector<float>& a_depth, ID3D11ShaderResourceView* a_t2, ID3D11ShaderResourceView* a_sunCols)
	{
		ID3D11ShaderResourceView* dSrv = nullptr;
		ID3D11Texture2D*          dTex = Tex2D(a_w, a_h, DXGI_FORMAT_R32_FLOAT, a_depth.data(), a_w * 4, D3D11_BIND_SHADER_RESOURCE, &dSrv);
		ID3D11RenderTargetView*   rtv = nullptr;
		ID3D11Texture2D*          out = Tex2D(a_w, a_h, DXGI_FORMAT_R32G32B32A32_FLOAT, nullptr, 0, D3D11_BIND_RENDER_TARGET, nullptr, &rtv);
		g_ctx->UpdateSubresource(a_cb, 0, nullptr, &a_rc, 0, 0);
		g_ctx->OMSetRenderTargets(1, &rtv, nullptr);
		const D3D11_VIEWPORT vp{ 0, 0, static_cast<float>(a_w), static_cast<float>(a_h), 0, 1 };
		g_ctx->RSSetViewports(1, &vp);
		g_ctx->IASetInputLayout(nullptr);
		g_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
		g_ctx->VSSetShader(a_vs, nullptr, 0);
		g_ctx->PSSetShader(a_ps, nullptr, 0);
		g_ctx->PSSetConstantBuffers(0, 1, &a_cb);
		BindScene(false, s, dSrv, a_t2, a_sunCols);
		g_ctx->Draw(3, 0);
		auto                      res = Read(out, a_w, a_h, 4);
		ID3D11ShaderResourceView* none[17]{};
		g_ctx->PSSetShaderResources(0, 17, none);
		ID3D11RenderTargetView* noRt = nullptr;
		g_ctx->OMSetRenderTargets(1, &noRt, nullptr);
		Rel(rtv);
		Rel(out);
		Rel(dSrv);
		Rel(dTex);
		return res;
	}

	// a compute kernel over the composite core (RWStructuredBuffer<float4> Out : u0, a_n threads in groups of 64)
	std::vector<float> RunKernel(ID3D11ComputeShader* a_cs, ID3D11Buffer* a_cb, const RaymarchShaders::RayCB& a_rc, const Scene& s, UINT a_n)
	{
		D3D11_BUFFER_DESC          od{ a_n * 16, D3D11_USAGE_DEFAULT, D3D11_BIND_UNORDERED_ACCESS, 0, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 16 };
		D3D11_BUFFER_DESC          sd{ a_n * 16, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 16 };
		ID3D11Buffer *             ob = nullptr, *sb = nullptr;
		ID3D11UnorderedAccessView* ou = nullptr;
		g_dev->CreateBuffer(&od, nullptr, &ob);
		g_dev->CreateBuffer(&sd, nullptr, &sb);
		g_dev->CreateUnorderedAccessView(ob, nullptr, &ou);
		g_ctx->UpdateSubresource(a_cb, 0, nullptr, &a_rc, 0, 0);
		g_ctx->CSSetShader(a_cs, nullptr, 0);
		g_ctx->CSSetConstantBuffers(0, 1, &a_cb);
		BindScene(true, s, nullptr, nullptr, nullptr);
		g_ctx->CSSetUnorderedAccessViews(0, 1, &ou, nullptr);
		g_ctx->Dispatch(a_n / 64, 1, 1);
		g_ctx->CopyResource(sb, ob);
		D3D11_MAPPED_SUBRESOURCE m{};
		g_ctx->Map(sb, 0, D3D11_MAP_READ, 0, &m);
		std::vector<float> v(static_cast<std::size_t>(a_n) * 4);
		std::memcpy(v.data(), m.pData, v.size() * sizeof(float));
		g_ctx->Unmap(sb, 0);
		ID3D11UnorderedAccessView* nu = nullptr;
		g_ctx->CSSetUnorderedAccessViews(0, 1, &nu, nullptr);
		ID3D11ShaderResourceView* none[17]{};
		g_ctx->CSSetShaderResources(0, 17, none);
		Rel(ou);
		Rel(ob);
		Rel(sb);
		return v;
	}

	ID3D11ComputeShader* MakeCs(const std::string& a_src)
	{
		ID3DBlob* b = Compile(a_src, "cs_5_0");
		if (!b) return nullptr;
		ID3D11ComputeShader* cs = nullptr;
		g_dev->CreateComputeShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, &cs);
		Rel(b);
		return cs;
	}

	// 1. The profile-0 golden hashes (see the file's head). Order: SunCols, march, glow, sink + drop, GrassCover, FogSigmaAt,
	//    GlowSigmaAt.
	void CheckProfileZeroGoldens(ID3D11VertexShader* a_vs, ID3D11Buffer* a_cb)
	{
		struct Golden
		{
			const char*   name;
			std::uint64_t value;
		};
		// recorded at 52e5f0b (BodyProfile 0 there = 36d6062's shaders bit for bit), WARP on Windows 11 26300. The glow pass
		// and GlowSigmaAt are split by Fluff.x (review 2 of 52e5f0b): with Fluff.x 0 (the glow pass's configuration 0, the
		// kernel's first half) they are 52e5f0b's, pinned (the blend band must not touch them); with Fluff.x > 0 re-recorded on
		// purpose twice: 8b5d81d's blend band under the plain top (the step at col.x was there with profile 0 too, 0.43 x the
		// mean extinction; GlowSigmaAt's outputs differed only inside the band, 224 of 4096 at 0.75 - 1 x col.x, dumped), giving
		// 9de5c7ddd572c169 and 680c3faab867fd54; then the low layer's full read through LowFluffSigma instead of FogSigmaAt /
		// FogP.x (no FogP.x round trip): 22 of 4096 GlowSigmaAt outputs moved, by at most 1.2e-7 of their value, the glow pass's
		// by at most 9.3e-10 (of a peak of 1), FogSigmaAt not at all (dumped at 8b5d81d and here); then 0.4.2 opt pass (skipping
		// zero-fade 3D noise taps in FluffNoiseAt and inactive branches in FluffLayerTau): on WARP vs 5242d91, march differed
		// only on long-step Fluff>0 rays by at most 4.17e-7 alpha, 3.58e-7 brightness, 3.61e-5 rel mean dist (cam3 / cfg0 /
		// kGlowPS itself / FogSigmaAt / GlowSigmaAt / GrassCover / SunCols: 0 diffs); glow (fluff on) shifted only via march's
		// output (march, glow (fluff on), sink and drop re-recorded here).
		static constexpr Golden kGoldens[] = {
			{ "SunCols", 0x7a63f8426ee54ac2ull },
			{ "march", 0x3b06275416801a26ull },
			{ "glow (fluff off)", 0x0283a47d14e67aa3ull },
			{ "glow (fluff on)", 0x42b071420f6f5623ull },
			{ "sink and drop", 0x92182ad09604b2f6ull },
			{ "GrassCover", 0xdc0a91c2d69ae9a3ull },
			{ "FogSigmaAt", 0x33b99725fc857056ull },
			{ "GlowSigmaAt (fluff off)", 0xc94cff8d728d630dull },
			{ "GlowSigmaAt (fluff on)", 0x790aa19b872f4c95ull },
		};
		Fnv   hSun, hMarch, hGlow0, hGlowF, hSink, hCover, hFogSigma, hGlowSigma0, hGlowSigmaF;
		Scene s;
		MakeScene(s, 0.0f);
		constexpr UINT W = 48, H = 32;
		const Cam      cams[] = { { { 0, -300, 120 }, { 0, 600, 60 }, 70 }, { { 200, -700, 900 }, { 0, 300, 0 }, 70 }, { { -100, -500, 330 }, { 300, 900, 330 }, 70 },
				 { { 50, 0, 40 }, { 400, 800, 20 }, 80 } };
		// SunCols, the sun 25 degrees up: also an input to the march below
		ID3D11ComputeShader* sunCs = MakeCs(RaymarchShaders::kSunColsCS);
		if (!sunCs) return;
		ID3D11ShaderResourceView*  sunSrv = nullptr;
		ID3D11UnorderedAccessView* sunUav = nullptr;
		ID3D11Texture2D*           sunTex = Tex2D(kGrid, kGrid, DXGI_FORMAT_R32G32B32A32_FLOAT, nullptr, 0, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS, &sunSrv, nullptr, &sunUav);
		{
			RaymarchShaders::SunColsCB sc{};
			sc.grid[0] = kGrid;
			sc.grid[1] = kExtent / kGrid;
			sc.grid[2] = 1.5f;
			sc.grid[3] = 0.04f;
			const float el = XMConvertToRadians(25.0f);
			sc.sun[0] = std::cos(el) * 0.6f;
			sc.sun[1] = std::cos(el) * 0.8f;
			sc.sun[2] = std::sin(el);
			sc.sun[3] = 0.1f;
			sc.top[0] = 1400.0f;
			sc.top[1] = 4096.0f;
			sc.origin[2] = 1.0f;
			sc.origin[3] = 0.0f;   // BodyProfile 0
			D3D11_BUFFER_DESC      scd{ sizeof(sc), D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };
			D3D11_SUBRESOURCE_DATA sci{ &sc, 0, 0 };
			ID3D11Buffer*          scb = nullptr;
			g_dev->CreateBuffer(&scd, &sci, &scb);
			g_ctx->CSSetShader(sunCs, nullptr, 0);
			g_ctx->CSSetConstantBuffers(1, 1, &scb);
			ID3D11ShaderResourceView* in[2]{ s.colSrv, s.upSrv };
			g_ctx->CSSetShaderResources(0, 2, in);
			g_ctx->CSSetUnorderedAccessViews(0, 1, &sunUav, nullptr);
			g_ctx->Dispatch(kGrid / 8, kGrid / 8, 1);
			ID3D11UnorderedAccessView* nu = nullptr;
			ID3D11ShaderResourceView*  ns[2]{};
			g_ctx->CSSetUnorderedAccessViews(0, 1, &nu, nullptr);
			g_ctx->CSSetShaderResources(0, 2, ns);
			hSun.Add(Read(sunTex, kGrid, kGrid, 4));
			Rel(scb);
		}
		auto ps = [&](const char* a_body, const D3D_SHADER_MACRO* a_defs = nullptr) -> ID3D11PixelShader* {
			ID3DBlob* b = Compile(a_body, "ps_5_0", a_defs);
			if (!b) return nullptr;
			ID3D11PixelShader* p = nullptr;
			g_dev->CreatePixelShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, &p);
			Rel(b);
			return p;
		};
		const D3D_SHADER_MACRO sink1[] = { { "GROUNDFOG_SINK", "1" }, { nullptr, nullptr } };
		const D3D_SHADER_MACRO sink2[] = { { "GROUNDFOG_SINK", "2" }, { nullptr, nullptr } };
		ID3D11PixelShader*     march = ps(RaymarchShaders::kMarchPS);
		ID3D11PixelShader*     marchS1 = ps(RaymarchShaders::kMarchPS, sink1);
		ID3D11PixelShader*     marchS2 = ps(RaymarchShaders::kMarchPS, sink2);
		ID3D11PixelShader*     cover = ps(RaymarchShaders::kCoverPS);
		ID3D11PixelShader*     glow = ps(RaymarchShaders::kGlowPS);
		if (march && marchS1 && marchS2 && cover && glow) {
			for (const Cam& c : cams) {
				// 0 plain, 1 fluff, 2 TopClumps 1, 3 SunShadow + sky self-shade, 4 tunnels, 5 BillowShade in churny air,
				// 6 half fluff with all of 3 and 4 and tunnel edge noise
				for (int cfg = 0; cfg < 7; ++cfg) {
					RaymarchShaders::RayCB rc = BaseRc(s, cfg == 0 ? 0.0f : (cfg == 6 ? 0.5f : 1.0f), cfg == 2 ? 1 : 0, 0);
					XMMATRIX               vp, inv;
					SetCam(rc, c, W, H, vp, inv);
					if (cfg == 3 || cfg == 6) {
						rc.sunShadow[0] = 1.0f;
						rc.sunShadow[1] = 0.7f;
						rc.sunShadow[2] = 0.1f;
						rc.sunShadow[3] = 1.0f;
					}
					if (cfg == 4 || cfg == 6) {
						const float t[2][2][4] = { { { -600, 100, 60, 40 }, { 600, 400, 90, 70 } }, { { 0, -200, 300, 60 }, { 100, 900, 150, 50 } } };
						std::memcpy(rc.tubes, t, sizeof(t));
						rc.misc[1] = 2.0f;
						rc.misc[2] = cfg == 6 ? 0.6f : 0.0f;
					}
					if (cfg == 5) {
						rc.flow2[3] = 0.15f;
						rc.fluff3[2] = 0.0f;
					}
					const auto depth = Depth(vp, inv, W, H, s);
					const auto m = RunPs(a_vs, march, a_cb, rc, s, W, H, depth, nullptr, sunSrv);
					hMarch.Add(m);
					// the glow over that march, two local lights
					RaymarchShaders::RayCB rg = rc;
					rg.lightInfo[0] = 2.0f;
					rg.lightInfo[1] = 1.0f;
					rg.lightInfo[2] = 1.0f;
					const float lp[2][4] = { { 100, 300, 80, 500 }, { -200, 600, 200, 300 } };
					const float lc[2][4] = { { 1.0f, 0.6f, 0.3f, 0 }, { 0.3f, 0.5f, 1.0f, 0 } };
					std::memcpy(rg.lightPos, lp, sizeof(lp));
					std::memcpy(rg.lightCol, lc, sizeof(lc));
					ID3D11ShaderResourceView* mSrv = nullptr;
					ID3D11Texture2D*          mTex = Tex2D(W, H, DXGI_FORMAT_R32G32B32A32_FLOAT, m.data(), W * 16, D3D11_BIND_SHADER_RESOURCE, &mSrv);
					(cfg == 0 ? hGlow0 : hGlowF).Add(RunPs(a_vs, glow, a_cb, rg, s, W, H, depth, mSrv, sunSrv));   // cfg 0: Fluff.x 0
					Rel(mSrv);
					Rel(mTex);
					if (cfg == 0 || cfg == 1 || cfg == 4) {
						hSink.Add(RunPs(a_vs, marchS1, a_cb, rc, s, W, H, depth, nullptr, sunSrv));
						hSink.Add(RunPs(a_vs, marchS2, a_cb, rc, s, W, H, depth, nullptr, sunSrv));
						RaymarchShaders::RayCB rcv = rc;
						rcv.colorLow[3] = 3000.0f;   // GrassCover from 3000 units
						hCover.Add(RunPs(a_vs, cover, a_cb, rcv, s, W, H, depth, nullptr, sunSrv));
					}
				}
			}
		}
		Rel(march), Rel(marchS1), Rel(marchS2), Rel(cover), Rel(glow);
		// the composite core's FogSigmaAt and GlowSigmaAt at 4096 fixed points, without and with the fluff
		ID3D11ComputeShader* kcs = MakeCs(std::string(RaymarchShaders::kCompositeCore) + R"(
RWStructuredBuffer<float4> Out : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const uint i = id.x;
	const float fx = (float)(i % 32) / 31.0, fy = (float)((i / 32) % 32) / 31.0, fz = (float)(i / 1024) / 3.0;
	const float3 w = float3(lerp(-3000.0, 3000.0, fx), lerp(-3000.0, 3000.0, fy), lerp(-50.0, 900.0, fz));
	Out[i] = float4(FogSigmaAt(w), GlowSigmaAt(w), 0.0, 0.0);
}
)");
		if (kcs) {
			for (int fluff = 0; fluff < 2; ++fluff) {
				RaymarchShaders::RayCB rc = BaseRc(s, fluff ? 1.0f : 0.0f, 0, 0);
				XMMATRIX               vp, inv;
				SetCam(rc, cams[0], W, H, vp, inv);
				const auto         v = RunKernel(kcs, a_cb, rc, s, 4096);
				std::vector<float> fogS(4096), glowS(4096);
				for (std::size_t i = 0; i < 4096; ++i) {
					fogS[i] = v[i * 4 + 0];
					glowS[i] = v[i * 4 + 1];
				}
				hFogSigma.Add(fogS);
				(fluff ? hGlowSigmaF : hGlowSigma0).Add(glowS);
			}
		}
		Rel(kcs), Rel(sunCs), Rel(sunSrv), Rel(sunUav), Rel(sunTex);
		const std::uint64_t got[] = { hSun.h, hMarch.h, hGlow0.h, hGlowF.h, hSink.h, hCover.h, hFogSigma.h, hGlowSigma0.h, hGlowSigmaF.h };
		std::string         detail;
		bool                ok = true;
		for (std::size_t i = 0; i < std::size(kGoldens); ++i) {
			const bool same = got[i] == kGoldens[i].value;
			ok = ok && same;
			detail += std::string(i ? "; " : "") + kGoldens[i].name + " " + Hex(got[i]) + (same ? "" : " (recorded " + Hex(kGoldens[i].value) + ")");
		}
		Check(ok, "BodyProfile 0: SunCols, march, glow, sink, GrassCover, FogSigmaAt and GlowSigmaAt give the outputs recorded (52e5f0b; glow and GlowSigmaAt with the fluff on re-recorded)", detail);
	}

	// 2. The glow's fog read across the plain top. A level field (H 200, W 200 / 70, still air, value noise, no tall layer),
	//    256 columns spread over the field's middle, BodyProfile 0, 1, 2 x TopClumps 0, 1, 2, each over the column's mean
	//    extinction FogP.x x W / (H / 70) (limits set before the first run):
	//    - GlowSigmaAt at col.x -/+ 0.1 units: jump under 0.02 more than the full read's own there, and at col.x - 0.1 within
	//      0.02 of the full read (the blend has reached it);
	//    - profiles 1 and 2 (profile 0's body is cut at its moving top): the largest change between neighbours 0.25 units
	//      apart from 0.5 to 1.3 x col.x under 0.02 or the full read's own largest there, whichever is more.
	//      Both were plain limits of 0.02 for profiles 0 and 2 with TopClumps 0. Made relative to the full read after the
	//      first run of the 3 x 3 cases (review 2 of 52e5f0b): with TopClumps 2, profile 0's full read itself steps 0.34 at
	//      col.x (its cut body ends at a moving top that TopClumps 2 puts at col.x for the noise's median), and TopClumps 1
	//      and 2 put tops under col.x, which steepens the profile: the full read's own 0.25-unit step reaches 0.039. The
	//      glow's own was under the full read's in every case;
	//    - every sample finite and >= 0;
	//    - from col.x up (col.x + 0.1 and the scan's rows there) GlowSigmaAt is FogSigmaAt at FlowNoise 0, to 1e-5 (float rounding);
	//    - under the band (0.5 to 0.75 x col.x) it is the plain profile, FogP.x x ProfileDensity (FogSight's copy, = the
	//      shader's to 2e-6: RaymarchCheck e3), to 1e-4;
	//    - fog on the billows: some column has GlowSigmaAt over 0.01 at or over 1.02 x col.x.
	void CheckGlowSeam(ID3D11Buffer* a_cb)
	{
		constexpr float kH = 200.0f;
		constexpr int   kCols = 256;
		constexpr int   kScan = 641;   // 0.5 to 1.3 x H in 0.25-unit steps
		Scene           s;
		MakeScene(s, kH);
		ID3D11ComputeShader* kcs = MakeCs(std::string(RaymarchShaders::kCompositeCore) + R"(
RWStructuredBuffer<float4> Out : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	// thread i: column i % 256 (16 x 16 over x, y in -1500 .. 1500), row i / 256: row 0 = the pair at H -/+ 0.1 in x, y and the
	// full read (FogSigmaAt) there in z, w; rows 1 .. 641 = GlowSigmaAt and FogSigmaAt at 0.5 H + (row - 1) x 0.25 in x, y
	const uint  i = id.x;
	const uint  c = i % 256u, r = i / 256u;
	const float2 xy = float2(lerp(-1500.0, 1500.0, (float)(c % 16u) / 15.0) + 7.3 * (float)(c / 16u), lerp(-1500.0, 1500.0, (float)(c / 16u) / 15.0) + 3.1 * (float)(c % 16u));
	const float H = 200.0;
	if (r == 0u) {
		Out[i] = float4(GlowSigmaAt(float3(xy, H - 0.1)), GlowSigmaAt(float3(xy, H + 0.1)), FogSigmaAt(float3(xy, H - 0.1)), FogSigmaAt(float3(xy, H + 0.1)));
	} else {
		const float3 w = float3(xy, 0.5 * H + (float)(r - 1u) * 0.25);
		Out[i] = float4(GlowSigmaAt(w), FogSigmaAt(w), 0.0, 0.0);
	}
}
)");
		if (!kcs) return;
		const double mean = 0.04 * (kH / 70.0) / (kH / 70.0);   // FogP.x x W / (H / 70)
		std::string  detail;
		bool         ok = true;
		for (int body = 0; body < 3; ++body) {
			for (int tc = 0; tc < 3; ++tc) {
				RaymarchShaders::RayCB rc = BaseRc(s, 1.0f, tc, body);
				rc.fluff3[2] = 0.0f;
				const auto v = RunKernel(kcs, a_cb, rc, s, kCols * (1 + kScan));
				double     seam = 0.0, fullSeam = 0.0, underTop = 0.0, step = 0.0, fullStep = 0.0, overTop = 0.0, plain = 0.0, crestMax = 0.0, lowest = 0.0;
				int        nonFinite = 0, negative = 0, crestCols = 0;
				auto       tally = [&](float a_x) {
                    if (!std::isfinite(a_x)) ++nonFinite;
                    else if (a_x < 0.0f) ++negative, lowest = std::min(lowest, static_cast<double>(a_x));
				};
				for (int c = 0; c < kCols; ++c) {
					for (int k = 0; k < 4; ++k) tally(v[c * 4 + k]);
					seam = std::max(seam, std::fabs(static_cast<double>(v[c * 4 + 1]) - v[c * 4 + 0]) / mean);
					fullSeam = std::max(fullSeam, std::fabs(static_cast<double>(v[c * 4 + 3]) - v[c * 4 + 2]) / mean);
					underTop = std::max(underTop, std::fabs(static_cast<double>(v[c * 4 + 0]) - v[c * 4 + 2]) / mean);
					overTop = std::max(overTop, std::fabs(static_cast<double>(v[c * 4 + 1]) - v[c * 4 + 3]) / mean);
					double colCrest = 0.0;
					for (int r = 1; r <= kScan; ++r) {
						const std::size_t b = (static_cast<std::size_t>(r) * kCols + c) * 4;
						const float       g = v[b], f = v[b + 1];
						const double      h = 0.5 * kH + (r - 1) * 0.25;
						tally(g), tally(f);
						if (r >= 2) {
							step = std::max(step, std::fabs(static_cast<double>(g) - v[b - static_cast<std::size_t>(kCols) * 4]) / mean);
							fullStep = std::max(fullStep, std::fabs(static_cast<double>(f) - v[b + 1 - static_cast<std::size_t>(kCols) * 4]) / mean);
						}
						if (h >= kH) overTop = std::max(overTop, std::fabs(static_cast<double>(g) - f) / mean);
						if (h < 0.75 * kH) {
							const double want = 0.04 * FogSight::ProfileDensity(static_cast<float>(h), kH, 1.5f, body);
							plain = std::max(plain, std::fabs(g - want) / mean);
						}
						if (h >= 1.02 * kH) colCrest = std::max(colCrest, g / mean);
					}
					crestMax = std::max(crestMax, colCrest);
					if (colCrest > 0.01) ++crestCols;
				}
				const bool okRun = nonFinite == 0 && negative == 0 && seam < fullSeam + 0.02 && underTop <= 0.02 && (body == 0 || step < std::max(0.02, fullStep)) &&
				                   overTop <= 1e-5 && plain <= 1e-4 && crestCols > 0;
				ok = ok && okRun;
				detail += std::string(body || tc ? "; " : "") + "profile " + std::to_string(body) + " TC" + std::to_string(tc) + ": jump " + F(seam) + " (full read's " + F(fullSeam) +
				          "), under it vs the full read " + F(underTop) + (body ? ", step " + F(step) + " (full read's " + F(fullStep) + ")" : "") + ", over the top vs the full read " + F(overTop) + ", plain " + F(plain) +
				          ", billow columns " + std::to_string(crestCols) + " (largest " + F(crestMax) + ")" +
				          (nonFinite || negative ? ", " + std::to_string(nonFinite) + " not finite, " + std::to_string(negative) + " < 0 (lowest " + std::to_string(lowest) + ")" : "") +
				          (okRun ? "" : " [FAIL]");
			}
		}
		Check(ok, "the glow's fog read: no jump at the plain top, the full read over it, the plain profile under its band, finite (BodyProfile 0 - 2 x TopClumps 0 - 2)", detail);
		Rel(kcs);
	}

	// 3. The soft tops' pieces (see the file's head), on the composite core with the shipped look's constants (H 200, ground 0,
	//    steepness 1.5, puff 1, still air, TopClumps 2), BodyProfile 0, 1, 2. Limits set before the first run.
	void CheckSoftTopPieces(ID3D11Buffer* a_cb)
	{
		Scene s;
		MakeScene(s, 200.0f);
		ID3D11ComputeShader* kcs = MakeCs(std::string(RaymarchShaders::kCompositeCore) + R"(
RWStructuredBuffer<float4> Out : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const uint  i = id.x;
	const float H = 200.0, bTop = 260.0;
	const float wTop = FluffWispTop(H, H);
	float4      o = float4(0.0, 0.0, 0.0, 0.0);
	if (i < 8u) {
		// BillowShadeSpan at the billow's foot: under, at and just over the plain top, half way, at and over the billow's top
		const float hs[8] = { H - 1.0, H, H + 0.01, H + 1.0, 0.5 * (H + bTop), bTop - 0.01, bTop, bTop + 5.0 };
		o = float4(BillowShadeSpan(hs[i], bTop, H, FogP.y, BodyShape()), hs[i], 0.0, 0.0);
	} else if (i < 16u) {
		// FluffWisp (noise 1, puff 1, still air): just under, at and just over the top, 0.1, 0.25, 0.5 of the band, just
		// under and at its end
		const float fr[8] = { -0.01, 0.0, 0.0005, 0.1, 0.25, 0.5, 0.9999, 1.0 };
		const float h = fr[i - 8u] < 0.0 ? H - 0.01 : H + fr[i - 8u] * (wTop - H);
		o = float4(FluffWisp(h, H, wTop, 1.0, 1.0, 0.0), h, wTop, 0.0);
	} else if (i < 32u) {
		// FluffTopFromBillow + FluffBillow (TopClumps from the constants) over the noise 0 .. 1, puff 1, still air, ground 0
		const float n = (float)(i - 16u) / 15.0;
		o = float4(FluffTopFromBillow(H, 0.0, FluffBillow(n, 0.0), 1.0, 0.0), n, kFluffBillow, 0.0);
	}
	Out[i] = o;
}
)");
		if (!kcs) return;
		std::string detail;
		bool        ok = true;
		for (int body = 0; body < 3; ++body) {
			RaymarchShaders::RayCB rc = BaseRc(s, 1.0f, 2, body);
			const auto v = RunKernel(kcs, a_cb, rc, s, 64);
			auto       at = [&](int i, int k) { return static_cast<double>(v[i * 4 + k]); };
			bool       finite = true;
			for (int i = 0; i < 32 * 4; ++i) finite = finite && std::isfinite(v[i]);
			std::string d = "profile " + std::to_string(body) + ": ";
			bool        okB = finite;
			if (body > 0) {
				// BillowShadeSpan: the same at H - 1 and H (the foot held at the plain top), within 1e-3 of it 0.01 over, > 0 there,
				// falling to 0 at the billow's top (under 1e-4 of W 0.01 under it), 0 over it
				const double sH = at(1, 0);
				const bool   okBill = at(0, 0) == sH && sH > 0.0 && std::fabs(at(2, 0) - sH) <= 1e-3 && at(3, 0) < sH && at(4, 0) < at(3, 0) && at(4, 0) > 0.0 &&
				                    at(5, 0) <= 1e-4 && at(6, 0) == 0.0 && at(7, 0) == 0.0;
				// FluffWisp: 0 under and at the top, > 0 at 0.1, 0.25 and 0.5 of the band, 0 at its end
				const bool okWisp = at(8, 0) == 0.0 && at(9, 0) == 0.0 && at(11, 0) > 0.0 && at(12, 0) > 0.0 && at(13, 0) > 0.0 && at(15, 0) == 0.0;
				okB = okB && okBill && okWisp;
				d += "BillowShadeSpan at H - 1 / H / H + 0.01 / H + 1 / half way / top - 0.01 / top / top + 5: " + F(at(0, 0)) + " " + F(at(1, 0)) + " " + F(at(2, 0)) + " " +
				     F(at(3, 0)) + " " + F(at(4, 0)) + " " + F(at(5, 0)) + " " + F(at(6, 0)) + " " + F(at(7, 0)) + (okBill ? "" : " [FAIL]") + "; ";
			} else {
				// profile 0: its wisps start at full strength at the top (the fade is the soft profiles' only)
				const bool okWisp = at(9, 0) > 0.0 && at(8, 0) == 0.0;
				okB = okB && okWisp;
			}
			d += "FluffWisp under / at the top / +0.0005 / 0.1 / 0.25 / 0.5 of the band / at its end: " + F(at(8, 0)) + " " + F(at(9, 0)) + " " + F(at(10, 0)) + " " + F(at(11, 0)) +
			     " " + F(at(12, 0)) + " " + F(at(13, 0)) + " " + F(at(15, 0)) + "; ";
			// FluffTop, TopClumps 2: within H (1 -/+ kFluffBillow) (puff 1, still air), H (1 - kFluffBillow) at noise 0 and
			// H (1 + kFluffBillow) at noise 1 (both beyond the noise's 10th - 90th percentile window), never falling
			const double B = at(16, 2), lo = 200.0 * (1.0 - B), hi = 200.0 * (1.0 + B);
			double       tMin = 1e9, tMax = -1e9;
			bool         inRange = true, rising = true;
			for (int i = 16; i < 32; ++i) {
				const double t = at(i, 0);
				tMin = std::min(tMin, t), tMax = std::max(tMax, t);
				inRange = inRange && t >= 1.0 && t >= lo - 1e-3 && t <= hi + 1e-3;
				if (i > 16) rising = rising && t >= at(i - 1, 0);
			}
			const bool okTop = inRange && rising && std::fabs(at(16, 0) - lo) <= 1e-3 && std::fabs(at(31, 0) - hi) <= 1e-3;
			okB = okB && okTop;
			d += "FluffTop (TopClumps 2) " + F(tMin) + " - " + F(tMax) + " (range " + F(lo) + " - " + F(hi) + ")" + (finite ? "" : ", not all finite") + (okB ? "" : " [FAIL]");
			ok = ok && okB;
			detail += std::string(body ? " | " : "") + d;
		}
		Check(ok, "soft tops: BillowShadeSpan continuous at the plain top and 0 at the billow's top, FluffWisp fades in from 0 at the top (profiles 1, 2), FluffTop with TopClumps 2 in range", detail);
		Rel(kcs);
	}

	// The glow pass's instruction count (the glow cost 4.5 ms of a 6.4 - 7.1 ms fog draw, AutoBench 2026-11-21): INFO only.
	void InfoGlowSize()
	{
		ID3DBlob* b = Compile(RaymarchShaders::kGlowPS, "ps_5_0");
		if (!b) return;
		ID3D11ShaderReflection* r = nullptr;
		if (SUCCEEDED(D3DReflect(b->GetBufferPointer(), b->GetBufferSize(), IID_ID3D11ShaderReflection, reinterpret_cast<void**>(&r)))) {
			D3D11_SHADER_DESC d{};
			r->GetDesc(&d);
			std::printf("INFO the glow pass (kGlowPS): %u instructions\n", d.InstructionCount);
			Rel(r);
		}
		Rel(b);
	}
}

int RunProfileBodyChecks()
{
	if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &g_dev, nullptr, &g_ctx))) {
		Check(false, "profile body check: WARP device", "failed");
		return g_fail;
	}
	ID3DBlob*           vsb = Compile(RaymarchShaders::kVS, "vs_5_0");
	ID3D11VertexShader* vs = nullptr;
	if (vsb) g_dev->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &vs);
	Rel(vsb);
	D3D11_BUFFER_DESC cbd{ sizeof(RaymarchShaders::RayCB), D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };
	ID3D11Buffer*     cb = nullptr;
	g_dev->CreateBuffer(&cbd, nullptr, &cb);
	if (vs && cb) {
		CheckProfileZeroGoldens(vs, cb);
		CheckGlowSeam(cb);
		CheckSoftTopPieces(cb);
		InfoGlowSize();
	}
	Rel(cb);
	Rel(vs);
	g_ctx->ClearState();
	Rel(g_ctx);
	Rel(g_dev);
	return g_fail;
}
