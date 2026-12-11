#include "WindSim.h"

#include "ComputeGuard.h"

#include <d3dcompiler.h>

#include <cstdlib>
#include <cstring>

namespace
{
	template <class T>
	void SafeRelease(T*& a_p)
	{
		if (a_p) {
			a_p->Release();
			a_p = nullptr;
		}
	}

	constexpr const char* kEntries[] = { "CSShift", "CSWall", "CSCurl", "CSForce", "CSAdvectVel", "CSDivergence",
		"CSPressure", "CSSubtract", "CSAdvectFog", "CSAdvectCarryFwd", "CSAdvectCarry", "CSLandCache", "CSIndoorLand", "CSColumn", "CSFlowGrad",
		"CSCascadeMap", "CSCascadeStep", "CSCascadeSmooth" };

	constexpr UINT kSrvSlots = ComputeGuard::kSrvSlots;
	constexpr UINT kUavSlots = ComputeGuard::kUavSlots;

	void Unbind(ID3D11DeviceContext* a_ctx)
	{
		ID3D11ShaderResourceView*  noSrv[kSrvSlots]{};
		ID3D11UnorderedAccessView* noUav[kUavSlots]{};
		a_ctx->CSSetShaderResources(0, kSrvSlots, noSrv);
		a_ctx->CSSetUnorderedAccessViews(0, kUavSlots, noUav, nullptr);
	}
}

bool WindSim::CreateTarget(ID3D11Device* a_device, DXGI_FORMAT a_format, Target& a_out)
{
	D3D11_TEXTURE2D_DESC desc{};
	desc.Width = desc.Height = static_cast<UINT>(_res);
	desc.MipLevels = desc.ArraySize = 1;
	desc.Format = a_format;
	desc.SampleDesc.Count = 1;
	desc.Usage = D3D11_USAGE_DEFAULT;
	desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
	return SUCCEEDED(a_device->CreateTexture2D(&desc, nullptr, &a_out.tex)) &&
	       SUCCEEDED(a_device->CreateShaderResourceView(a_out.tex, nullptr, &a_out.srv)) &&
	       SUCCEEDED(a_device->CreateUnorderedAccessView(a_out.tex, nullptr, &a_out.uav));
}

void WindSim::ReleaseTarget(Target& a_t)
{
	SafeRelease(a_t.uav);
	SafeRelease(a_t.srv);
	SafeRelease(a_t.tex);
}

// FogSampling 0 is WindShaders::kSource as it stands; Create and ShaderJobs use the same text for each mode.
std::string WindSim::Source(int a_fogSampling)
{
	return a_fogSampling == 1 ? std::string("#define FOG_SAMPLING 1\n") + WindShaders::kSource : std::string(WindShaders::kSource);
}

std::vector<ShaderCache::Job> WindSim::ShaderJobs(int a_fogSampling)
{
	std::vector<ShaderCache::Job> jobs;
	for (int k = 0; k < kKernelCount; ++k) jobs.push_back({ Source(a_fogSampling), kEntries[k], "cs_5_0", "GroundFogWind" });
	return jobs;
}

bool WindSim::Create(ID3D11Device* a_device, int a_resolution, std::string& a_error, int a_fogSampling)
{
	Release();
	_res = a_resolution;
	_fogSampling = a_fogSampling == 1 ? 1 : 0;
	const std::string source = Source(_fogSampling);
	for (int k = 0; k < kKernelCount; ++k) {
		ID3DBlob* code = nullptr;
		ID3DBlob* errors = nullptr;
		const HRESULT hr = ShaderCache::Compile(source, kEntries[k], "cs_5_0", "GroundFogWind", &code, &errors);
		if (FAILED(hr)) {
			a_error = std::string(kEntries[k]) + ": " + (errors ? static_cast<const char*>(errors->GetBufferPointer()) : "no message");
			SafeRelease(errors);
			SafeRelease(code);
			Release();
			return false;
		}
		SafeRelease(errors);
		const HRESULT made = a_device->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &_cs[k]);
		SafeRelease(code);
		if (FAILED(made)) {
			a_error = std::string(kEntries[k]) + ": CreateComputeShader failed";
			Release();
			return false;
		}
	}

	D3D11_BUFFER_DESC cbDesc{ sizeof(WindShaders::SimCB), D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };
	D3D11_BUFFER_DESC iterDesc{ 16, D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };
	D3D11_BUFFER_DESC placeDesc{ 112, D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };   // PlaceCB: PlaceP, SteamP, PlaceG, LookP, CoarseG, CoarseP, FluffP
	D3D11_BUFFER_DESC streakDesc{ sizeof(WindShaders::StreakCB), D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };
	const WindShaders::StreakCB noStreaks{};   // count 0 until SetStreaks
	const D3D11_SUBRESOURCE_DATA streakInit{ &noStreaks, 0, 0 };
	bool ok = SUCCEEDED(a_device->CreateBuffer(&cbDesc, nullptr, &_cb)) &&
	          SUCCEEDED(a_device->CreateBuffer(&iterDesc, nullptr, &_iter)) &&
	          SUCCEEDED(a_device->CreateBuffer(&placeDesc, nullptr, &_place)) &&
	          SUCCEEDED(a_device->CreateBuffer(&streakDesc, &streakInit, &_streak));
	for (int i = 0; ok && i < 2; ++i) {
		ok = CreateTarget(a_device, DXGI_FORMAT_R16G16_FLOAT, _vel[i]) &&
		     CreateTarget(a_device, DXGI_FORMAT_R16G16_FLOAT, _carry[i]) &&
		     CreateTarget(a_device, DXGI_FORMAT_R32G32_FLOAT, _fog[i]) &&  // rho, delta; fp16 rounds away slow recovery
		     CreateTarget(a_device, DXGI_FORMAT_R32_FLOAT, _pressure[i]) &&
		     CreateTarget(a_device, DXGI_FORMAT_R32G32B32A32_FLOAT, _cascade[i]);
	}
	ok = ok && CreateTarget(a_device, DXGI_FORMAT_R32_FLOAT, _div) &&
	     CreateTarget(a_device, DXGI_FORMAT_R16_FLOAT, _curl) &&
	     CreateTarget(a_device, DXGI_FORMAT_R16_FLOAT, _wall) &&
	     CreateTarget(a_device, DXGI_FORMAT_R32G32B32A32_FLOAT, _column) &&
	     CreateTarget(a_device, DXGI_FORMAT_R32G32_FLOAT, _upper) &&
	     CreateTarget(a_device, DXGI_FORMAT_R16_FLOAT, _relief) &&   // typed R16 UAV, as _wall and _curl
	     CreateTarget(a_device, DXGI_FORMAT_R16_FLOAT, _flowGrad) && // precomputed 2D FlowGradient scalar
	     CreateTarget(a_device, DXGI_FORMAT_R16G16_FLOAT, _carryHat) &&
	     CreateTarget(a_device, DXGI_FORMAT_R32G32B32A32_FLOAT, _landCache) &&
	     CreateTarget(a_device, DXGI_FORMAT_R32G32_FLOAT, _cascadeMap) &&
	     CreateTarget(a_device, DXGI_FORMAT_R32G32B32A32_FLOAT, _cascadeSmooth);
	if (!ok) {
		a_error = "texture, buffer or sampler creation failed";
		Release();
		return false;
	}
	// Carry and Cascade have defined rest states even before the caller's first Reset().
	ID3D11DeviceContext* ctx = nullptr;
	a_device->GetImmediateContext(&ctx);
	const float zero[4]{ 0, 0, 0, 0 };
	for (auto& t : _carry) ctx->ClearUnorderedAccessViewFloat(t.uav, zero);
	ctx->ClearUnorderedAccessViewFloat(_carryHat.uav, zero);
	for (auto& t : _cascade) ctx->ClearUnorderedAccessViewFloat(t.uav, zero);
	ctx->ClearUnorderedAccessViewFloat(_cascadeSmooth.uav, zero);
	const float noMap[4]{ 15.0f, 0.0f, 0.0f, 0.0f };
	ctx->ClearUnorderedAccessViewFloat(_cascadeMap.uav, noMap);
	SafeRelease(ctx);
	_carryCur = 0;
	_cascadeCur = 0;
	_landCacheValid = false;
	_wallCacheValid = false;
	_cascadeMapValid = false;
	_cascadeDirty = false;
	_cascadeLastIndoor = false;
	_indoorLandReady = false;
	_landCacheHits = 0;
	_landCacheMisses = 0;
	_ready = true;
	++_colRevision;
	return true;
}

void WindSim::Release()
{
	for (auto*& cs : _cs) SafeRelease(cs);
	SafeRelease(_cb);
	SafeRelease(_iter);
	SafeRelease(_place);
	SafeRelease(_streak);
	for (auto& t : _vel) ReleaseTarget(t);
	for (auto& t : _fog) ReleaseTarget(t);
	for (auto& t : _carry) ReleaseTarget(t);
	ReleaseTarget(_carryHat);
	_carryCur = 0;
	for (auto& t : _pressure) ReleaseTarget(t);
	ReleaseTarget(_div);
	ReleaseTarget(_curl);
	ReleaseTarget(_wall);
	ReleaseTarget(_column);
	ReleaseTarget(_upper);
	ReleaseTarget(_relief);
	ReleaseTarget(_flowGrad);
	ReleaseTarget(_landCache);
	ReleaseTarget(_cascadeMap);
	ReleaseTarget(_cascadeSmooth);
	for (auto& t : _cascade) ReleaseTarget(t);
	_cascadeCur = 0;
	_landCacheValid = false;
	_wallCacheValid = false;
	_cascadeMapValid = false;
	_cascadeDirty = false;
	_cascadeLastIndoor = false;
	_indoorLandReady = false;
	_ready = false;
	++_colRevision;
}

void WindSim::SetIter(ID3D11DeviceContext* a_ctx, float a_x, float a_y, float a_z, float a_w)
{
	const float v[4]{ a_x, a_y, a_z, a_w };
	a_ctx->UpdateSubresource(_iter, 0, nullptr, v, 0, 0);
}

void WindSim::Run(ID3D11DeviceContext* a_ctx, Kernel a_kernel)
{
	const UINT groups = static_cast<UINT>((_res + WindShaders::kGroup - 1) / WindShaders::kGroup);
	a_ctx->CSSetShader(_cs[a_kernel], nullptr, 0);
	a_ctx->Dispatch(groups, groups, 1);
	Unbind(a_ctx);
}

void WindSim::RefreshCascadeSmooth(ID3D11DeviceContext* a_ctx)
{
	ID3D11ShaderResourceView* src = _cascade[_cascadeCur].srv;
	a_ctx->CSSetShaderResources(8, 1, &src);
	a_ctx->CSSetUnorderedAccessViews(4, 1, &_cascadeSmooth.uav, nullptr);
	Run(a_ctx, kCascadeSmooth);
}

void WindSim::Reset(ID3D11DeviceContext* a_ctx)
{
	if (!_ready) {
		return;
	}
	const float zero[4]{ 0, 0, 0, 0 };
	const float fog[4]{ 1, 0, 0, 0 };   // rho 1 (the undisturbed layer), delta 0
	for (int i = 0; i < 2; ++i) {
		a_ctx->ClearUnorderedAccessViewFloat(_vel[i].uav, zero);
		a_ctx->ClearUnorderedAccessViewFloat(_carry[i].uav, zero);
		a_ctx->ClearUnorderedAccessViewFloat(_pressure[i].uav, zero);
		a_ctx->ClearUnorderedAccessViewFloat(_fog[i].uav, fog);
		a_ctx->ClearUnorderedAccessViewFloat(_cascade[i].uav, zero);
	}
	a_ctx->ClearUnorderedAccessViewFloat(_carryHat.uav, zero);
	a_ctx->ClearUnorderedAccessViewFloat(_cascadeSmooth.uav, zero);
	_carryCur = 0;
	_cascadeCur = 0;
	const float noMap[4]{ 15.0f, 0.0f, 0.0f, 0.0f };
	a_ctx->ClearUnorderedAccessViewFloat(_cascadeMap.uav, noMap);
	a_ctx->ClearUnorderedAccessViewFloat(_div.uav, zero);
	a_ctx->ClearUnorderedAccessViewFloat(_curl.uav, zero);
	a_ctx->ClearUnorderedAccessViewFloat(_wall.uav, zero);
	a_ctx->ClearUnorderedAccessViewFloat(_column.uav, zero);
	a_ctx->ClearUnorderedAccessViewFloat(_upper.uav, zero);
	a_ctx->ClearUnorderedAccessViewFloat(_relief.uav, zero);
	a_ctx->ClearUnorderedAccessViewFloat(_flowGrad.uav, zero);
	_landCacheValid = false;
	_wallCacheValid = false;
	_cascadeMapValid = false;
	_cascadeDirty = false;
	_cascadeLastIndoor = false;
	_indoorLandReady = false;
	++_colRevision;
}

void WindSim::BuildColumns(ID3D11DeviceContext* a_ctx, ID3D11ShaderResourceView* a_heights, float a_thickness, float a_time,
	float a_travelX, float a_travelY, ID3D11ShaderResourceView* a_place, std::array<float, 4> a_placeParams, std::array<float, 4> a_steamParams,
	std::array<float, 4> a_placeGrid, std::array<float, 4> a_look, ID3D11ShaderResourceView* a_coarse, std::array<float, 4> a_coarseGrid,
	std::array<float, 4> a_coarseParams, std::uint64_t a_heightRev, bool a_indoor)
{
	if (!_ready) {
		return;
	}
	const ComputeGuard guard(a_ctx);
	_lastCb.heightGrid[3] = a_heights ? 1.0f : 0.0f;
	_lastCb.pushHead[2] = a_indoor ? 1.0f : 0.0f;
	a_ctx->UpdateSubresource(_cb, 0, nullptr, &_lastCb, 0, 0);

	if (!a_indoor) {
		// Rebuild _landCache only when height texture, grid placement, or wallSlope changed (a_heightRev == 0 forces rebuild).
		LandCacheKey key{};
		key.heights = a_heights;
		key.heightRev = a_heightRev;
		key.res = _res;
		for (std::size_t i = 0; i < 4; ++i) {
			key.grid[i] = _lastCb.grid[i];
			key.heightGrid[i] = _lastCb.heightGrid[i];
		}
		key.heightSize = _lastCb.shift[3];
		key.wallSlope = _lastCb.counts[2];
		const bool cacheHit = _landCacheValid && a_heightRev != 0 && key == _landKey;
		if (!cacheHit) {
			a_ctx->CSSetConstantBuffers(0, 1, &_cb);
			a_ctx->CSSetShaderResources(6, 1, &a_heights);
			a_ctx->CSSetUnorderedAccessViews(4, 1, &_landCache.uav, nullptr);
			Run(a_ctx, kLandCache);   // Run unbinds all SRV/UAV slots before CSColumn binds its own inputs
			_landKey = key;
			_landCacheValid = (a_heightRev != 0);
			++_landCacheMisses;
		} else {
			++_landCacheHits;
		}
	}

	SetIter(a_ctx, a_thickness, a_time, a_travelX, a_travelY);
	a_ctx->CSSetConstantBuffers(0, 1, &_cb);
	a_ctx->CSSetConstantBuffers(1, 1, &_iter);
	a_ctx->CSSetShaderResources(1, 1, &_fog[_fogCur].srv);
	a_ctx->CSSetShaderResources(4, 1, &_wall.srv);
	a_ctx->CSSetShaderResources(7, 1, &_landCache.srv);   // InAny: cached ground/known, hollow, flat, wallFade
	a_placeParams[3] = a_place ? 1.0f : 0.0f;
	if (!a_coarse) a_coarseGrid[2] = 0.0f;   // no texture: no coarse pools
	const std::array<float, 28> placeCb{ a_placeParams[0], a_placeParams[1], a_placeParams[2], a_placeParams[3], a_steamParams[0], a_steamParams[1],
		a_steamParams[2], a_steamParams[3], a_placeGrid[0], a_placeGrid[1], a_placeGrid[2], a_placeGrid[3], a_look[0], a_look[1], a_look[2], a_look[3],
		a_coarseGrid[0], a_coarseGrid[1], a_coarseGrid[2], a_coarseGrid[3], a_coarseParams[0], a_coarseParams[1], a_coarseParams[2], a_coarseParams[3],
		_bankDensity, 0.0f, 0.0f, 0.0f };
	a_ctx->UpdateSubresource(_place, 0, nullptr, placeCb.data(), 0, 0);
	a_ctx->CSSetConstantBuffers(2, 1, &_place);
	a_ctx->CSSetConstantBuffers(3, 1, &_streak);   // ComputeGuard restores b3 (kCbSlots 4)
	a_ctx->CSSetShaderResources(8, 1, &a_place);
	a_ctx->CSSetShaderResources(9, 1, &a_coarse);
	a_ctx->CSSetUnorderedAccessViews(4, 1, &_column.uav, nullptr);
	a_ctx->CSSetUnorderedAccessViews(5, 1, &_upper.uav, nullptr);
	a_ctx->CSSetUnorderedAccessViews(6, 1, &_relief.uav, nullptr);   // Run's Unbind clears u0..u6 (ComputeGuard::kUavSlots)
	Run(a_ctx, kColumn);
	++_colRevision;
}

void WindSim::SetStreaks(ID3D11DeviceContext* a_ctx, const WindShaders::StreakCB& a_rows)
{
	if (_ready && _streak) {
		a_ctx->UpdateSubresource(_streak, 0, nullptr, &a_rows, 0, 0);
	}
}

void WindSim::ShiftOne(ID3D11DeviceContext* a_ctx, Target (&a_pair)[2], int& a_cur, std::array<float, 4> a_fill)
{
	SetIter(a_ctx, a_fill[0], a_fill[1], a_fill[2], a_fill[3]);
	ID3D11ShaderResourceView* src = a_pair[a_cur].srv;
	a_ctx->CSSetShaderResources(7, 1, &src);
	a_ctx->CSSetUnorderedAccessViews(4, 1, &a_pair[1 - a_cur].uav, nullptr);
	Run(a_ctx, kShift);
	a_cur = 1 - a_cur;
}

void WindSim::Shift(ID3D11DeviceContext* a_ctx, int a_sx, int a_sy)
{
	if (!_ready || (a_sx == 0 && a_sy == 0)) {
		return;
	}
	if (std::abs(a_sx) >= _res || std::abs(a_sy) >= _res) {
		Reset(a_ctx);
		return;
	}
	const ComputeGuard guard(a_ctx);
	_lastCb.shift[0] = static_cast<float>(a_sx);
	_lastCb.shift[1] = static_cast<float>(a_sy);
	_lastCb.grid[3] = static_cast<float>(_res);
	a_ctx->UpdateSubresource(_cb, 0, nullptr, &_lastCb, 0, 0);
	a_ctx->CSSetConstantBuffers(0, 1, &_cb);
	a_ctx->CSSetConstantBuffers(1, 1, &_iter);
	ShiftOne(a_ctx, _vel, _velCur, { 0, 0, 0, 1 });  // w = 1: copy edge velocity instead of filling
	ShiftOne(a_ctx, _fog, _fogCur, { 1, 0, 0, 0 });   // rho 1, delta 0 (w must stay 0: fill, not edge copy); pressure is not carried between frames
	// Offsets are world-space differences: copy them exactly, with zero on newly exposed cells.
	ShiftOne(a_ctx, _carry, _carryCur, { 0, 0, 0, 0 });
	if (_cascadeDirty) {
		ShiftOne(a_ctx, _cascade, _cascadeCur, { 0, 0, 0, 0 });
		if (!_cascadeLastIndoor) {
			RefreshCascadeSmooth(a_ctx);
		}
	}
	_lastCb.shift[0] = _lastCb.shift[1] = 0.0f;
	_landCacheValid = false;
	_wallCacheValid = false;
	_cascadeMapValid = false;
}

void WindSim::UpdateIndoorLand(ID3D11DeviceContext* a_ctx, const WindShaders::SimCB& a_cb, ID3D11ShaderResourceView* a_floorZ,
	ID3D11ShaderResourceView* a_floorMeta)
{
	if (!_ready || !a_floorZ || !a_floorMeta) {
		return;
	}
	const ComputeGuard guard(a_ctx);
	WindShaders::SimCB cb = a_cb;
	cb.grid[3] = static_cast<float>(_res);
	cb.pushHead[2] = 1.0f;
	// Keep only Grid.xyzw in _lastCb so a paused-frame indoor upload provides valid coordinates to BuildColumns
	// without zeroing the remaining SimCB fields (Claude review #5).
	for (int i = 0; i < 4; ++i) _lastCb.grid[i] = cb.grid[i];
	a_ctx->UpdateSubresource(_cb, 0, nullptr, &cb, 0, 0);
	a_ctx->CSSetConstantBuffers(0, 1, &_cb);
	a_ctx->CSSetShaderResources(6, 1, &a_floorZ);
	a_ctx->CSSetShaderResources(8, 1, &a_floorMeta);
	a_ctx->CSSetUnorderedAccessViews(4, 1, &_landCache.uav, nullptr);
	a_ctx->CSSetUnorderedAccessViews(2, 1, &_wall.uav, nullptr);
	Run(a_ctx, kIndoorLand);
	_indoorLandReady = true;
	_landCacheValid = false;   // force outdoor CSLandCache / CSWall rebuild if we later return outdoors
	_wallCacheValid = false;
	_cascadeMapValid = false;
	_cascadeLastIndoor = true;
	if (_cascadeDirty) {
		const float zero[4]{ 0, 0, 0, 0 };
		for (auto& t : _cascade) a_ctx->ClearUnorderedAccessViewFloat(t.uav, zero);
		a_ctx->ClearUnorderedAccessViewFloat(_cascadeSmooth.uav, zero);
		_cascadeDirty = false;
	}
}

void WindSim::Step(ID3D11DeviceContext* a_ctx, const WindShaders::SimCB& a_cb, ID3D11ShaderResourceView* a_heights,
	int a_pressureIterations, ID3D11ShaderResourceView* a_sideBits, std::uint64_t a_heightRev, bool a_wantCarry, bool a_wantFlowGrad)
{
	StepMulti(a_ctx, &a_cb, 1, a_heights, a_pressureIterations, a_sideBits, a_heightRev, a_wantCarry, a_wantFlowGrad);
}

void WindSim::StepMulti(ID3D11DeviceContext* a_ctx, const WindShaders::SimCB* a_cbs, int a_count, ID3D11ShaderResourceView* a_heights,
	int a_pressureIterations, ID3D11ShaderResourceView* a_sideBits, std::uint64_t a_heightRev, bool a_wantCarry, bool a_wantFlowGrad)
{
	if (!_ready || !a_cbs || a_count <= 0) {
		return;
	}
	const ComputeGuard guard(a_ctx);
	a_ctx->CSSetConstantBuffers(0, 1, &_cb);
	a_ctx->CSSetConstantBuffers(1, 1, &_iter);

	const UINT groups = static_cast<UINT>((_res + WindShaders::kGroup - 1) / WindShaders::kGroup);
	auto srv = [&](UINT a_slot, ID3D11ShaderResourceView* a_view) { a_ctx->CSSetShaderResources(a_slot, 1, &a_view); };
	auto uav = [&](UINT a_slot, ID3D11UnorderedAccessView* a_view) { a_ctx->CSSetUnorderedAccessViews(a_slot, 1, &a_view, nullptr); };

	for (int s = 0; s < a_count; ++s) {
		_lastCb = a_cbs[s];
		_lastCb.grid[3] = static_cast<float>(_res);
		const bool indoor = _lastCb.pushHead[2] > 0.5f;
		_lastCb.heightGrid[3] = (!indoor && a_heights) ? _lastCb.heightGrid[3] : 0.0f;
		a_ctx->UpdateSubresource(_cb, 0, nullptr, &_lastCb, 0, 0);

		// Outdoor walls, land cache (when slope flow or cliff cascade is active), and static D8 cascade map.
		// Indoor mode populates _wall/_landCache once via UpdateIndoorLand() and builds its step/balcony cascade map from SideBits bits 4..7.
		const bool wantSlope = !indoor && a_heights != nullptr && _lastCb.heightGrid[3] > 0.5f && _lastCb.slopeP[0] > 0.0f;
		const bool wantCascade = _lastCb.slopeP[1] > 0.0f &&
		                         (indoor ? (_indoorLandReady && a_sideBits != nullptr) : (a_heights != nullptr && _lastCb.heightGrid[3] > 0.5f));
		if (s == 0 && !indoor) {
			LandCacheKey wkey{};
			wkey.heights = a_heights;
			wkey.heightRev = a_heightRev;
			wkey.res = _res;
			for (std::size_t i = 0; i < 4; ++i) {
				wkey.grid[i] = _lastCb.grid[i];
				wkey.heightGrid[i] = _lastCb.heightGrid[i];
			}
			wkey.heightSize = _lastCb.shift[3];
			wkey.wallSlope = _lastCb.counts[2];
			const bool wallHit = _wallCacheValid && a_heightRev != 0 && wkey == _wallKey;
			if (!wallHit) {
				srv(6, a_heights);
				uav(2, _wall.uav);
				Run(a_ctx, kWall);
				_wallKey = wkey;
				_wallCacheValid = (a_heightRev != 0);
				++_wallCacheMisses;
			} else {
				++_wallCacheHits;
			}
			if (wantSlope || wantCascade) {
				const bool landHit = _landCacheValid && a_heightRev != 0 && wkey == _landKey;
				if (!landHit) {
					srv(6, a_heights);
					uav(4, _landCache.uav);
					Run(a_ctx, kLandCache);
					_landKey = wkey;
					_landCacheValid = (a_heightRev != 0);
					++_landCacheMisses;
				} else {
					++_landCacheHits;
				}
			}
			if (wantCascade) {
				LandCacheKey ckey = wkey;
				ckey.cascadeMinDrop = _lastCb.slopeP[3];
				const bool cmapHit = _cascadeMapValid && a_heightRev != 0 && ckey == _cascadeMapKey;
				if (!cmapHit) {
					srv(4, _wall.srv);
					srv(7, _landCache.srv);
					uav(5, _cascadeMap.uav);
					Run(a_ctx, kCascadeMap);
					_cascadeMapKey = ckey;
					_cascadeMapValid = (a_heightRev != 0);
				}
			} else if (_cascadeDirty) {
				const float zero[4]{ 0, 0, 0, 0 };
				for (auto& t : _cascade) a_ctx->ClearUnorderedAccessViewFloat(t.uav, zero);
				a_ctx->ClearUnorderedAccessViewFloat(_cascadeSmooth.uav, zero);
				_cascadeDirty = false;
			}
		} else if (s == 0 && indoor) {
			if (wantCascade) {
				LandCacheKey ckey{};
				ckey.heights = a_sideBits;
				ckey.heightRev = a_heightRev;
				ckey.res = _res;
				for (std::size_t i = 0; i < 4; ++i) ckey.grid[i] = _lastCb.grid[i];
				ckey.cascadeMinDrop = _lastCb.slopeP[3];
				const bool cmapHit = _cascadeMapValid && ckey == _cascadeMapKey;
				if (!cmapHit) {
					srv(4, _wall.srv);
					srv(7, _landCache.srv);
					srv(10, a_sideBits);
					uav(5, _cascadeMap.uav);
					Run(a_ctx, kCascadeMap);
					_cascadeMapKey = ckey;
					_cascadeMapValid = true;
				}
			} else if (_cascadeDirty) {
				const float zero[4]{ 0, 0, 0, 0 };
				for (auto& t : _cascade) a_ctx->ClearUnorderedAccessViewFloat(t.uav, zero);
				a_ctx->ClearUnorderedAccessViewFloat(_cascadeSmooth.uav, zero);
				_cascadeDirty = false;
			}
		}

		// curl
		srv(0, _vel[_velCur].srv);
		if (indoor) {
			srv(4, _wall.srv);
			srv(10, a_sideBits);
		}
		uav(2, _curl.uav);
		Run(a_ctx, kCurl);

		// forces (outdoor katabatic buoyancy reads InFog t1 and _landCache t7 when SlopeFlow > 0)
		srv(0, _vel[_velCur].srv);
		if (wantSlope) {
			srv(1, _fog[_fogCur].srv);
			srv(7, _landCache.srv);
		}
		srv(4, _wall.srv);
		srv(5, _curl.srv);
		if (indoor) srv(10, a_sideBits);
		uav(0, _vel[1 - _velCur].uav);
		Run(a_ctx, kForce);
		_velCur = 1 - _velCur;

		// advect velocity
		srv(0, _vel[_velCur].srv);
		srv(4, _wall.srv);
		if (indoor) srv(10, a_sideBits);
		uav(0, _vel[1 - _velCur].uav);
		Run(a_ctx, kAdvectVel);
		_velCur = 1 - _velCur;

		// divergence (with blast sources)
		srv(0, _vel[_velCur].srv);
		srv(4, _wall.srv);
		if (indoor) srv(10, a_sideBits);
		uav(3, _div.uav);
		Run(a_ctx, kDivergence);

		// pressure: Jacobi from a zero guess every frame (GPU Gems 1 ch. 38). Keep shader, _div, _wall, and (indoor)
		// SideBits bound across iterations and only swap the pressure ping-pong slot 2.
		const float zero[4]{ 0, 0, 0, 0 };
		a_ctx->ClearUnorderedAccessViewFloat(_pressure[_pressureCur].uav, zero);
		if (a_pressureIterations > 0) {
			a_ctx->CSSetShader(_cs[kPressure], nullptr, 0);
			srv(3, _div.srv);
			srv(4, _wall.srv);
			if (indoor) srv(10, a_sideBits);
			ID3D11UnorderedAccessView* noUav = nullptr;
			for (int i = 0; i < a_pressureIterations; ++i) {
				if (i > 0) a_ctx->CSSetUnorderedAccessViews(2, 1, &noUav, nullptr);
				srv(2, _pressure[_pressureCur].srv);
				uav(2, _pressure[1 - _pressureCur].uav);
				a_ctx->Dispatch(groups, groups, 1);
				_pressureCur = 1 - _pressureCur;
			}
			Unbind(a_ctx);
		}

		// subtract gradient
		srv(0, _vel[_velCur].srv);
		srv(2, _pressure[_pressureCur].srv);
		srv(4, _wall.srv);
		if (indoor) srv(10, a_sideBits);
		uav(0, _vel[1 - _velCur].uav);
		Run(a_ctx, kSubtract);
		_velCur = 1 - _velCur;

		// Conservative cliff cascade step (reads the exact same pre-step _fog[_fogCur] & _cascade[_cascadeCur] snapshots as CSAdvectFog).
		if (wantCascade) {
			srv(1, _fog[_fogCur].srv);
			srv(4, _wall.srv);
			srv(7, _landCache.srv);
			srv(8, _cascade[_cascadeCur].srv);
			srv(9, _cascadeMap.srv);
			uav(4, _cascade[1 - _cascadeCur].uav);
			Run(a_ctx, kCascadeStep);
			_cascadeDirty = true;
		}

		// advect fog with the projected velocity (and optional downhill drift / conservative cascade coupling)
		srv(0, _vel[_velCur].srv);
		srv(1, _fog[_fogCur].srv);
		srv(4, _wall.srv);
		if (wantSlope || wantCascade) srv(7, _landCache.srv);
		if (wantCascade) {
			srv(8, _cascade[_cascadeCur].srv);
			srv(9, _cascadeMap.srv);
		}
		if (indoor) srv(10, a_sideBits);
		uav(1, _fog[1 - _fogCur].uav);
		Run(a_ctx, kAdvectFog);
		_fogCur = 1 - _fogCur;
		if (wantCascade) {
			_cascadeCur = 1 - _cascadeCur;
		}
		if (s == a_count - 1) {
			_cascadeLastIndoor = indoor;
			if (wantCascade && !indoor) {
				RefreshCascadeSmooth(a_ctx);
			}
		}

		// Two-pass Selle 2008 MacCormack Carry: once per frame on the final projected velocity (uses full frame dt via Shift.z).
		// Runs indoors and outdoors only when requested (a_wantCarry: WindField passes [Render] FlowNoise > 0, the only case
		// the march reads CarryCols, FogRenderer flow[3] indoors / flow[0] == 2 outdoors); never writes velocity or fog, so
		// skipping it leaves both bit-identical. Step/StepMulti default to true so the offline checks' indoor calls keep it.
		if (s == a_count - 1 && a_wantCarry) {
			srv(0, _vel[_velCur].srv);
			srv(1, _carry[_carryCur].srv);
			srv(4, _wall.srv);
			if (wantSlope) srv(7, _landCache.srv);
			if (indoor) srv(10, a_sideBits);
			uav(0, _carryHat.uav);
			Run(a_ctx, kAdvectCarryFwd);

			srv(0, _vel[_velCur].srv);
			srv(1, _carry[_carryCur].srv);
			srv(4, _wall.srv);
			if (wantSlope) srv(7, _landCache.srv);
			if (indoor) srv(10, a_sideBits);
			srv(11, _carryHat.srv);
			uav(0, _carry[1 - _carryCur].uav);
			Run(a_ctx, kAdvectCarry);
			_carryCur = 1 - _carryCur;
		}

		// Precompute 2D FlowGradient once per frame only when a consumer (legacy 2-phase FlowNoise) needs it.
		if (s == a_count - 1 && a_wantFlowGrad) {
			srv(0, _vel[_velCur].srv);
			if (indoor) srv(10, a_sideBits);
			uav(2, _flowGrad.uav);
			Run(a_ctx, kFlowGrad);
		}
	}
}
