#pragma once

// The indoor probe's per-cell dump (PLAN-indoor-1a.md A5): text, one record per line, the first token its type.
// Written by the plugin ([Debug] IndoorProbe), read by IndoorDumpReport and the offline check. Header only, no game types.

#include "IndoorNav.h"

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <istream>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

namespace IndoorDump
{
	// 2 (code review 2026-11-28): `ROOM n skipped` when the room test was over its budget, the light graph bits, and wall-test
	// rays split into X (level pairs) and Y (step pairs), cast from the lower texel. Version 1 dumps (2cb128f) are still read:
	// their X rays mix both kinds of pair and were cast over the higher floor.
	// 3 (step 0b, PLAN B5): the residential signal records RS, RO, RP, RR, RK, RD (Residential below). Versions 1 and 2 still
	// read, without them.
	// 4: RR kit:<key> rows (the Static references counted toward each kit). Version 3 dumps still read, without them.
	constexpr int kVersion = 4;
	constexpr int kOldestVersion = 1;
	constexpr std::size_t kMaxNavCount = 65536;   // vertices and triangles per navmesh: the indices are 16 bits

	struct Probe
	{
		// H: navmesh height vs collision (down ray, kLOS); G: the same with the character-controller layer; W: widening wall test
		// (level ray from the floor texel); F: widening floor (down ray); X / Y: a side the walk rule blocked, level ray across it
		// from the lower texel at its floor + 16, X when the two floors are within the step limit (raised to 6 over the higher
		// floor when that is more, since the second review), Y when they are not
		char  kind{ 'H' };
		float x{ 0.0f }, y{ 0.0f };
		float z{ 0.0f };     // H, G, F: the navmesh height used; W, X, Y: the ray's height
		int   hit{ 0 };
		float hitZ{ 0.0f };  // H, G, F: the hit's z; W, X, Y: the hit distance along the ray
		int   layer{ -1 };   // the hit's collision layer, -1 = no hit
	};

	constexpr int kLightPoint = 1, kLightAmbient = 2, kLightDynamic = 4, kLightPortalStrict = 8;
	// rooms not read: the light is tied to another portal graph than the cell's / to no portal graph (version 2)
	constexpr int kLightOtherGraph = 16, kLightNoGraph = 32;

	struct Light
	{
		float            x{ 0.0f }, y{ 0.0f }, z{ 0.0f }, radius{ 0.0f };
		int              flags{ 0 };     // kLight* bits
		int              portals{ 0 };   // BSLight::portals size
		std::vector<int> rooms;          // BSLight::rooms as indices into the portal graph's rooms (-1: not in the graph)
	};

	struct Portal
	{
		int entrance{ -1 }, exit{ -1 };   // room indices
	};

	// A reference with an authored mist model: position, rotation (radians), scale and the base's local bound.
	struct Mist
	{
		float x{ 0.0f }, y{ 0.0f }, z{ 0.0f }, rx{ 0.0f }, ry{ 0.0f }, rz{ 0.0f }, scale{ 1.0f };
		float minX{ 0.0f }, minY{ 0.0f }, minZ{ 0.0f }, maxX{ 0.0f }, maxY{ 0.0f }, maxZ{ 0.0f };
		int   state{ 0 };   // kMist* bits
	};
	constexpr int kMistDisabled = 1, kMistLoaded3D = 2, kMistCulled = 4;

	struct TriRoom
	{
		int node{ 0 };    // index in IndoorNav::Build order
		int room{ -1 };   // the first room holding the centroid (+16 z), -1 none
		int count{ 0 };   // how many rooms hold it
	};

	// The residential signals of the cell, counted from its references the way the gate would (B5 draft 4, "Step 0b"),
	// compared offline with the table by tools/offline/residential_compare.py.
	struct ResRef   // RR: one counted reference
	{
		std::uint32_t ref{ 0 }, base{ 0 };   // form ids
		std::string   signal;                // bed, bedroll, craft, fire, coffin, light, merchant (a container a vendor faction names), vendor (an actor),
		                                     // kit:<key> (a Static counted toward that kit; ResidentialRule::KitSignal escapes '%' and ' ')
		int           disabled{ 0 };         // flag bit 0x800 as read at the capture
	};

	struct ResDoor   // RD: one load door
	{
		std::uint32_t ref{ 0 };
		std::string   cls;                   // exterior, interior, same, unresolved
		std::uint32_t target{ 0 };           // the target door's cell, 0 none
		int           attached{ 0 };         // that cell was attached when the door was read
		std::string   route;                 // how the cell was found: parent (its parent cell), save (its save parent cell), none
	};

	struct Residential
	{
		bool                                             present{ false };   // an RS line was read
		std::vector<std::pair<std::string, std::string>> values;             // RS key=value: the signals, the door classes, the decided line
		std::vector<std::string>                         own, parent;        // RO / RP: keyword editor ids of the own / direct parent location
		std::vector<ResRef>                              refs;
		std::vector<std::pair<int, std::string>>         kits;               // RK: static references per kit key (the key last: it may hold spaces)
		std::vector<ResDoor>                             doors;
	};

	struct Dump
	{
		int                  version{ kVersion };
		std::string          cell;        // free text: plugin, local id, editor id
		IndoorNav::Vec3      player;
		IndoorNav::Snapshot  snap;
		int                  rooms{ -1 };   // -1: no portal graph
		bool                 roomTestSkipped{ false };   // the point tests were over their budget: no TR records, not "in no room"
		std::vector<TriRoom> triRoom;
		std::vector<Portal>  portals;
		std::vector<Light>   lights;
		std::vector<Mist>    mist;
		std::vector<Probe>   probes;
		Residential          residential;
	};

	inline std::string Hex8(std::uint32_t a_v)
	{
		char text[9]{};
		std::snprintf(text, sizeof(text), "%08X", a_v);
		return text;
	}

	inline bool ReadHex(std::istream& a_s, std::uint32_t& a_v)
	{
		std::string token;
		if (!(a_s >> token)) return false;
		const auto [end, ec] = std::from_chars(token.data(), token.data() + token.size(), a_v, 16);
		return ec == std::errc{} && end == token.data() + token.size();
	}

	inline void WriteList(std::ostream& a_out, const char* a_type, const std::vector<std::string>& a_list)
	{
		a_out << a_type << " ";
		if (a_list.empty()) a_out << "-";
		for (std::size_t i = 0; i < a_list.size(); ++i) a_out << (i ? "," : "") << a_list[i];
		a_out << "\n";
	}

	inline void Write(std::ostream& a_out, const Dump& a_d)
	{
		const auto precision = a_out.precision(9);   // world units to 1/1000 at 100000 (the default 6 digits rounds to whole units)
		a_out << "H " << a_d.version << "\n";
		a_out << "CELL " << a_d.cell << "\n";
		a_out << "PLAYER " << a_d.player.x << " " << a_d.player.y << " " << a_d.player.z << "\n";
		for (std::size_t m = 0; m < a_d.snap.meshes.size(); ++m) {
			const auto& mesh = a_d.snap.meshes[m];
			a_out << "NAV " << m << " " << mesh.formId << " " << mesh.verts.size() << " " << mesh.tris.size() << "\n";
			for (const auto& v : mesh.verts) a_out << "V " << v.x << " " << v.y << " " << v.z << "\n";
			for (const auto& t : mesh.tris) {
				a_out << "T " << t.v[0] << " " << t.v[1] << " " << t.v[2] << " " << t.adj[0] << " " << t.adj[1] << " " << t.adj[2] << " " << t.flags << "\n";
			}
			for (const auto& e : mesh.edges) a_out << "E " << e.type << " " << e.otherMesh << " " << e.tri << " " << static_cast<int>(e.edge) << "\n";
			for (const auto t : mesh.doorTris) a_out << "D " << t << "\n";
			for (const auto t : mesh.closedTris) a_out << "C " << t << "\n";
		}
		if (a_d.rooms >= 0) {
			a_out << "ROOM " << a_d.rooms << (a_d.roomTestSkipped ? " skipped" : "") << "\n";
			for (const auto& r : a_d.triRoom) a_out << "TR " << r.node << " " << r.room << " " << r.count << "\n";
		}
		for (const auto& p : a_d.portals) a_out << "PORTAL " << p.entrance << " " << p.exit << "\n";
		for (const auto& l : a_d.lights) {
			a_out << "L " << l.x << " " << l.y << " " << l.z << " " << l.radius << " " << l.flags << " " << l.portals << " ";
			if (l.rooms.empty()) a_out << "-";
			for (std::size_t i = 0; i < l.rooms.size(); ++i) a_out << (i ? "," : "") << l.rooms[i];
			a_out << "\n";
		}
		for (const auto& m : a_d.mist) {
			a_out << "M " << m.x << " " << m.y << " " << m.z << " " << m.rx << " " << m.ry << " " << m.rz << " " << m.scale << " " << m.minX << " " << m.minY << " "
				  << m.minZ << " " << m.maxX << " " << m.maxY << " " << m.maxZ << " " << m.state << "\n";
		}
		for (const auto& p : a_d.probes) {
			a_out << "P " << p.kind << " " << p.x << " " << p.y << " " << p.z << " " << p.hit << " " << p.hitZ << " " << p.layer << "\n";
		}
		if (const auto& r = a_d.residential; r.present) {
			a_out << "RS";
			for (const auto& [k, v] : r.values) a_out << " " << k << "=" << v;
			a_out << "\n";
			WriteList(a_out, "RO", r.own);
			WriteList(a_out, "RP", r.parent);
			for (const auto& x : r.refs) a_out << "RR " << Hex8(x.ref) << " " << Hex8(x.base) << " " << x.signal << " " << x.disabled << "\n";
			for (const auto& [n, key] : r.kits) a_out << "RK " << n << " " << key << "\n";
			for (const auto& x : r.doors) a_out << "RD " << Hex8(x.ref) << " " << x.cls << " " << Hex8(x.target) << " " << x.attached << " " << x.route << "\n";
		}
		a_out << "END\n";
		a_out.precision(precision);
	}

	// One float field. Write's operator<< puts a NaN or an infinity in the file as nan, -nan(ind) or inf, which MSVC's stream
	// extraction refuses (second review I1: one NaN vertex made the whole dump unreadable); strtof takes them. The whole token
	// must be used, so 1.5x is still a malformed line.
	inline bool ReadFloat(std::istream& a_s, float& a_v)
	{
		std::string token;
		if (!(a_s >> token)) return false;
		char* end = nullptr;
		a_v = std::strtof(token.c_str(), &end);
		return end != token.c_str() && *end == '\0';
	}

	template <class... T>
	bool ReadFloats(std::istream& a_s, T&... a_v)
	{
		return (ReadFloat(a_s, a_v) && ...);
	}

	// false with a_error set on a malformed line (its number and text); records after NAV belong to the last NAV.
	inline bool Read(std::istream& a_in, Dump& a_d, std::string& a_error)
	{
		a_d = Dump{};
		a_d.version = 0;
		std::string line;
		int         number = 0;
		bool        ended = false;
		auto        fail = [&](const char* a_why) {
            a_error = "line " + std::to_string(number) + " (" + a_why + "): " + line;
            return false;
		};
		while (std::getline(a_in, line)) {
			++number;
			if (!line.empty() && line.back() == '\r') line.pop_back();
			if (line.empty()) continue;
			std::istringstream s{ line };
			std::string        type;
			s >> type;
			IndoorNav::Mesh* mesh = a_d.snap.meshes.empty() ? nullptr : &a_d.snap.meshes.back();
			if (type == "H") {
				if (!(s >> a_d.version)) return fail("version");
			} else if (type == "CELL") {
				a_d.cell = line.size() > 5 ? line.substr(5) : std::string{};
			} else if (type == "PLAYER") {
				if (!ReadFloats(s, a_d.player.x, a_d.player.y, a_d.player.z)) return fail("player");
			} else if (type == "NAV") {
				std::size_t     index = 0, verts = 0, tris = 0;
				IndoorNav::Mesh m;
				if (!(s >> index >> m.formId >> verts >> tris)) return fail("nav");
				if (verts > kMaxNavCount || tris > kMaxNavCount) return fail("nav count");   // a bad count must not reach reserve
				m.verts.reserve(verts);
				m.tris.reserve(tris);
				a_d.snap.meshes.push_back(std::move(m));
			} else if (type == "V" || type == "T" || type == "E" || type == "D" || type == "C") {
				if (!mesh) return fail("before any NAV");
				if (type == "V") {
					IndoorNav::Vec3 v;
					if (!ReadFloats(s, v.x, v.y, v.z)) return fail("vertex");
					mesh->verts.push_back(v);
				} else if (type == "T") {
					IndoorNav::Tri t;
					if (!(s >> t.v[0] >> t.v[1] >> t.v[2] >> t.adj[0] >> t.adj[1] >> t.adj[2] >> t.flags)) return fail("triangle");
					mesh->tris.push_back(t);
				} else if (type == "E") {
					IndoorNav::EdgeInfo e;
					int                 edge = -1;
					if (!(s >> e.type >> e.otherMesh >> e.tri >> edge)) return fail("edge");
					e.edge = static_cast<std::int8_t>(edge);
					mesh->edges.push_back(e);
				} else {
					std::uint16_t t = 0;
					if (!(s >> t)) return fail("door");
					(type == "D" ? mesh->doorTris : mesh->closedTris).push_back(t);
				}
			} else if (type == "ROOM") {
				if (!(s >> a_d.rooms)) return fail("rooms");
				std::string token;
				if (s >> token) {
					if (token != "skipped") return fail("rooms");
					a_d.roomTestSkipped = true;
				}
			} else if (type == "TR") {
				TriRoom r;
				if (!(s >> r.node >> r.room >> r.count)) return fail("triangle room");
				a_d.triRoom.push_back(r);
			} else if (type == "PORTAL") {
				Portal p;
				if (!(s >> p.entrance >> p.exit)) return fail("portal");
				a_d.portals.push_back(p);
			} else if (type == "L") {
				Light       l;
				std::string rooms;
				if (!ReadFloats(s, l.x, l.y, l.z, l.radius) || !(s >> l.flags >> l.portals >> rooms)) return fail("light");
				if (rooms != "-") {
					std::istringstream list{ rooms };
					std::string        item;
					while (std::getline(list, item, ',')) {
						try {
							l.rooms.push_back(std::stoi(item));
						} catch (const std::exception&) {
							return fail("light room list");
						}
					}
				}
				a_d.lights.push_back(std::move(l));
			} else if (type == "M") {
				Mist m;
				if (!ReadFloats(s, m.x, m.y, m.z, m.rx, m.ry, m.rz, m.scale, m.minX, m.minY, m.minZ, m.maxX, m.maxY, m.maxZ) || !(s >> m.state)) return fail("mist");
				a_d.mist.push_back(m);
			} else if (type == "P") {
				Probe p;
				if (!(s >> p.kind) || !ReadFloats(s, p.x, p.y, p.z) || !(s >> p.hit) || !ReadFloat(s, p.hitZ) || !(s >> p.layer)) return fail("probe");
				a_d.probes.push_back(p);
			} else if (type == "RS") {
				auto&       r = a_d.residential;
				std::string kv;
				r.present = true;
				while (s >> kv) {
					const auto eq = kv.find('=');
					if (eq == std::string::npos || eq == 0) return fail("residential value");
					r.values.push_back({ kv.substr(0, eq), kv.substr(eq + 1) });
				}
			} else if (type == "RO" || type == "RP") {
				std::string list;
				if (!(s >> list)) return fail("residential keywords");
				auto& out = type == "RO" ? a_d.residential.own : a_d.residential.parent;
				if (list != "-") {
					std::istringstream items{ list };
					for (std::string item; std::getline(items, item, ',');) out.push_back(item);
				}
			} else if (type == "RR") {
				ResRef r;
				if (!ReadHex(s, r.ref) || !ReadHex(s, r.base) || !(s >> r.signal >> r.disabled)) return fail("residential reference");
				a_d.residential.refs.push_back(std::move(r));
			} else if (type == "RK") {
				int         n = 0;
				std::string key;
				if (!(s >> n) || !std::getline(s >> std::ws, key) || key.empty()) return fail("residential kit");
				a_d.residential.kits.push_back({ n, key });
			} else if (type == "RD") {
				ResDoor r;
				if (!ReadHex(s, r.ref) || !(s >> r.cls) || !ReadHex(s, r.target) || !(s >> r.attached >> r.route)) return fail("residential door");
				a_d.residential.doors.push_back(std::move(r));
			} else if (type == "END") {
				ended = true;
			} else {
				return fail("unknown record");
			}
		}
		if (a_d.version < kOldestVersion || a_d.version > kVersion) {
			a_error = "version " + std::to_string(a_d.version) + ", expected " + std::to_string(kOldestVersion) + " to " + std::to_string(kVersion);
			return false;
		}
		if (!ended) {
			a_error = "no END line: the file was cut short (the game may have stopped while writing)";
			return false;
		}
		return true;
	}
}
