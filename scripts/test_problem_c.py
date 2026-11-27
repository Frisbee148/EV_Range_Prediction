import json
import urllib.request

def snap_to_road_py(lat, lon, max_dist=120.0):
    url = f"https://router.project-osrm.org/nearest/v1/driving/{lon},{lat}?number=1"
    req = urllib.request.Request(url, headers={"User-Agent": "EV-Range-Prediction-Test/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            if data.get("code") != "Ok" or not data.get("waypoints"):
                return {"valid": False, "dist": 9999, "reason": "No waypoints found"}
            wp = data["waypoints"][0]
            dist = wp["distance"]
            snapped = [wp["location"][1], wp["location"][0]]
            name = wp.get("name", "Unnamed Road")
            if dist > max_dist:
                return {
                    "valid": False,
                    "dist": round(dist, 1),
                    "original": [lat, lon],
                    "snapped": snapped,
                    "name": name,
                    "action": "REJECTED (Marker Not Placed)",
                    "message": f"Please select a point on or near a road (not water or open land). Nearest road is {round(dist)}m away."
                }
            return {
                "valid": True,
                "dist": round(dist, 1),
                "original": [lat, lon],
                "snapped": snapped,
                "name": name,
                "action": "ACCEPTED (Marker Placed at Snapped Road Point)",
                "message": "Valid road point."
            }
    except Exception as e:
        return {"valid": False, "error": str(e)}

test_points = [
    {
        "type": "Water Body (Deep inside Vaigai River channel / Bay of Bengal)",
        "lat": 9.2800,
        "lon": 79.3500,
    },
    {
        "type": "Open Agricultural Field (Rural Farmland)",
        "lat": 9.8000,
        "lon": 78.1000,
    },
    {
        "type": "Valid Road Point (Madurai Ring Road, NH 44)",
        "lat": 9.8829,
        "lon": 78.1385,
    }
]

print("=" * 105)
print("OSRM /nearest Road Snapping & Water/Field Rejection Test (Threshold: 120m)")
print("=" * 105)

for pt in test_points:
    res = snap_to_road_py(pt["lat"], pt["lon"])
    print(f"\n📍 Location Type: {pt['type']}")
    print(f"   Input Coordinates : [{pt['lat']}, {pt['lon']}]")
    if "dist" in res:
        print(f"   Distance to Road  : {res['dist']} meters")
        print(f"   Snapped Road Name : {res.get('name')}")
        print(f"   Status            : {res['action']}")
        print(f"   UI Notification   : \"{res['message']}\"")
    else:
        print(f"   Error: {res.get('error')}")
print("=" * 105)
