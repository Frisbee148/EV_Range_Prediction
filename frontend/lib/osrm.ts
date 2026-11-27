export interface OSRMRoute {
  coordinates: [number, number][]; // [lat, lon]
  distance_m: number;
  duration_s: number;
  annotations?: {
    duration?: number[];
    distance?: number[];
    speed?: number[];
  };
}

export interface SnappedPoint {
  original: [number, number]; // [lat, lon]
  snapped: [number, number];  // [lat, lon]
  distance_m: number;
  name?: string;
  is_valid_road: boolean;
  error?: string;
}

// In-memory caches to avoid hammering the free public OSRM API
const routeCache = new Map<string, OSRMRoute>();
const nearestCache = new Map<string, SnappedPoint>();

/**
 * Snap a clicked or searched coordinate to the nearest road using OSRM /nearest API.
 * Rejects points located more than maxDistanceMeters (default: 120m) from any navigable road
 * to block selections on water bodies (rivers, lakes, ocean) or remote off-road fields.
 */
export async function snapToRoad(
  lat: number,
  lon: number,
  maxDistanceMeters: number = 120.0
): Promise<SnappedPoint> {
  const cacheKey = `${lat.toFixed(5)},${lon.toFixed(5)}`;
  if (nearestCache.has(cacheKey)) {
    return nearestCache.get(cacheKey)!;
  }

  // OSRM nearest expects coordinates as lon,lat
  const url = `https://router.project-osrm.org/nearest/v1/driving/${lon},${lat}?number=1`;

  try {
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`OSRM nearest returned HTTP ${res.status}`);
    }

    const data = await res.json();
    if (data.code !== "Ok" || !data.waypoints || data.waypoints.length === 0) {
      const failedResult: SnappedPoint = {
        original: [lat, lon],
        snapped: [lat, lon],
        distance_m: 9999.0,
        is_valid_road: false,
        error: "Please select a point on or near a road (not water or open land)."
      };
      nearestCache.set(cacheKey, failedResult);
      return failedResult;
    }

    const wp = data.waypoints[0];
    const distanceMeters = wp.distance; // distance from original point in meters
    const snappedCoord: [number, number] = [wp.location[1], wp.location[0]]; // [lat, lon]

    if (distanceMeters > maxDistanceMeters) {
      const invalidResult: SnappedPoint = {
        original: [lat, lon],
        snapped: snappedCoord,
        distance_m: distanceMeters,
        name: wp.name,
        is_valid_road: false,
        error: `Please select a point on or near a road (not water or open land). Nearest road is ${Math.round(distanceMeters)}m away.`
      };
      nearestCache.set(cacheKey, invalidResult);
      return invalidResult;
    }

    const validResult: SnappedPoint = {
      original: [lat, lon],
      snapped: snappedCoord,
      distance_m: distanceMeters,
      name: wp.name || "Road",
      is_valid_road: true
    };
    nearestCache.set(cacheKey, validResult);
    return validResult;
  } catch (err: any) {
    // If nearest service fails, do not silently allow off-road
    const errResult: SnappedPoint = {
      original: [lat, lon],
      snapped: [lat, lon],
      distance_m: 9999.0,
      is_valid_road: false,
      error: err.message || "Failed to verify road position via OSRM."
    };
    return errResult;
  }
}

export async function getRoute(
  start: [number, number],
  dest: [number, number]
): Promise<OSRMRoute> {
  // Key based on rounded coordinates (~1-meter resolution)
  const cacheKey = `${start[0].toFixed(5)},${start[1].toFixed(5)}->${dest[0].toFixed(5)},${dest[1].toFixed(5)}`;
  if (routeCache.has(cacheKey)) {
    return routeCache.get(cacheKey)!;
  }

  // OSRM expects coordinates as lon,lat;lon,lat
  const coordsStr = `${start[1]},${start[0]};${dest[1]},${dest[0]}`;
  const url = `https://router.project-osrm.org/route/v1/driving/${coordsStr}?overview=full&geometries=geojson&annotations=duration,distance,speed`;

  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Routing failed with status ${res.status}`);
  }

  const data = await res.json();
  if (!data.routes || data.routes.length === 0 || data.code !== "Ok") {
    throw new Error("No driving route found between selected points.");
  }

  const route = data.routes[0];

  // Route length sanity check: > 60 km is out of scope for the urban simulation model
  if (route.distance > 60000.0) {
    throw new Error(`Route distance (${(route.distance / 1000.0).toFixed(1)} km) exceeds the 60 km limit. Please select a closer destination.`);
  }

  const geojsonCoords = route.geometry.coordinates; // [[lon, lat], ...]
  const latLonCoords: [number, number][] = geojsonCoords.map(
    (c: [number, number]) => [c[1], c[0]]
  );

  let annotations: any = undefined;
  if (route.legs && route.legs[0] && route.legs[0].annotation) {
    annotations = {
      duration: route.legs[0].annotation.duration,
      distance: route.legs[0].annotation.distance,
      speed: route.legs[0].annotation.speed,
    };
  }

  const result: OSRMRoute = {
    coordinates: latLonCoords,
    distance_m: route.distance,
    duration_s: route.duration,
    annotations,
  };

  routeCache.set(cacheKey, result);
  return result;
}
