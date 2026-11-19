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

export async function getRoute(
  start: [number, number],
  dest: [number, number]
): Promise<OSRMRoute> {
  // OSRM expects coordinates as lon,lat;lon,lat
  const coordsStr = `${start[1]},${start[0]};${dest[1]},${dest[0]}`;
  const url = `https://router.project-osrm.org/route/v1/driving/${coordsStr}?overview=full&geometries=geojson&annotations=duration,distance,speed`;

  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Routing failed with status ${res.status}`);
  }

  const data = await res.json();
  if (!data.routes || data.routes.length === 0) {
    throw new Error("No driving route found between selected points.");
  }

  const route = data.routes[0];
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

  return {
    coordinates: latLonCoords,
    distance_m: route.distance,
    duration_s: route.duration,
    annotations,
  };
}
