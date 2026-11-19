export interface GeocodeResult {
  place_id: number;
  display_name: string;
  lat: number;
  lon: number;
}

let lastRequestTime = 0;
const geocodeCache = new Map<string, GeocodeResult[]>();

export async function searchPlaces(query: string): Promise<GeocodeResult[]> {
  if (!query || query.trim().length < 2) {
    return [];
  }

  const normalizedQuery = query.trim().toLowerCase();
  if (geocodeCache.has(normalizedQuery)) {
    return geocodeCache.get(normalizedQuery)!;
  }

  // Rate limit: max 1 request per second to respect OSM Nominatim usage policy
  const now = Date.now();
  const timeSinceLast = now - lastRequestTime;
  if (timeSinceLast < 1000) {
    await new Promise((resolve) => setTimeout(resolve, 1000 - timeSinceLast));
  }
  lastRequestTime = Date.now();

  const url = `https://nominatim.openstreetmap.org/search?q=${encodeURIComponent(
    query
  )}&format=json&limit=5&addressdetails=1`;

  const res = await fetch(url, {
    headers: {
      "User-Agent": "EV-Range-Prediction-App/1.0 (educational research)",
      "Accept-Language": "en",
    },
  });

  if (!res.ok) {
    throw new Error(`Location search failed: HTTP ${res.status}`);
  }

  const data = await res.json();
  const results = data.map((item: any) => ({
    place_id: item.place_id,
    display_name: item.display_name,
    lat: parseFloat(item.lat),
    lon: parseFloat(item.lon),
  }));

  geocodeCache.set(normalizedQuery, results);
  return results;
}
