// In-memory cache for weather results (10-minute expiry)
const weatherCache = new Map<string, { temp: number; timestamp: number }>();
const CACHE_TTL_MS = 10 * 60 * 1000;

export async function getAmbientTemperature(lat: number, lon: number): Promise<number | null> {
  const cacheKey = `${lat.toFixed(2)},${lon.toFixed(2)}`;
  const cached = weatherCache.get(cacheKey);
  if (cached && Date.now() - cached.timestamp < CACHE_TTL_MS) {
    return cached.temp;
  }

  try {
    const url = `https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}&current=temperature_2m`;
    const res = await fetch(url);
    if (!res.ok) return null;
    const data = await res.json();
    if (data.current && typeof data.current.temperature_2m === "number") {
      const temp = Math.round(data.current.temperature_2m * 10) / 10;
      weatherCache.set(cacheKey, { temp, timestamp: Date.now() });
      return temp;
    }
    return null;
  } catch {
    return null;
  }
}
