export async function getAmbientTemperature(lat: number, lon: number): Promise<number | null> {
  try {
    const url = `https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}&current=temperature_2m`;
    const res = await fetch(url);
    if (!res.ok) return null;
    const data = await res.json();
    if (data.current && typeof data.current.temperature_2m === "number") {
      return Math.round(data.current.temperature_2m * 10) / 10;
    }
    return null;
  } catch {
    return null;
  }
}
