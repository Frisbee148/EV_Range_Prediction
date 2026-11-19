"use client";

import React, { useEffect } from "react";
import {
  MapContainer,
  TileLayer,
  Marker,
  Polyline,
  useMapEvents,
  useMap,
} from "react-leaflet";
import L from "leaflet";
import "leaflet/dist/leaflet.css";

// Custom SVG Icons to avoid missing Leaflet PNG assets in Next.js
const startIcon = L.divIcon({
  className: "custom-pin",
  html: `<div style="background-color: #10b981; width: 28px; height: 28px; border-radius: 50%; border: 3px solid white; box-shadow: 0 2px 6px rgba(0,0,0,0.3); display: flex; align-items: center; justify-content: center; color: white; font-weight: bold; font-size: 13px;">A</div>`,
  iconSize: [28, 28],
  iconAnchor: [14, 14],
});

const destIcon = L.divIcon({
  className: "custom-pin",
  html: `<div style="background-color: #ef4444; width: 28px; height: 28px; border-radius: 50%; border: 3px solid white; box-shadow: 0 2px 6px rgba(0,0,0,0.3); display: flex; align-items: center; justify-content: center; color: white; font-weight: bold; font-size: 13px;">B</div>`,
  iconSize: [28, 28],
  iconAnchor: [14, 14],
});

interface MapInnerProps {
  start: [number, number] | null;
  dest: [number, number] | null;
  onSelectPoint: (lat: number, lon: number) => void;
  routeCoords: [number, number][];
}

// Map Click Listener Component
function ClickHandler({ onSelect }: { onSelect: (lat: number, lon: number) => void }) {
  useMapEvents({
    click(e) {
      onSelect(e.latlng.lat, e.latlng.lng);
    },
  });
  return null;
}

// Auto fit bounds when route updates
function BoundsUpdater({ coords }: { coords: [number, number][] }) {
  const map = useMap();
  useEffect(() => {
    if (coords && coords.length > 1) {
      const bounds = L.latLngBounds(coords.map((c) => L.latLng(c[0], c[1])));
      map.fitBounds(bounds, { padding: [50, 50], maxZoom: 16 });
    }
  }, [coords, map]);
  return null;
}

export default function MapInner({
  start,
  dest,
  onSelectPoint,
  routeCoords,
}: MapInnerProps) {
  // SUMO Network center in Madurai, India: [9.8872, 78.1417]
  const defaultCenter: [number, number] = [9.887196, 78.14173];
  const defaultZoom = 14;

  return (
    <MapContainer
      center={defaultCenter}
      zoom={defaultZoom}
      scrollWheelZoom={true}
      className="w-full h-full z-0"
    >
      <TileLayer
        attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
        url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
      />

      <ClickHandler onSelect={onSelectPoint} />
      <BoundsUpdater coords={routeCoords} />

      {start && <Marker position={start} icon={startIcon} />}
      {dest && <Marker position={dest} icon={destIcon} />}

      {routeCoords && routeCoords.length > 1 && (
        <Polyline
          positions={routeCoords}
          pathOptions={{
            color: "#059669",
            weight: 6,
            opacity: 0.85,
            lineJoin: "round",
          }}
        />
      )}
    </MapContainer>
  );
}
