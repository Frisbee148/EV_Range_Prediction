"use client";

import dynamic from "next/dynamic";
import React from "react";

// Dynamically import Leaflet with ssr: false
const MapInner = dynamic(() => import("./MapInner"), {
  ssr: false,
  loading: () => (
    <div className="w-full h-full flex flex-col items-center justify-center bg-slate-100 text-slate-500 font-medium">
      <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-emerald-600 mb-2"></div>
      Loading Interactive Map...
    </div>
  ),
});

interface MapProps {
  start: [number, number] | null;
  dest: [number, number] | null;
  onSelectPoint: (lat: number, lon: number) => void;
  routeCoords: [number, number][];
}

export default function Map(props: MapProps) {
  return <MapInner {...props} />;
}
