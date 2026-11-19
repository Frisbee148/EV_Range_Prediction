"use client";

import React, { useState, useEffect, useCallback } from "react";
import Sidebar from "@/components/Sidebar";
import ResultsCard from "@/components/ResultsCard";
import Map from "@/components/Map";
import { getRoute, OSRMRoute } from "@/lib/osrm";
import { predictRoute, checkHealth, PredictResponse } from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import { BatteryCharging, Server, Info, AlertTriangle, CheckCircle } from "lucide-react";

export default function Home() {
  // State for points and route
  const [start, setStart] = useState<[number, number] | null>(null);
  const [dest, setDest] = useState<[number, number] | null>(null);
  const [routeData, setRouteData] = useState<OSRMRoute | null>(null);
  const [routeLoading, setRouteLoading] = useState(false);
  const [routeError, setRouteError] = useState<string | null>(null);

  // State for simulation inputs
  const [initialSOC, setInitialSOC] = useState<number>(85);
  const [temperature, setTemperature] = useState<number>(28);
  const [acOn, setAcOn] = useState<boolean>(false);

  // State for prediction execution
  const [predictLoading, setPredictLoading] = useState(false);
  const [predictResult, setPredictResult] = useState<PredictResponse | null>(null);
  const [predictError, setPredictError] = useState<string | null>(null);

  // Backend health state
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);

  // Check backend health periodically or at mount
  useEffect(() => {
    checkHealth()
      .then((res) => {
        setBackendOnline(res.status === "ok" && res.model_loaded);
      })
      .catch(() => {
        setBackendOnline(false);
      });
  }, []);

  // Fetch route when both start and destination are set
  const fetchRoute = useCallback(async (s: [number, number], d: [number, number]) => {
    setRouteLoading(true);
    setRouteError(null);
    setPredictResult(null);
    try {
      const data = await getRoute(s, d);
      setRouteData(data);
    } catch (err: any) {
      setRouteError(err.message || "Failed to calculate driving route via OSRM.");
      setRouteData(null);
    } finally {
      setRouteLoading(false);
    }
  }, []);

  useEffect(() => {
    if (start && dest) {
      fetchRoute(start, dest);
    } else {
      setRouteData(null);
    }
  }, [start, dest, fetchRoute]);

  // Handle Map click to set pins
  const handleSelectPoint = (lat: number, lon: number) => {
    if (!start) {
      setStart([lat, lon]);
    } else if (!dest) {
      setDest([lat, lon]);
    } else {
      // If both already set, update destination to the new point
      setDest([lat, lon]);
    }
  };

  // Reset all
  const handleReset = () => {
    setStart(null);
    setDest(null);
    setRouteData(null);
    setRouteError(null);
    setPredictResult(null);
    setPredictError(null);
  };

  // Preset route in Madurai SUMO network
  const handleLoadSumoPreset = () => {
    const sumoStart: [number, number] = [9.8825, 78.138];
    const sumoDest: [number, number] = [9.892, 78.146];
    setStart(sumoStart);
    setDest(sumoDest);
  };

  // Trigger PINN prediction
  const handlePredict = async () => {
    if (!routeData || routeData.coordinates.length < 2) {
      setPredictError("A valid route with at least 2 points is required.");
      return;
    }

    setPredictLoading(true);
    setPredictError(null);

    try {
      const routePoints = routeData.coordinates.map(([lat, lon]) => ({ lat, lon }));
      const response = await predictRoute({
        route_points: routePoints,
        initial_soc: initialSOC,
        ambient_temperature: temperature,
        ac_on: acOn,
        annotations: routeData.annotations,
      });

      setPredictResult(response);
    } catch (err: any) {
      setPredictError(err.message || "Prediction request failed.");
    } finally {
      setPredictLoading(false);
    }
  };

  const routeCoords = routeData ? routeData.coordinates : [];

  return (
    <div className="flex flex-col h-screen w-screen overflow-hidden bg-slate-100">
      {/* Top Header */}
      <header className="h-14 bg-white border-b border-slate-200 px-4 md:px-6 flex items-center justify-between shrink-0 shadow-sm z-10">
        <div className="flex items-center gap-3">
          <div className="h-9 w-9 rounded-lg bg-emerald-600 flex items-center justify-center text-white shadow-sm">
            <BatteryCharging className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-base font-bold text-slate-900 leading-tight">
              EV Range & Energy Predictor
            </h1>
            <p className="text-[11px] text-slate-500 font-medium">
              Physics-Informed Neural Network (PINN) • BMW i3 (42.2 kWh)
            </p>
          </div>
        </div>

        {/* Status Indicators */}
        <div className="flex items-center gap-2">
          {backendOnline === true && (
            <Badge variant="outline" className="text-emerald-700 bg-emerald-50 border-emerald-200 gap-1 text-xs py-0.5">
              <CheckCircle className="h-3 w-3 text-emerald-600" /> Model Ready
            </Badge>
          )}
          {backendOnline === false && (
            <Badge variant="destructive" className="gap-1 text-xs py-0.5">
              <AlertTriangle className="h-3 w-3" /> Backend Offline (Port 8000)
            </Badge>
          )}
          {backendOnline === null && (
            <Badge variant="secondary" className="gap-1 text-xs py-0.5 text-slate-500">
              <Server className="h-3 w-3 animate-pulse" /> Connecting...
            </Badge>
          )}
        </div>
      </header>

      {/* Main Body */}
      <div className="flex-1 flex flex-col md:flex-row overflow-hidden relative">
        {/* Left Control & Results Sidebar */}
        <aside className="w-full md:w-[420px] lg:w-[460px] h-full overflow-y-auto bg-slate-50 border-r border-slate-200 p-4 space-y-4 shrink-0 z-10 shadow-md">
          {/* Route Status Notice */}
          {routeLoading && (
            <div className="p-2.5 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-800 text-xs flex items-center gap-2 animate-pulse">
              <div className="h-3 w-3 rounded-full border-2 border-emerald-600 border-t-transparent animate-spin" />
              Calculating road route via OSRM...
            </div>
          )}

          {routeError && (
            <div className="p-2.5 rounded-lg bg-amber-50 border border-amber-200 text-amber-800 text-xs flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
              <span>{routeError}</span>
            </div>
          )}

          {/* Interactive Input Form */}
          <Sidebar
            start={start}
            dest={dest}
            onSetStart={(coords) => setStart(coords)}
            onSetDest={(coords) => setDest(coords)}
            onReset={handleReset}
            initialSOC={initialSOC}
            setInitialSOC={setInitialSOC}
            temperature={temperature}
            setTemperature={setTemperature}
            acOn={acOn}
            setAcOn={setAcOn}
            onPredict={handlePredict}
            loading={predictLoading || routeLoading}
            canPredict={!!routeData && !routeLoading}
            onLoadSumoPreset={handleLoadSumoPreset}
          />

          {/* Prediction Results & Chart */}
          <ResultsCard
            result={predictResult}
            loading={predictLoading}
            error={predictError}
          />

          {/* Model Limitations Note */}
          <div className="p-3 rounded-lg border border-slate-200 bg-white/70 text-slate-600 text-xs space-y-1">
            <div className="flex items-center gap-1.5 font-semibold text-slate-700">
              <Info className="h-3.5 w-3.5 text-slate-500" />
              Model Scope & Limitations
            </div>
            <p className="text-[11px] leading-relaxed text-slate-500">
              The PINN model was trained on urban traffic simulation data in the Madurai SUMO network.
              Predictions outside this velocity or elevation envelope are extrapolated using physical dynamics and Coulomb counting. Results are engineering estimates.
            </p>
          </div>
        </aside>

        {/* Map View */}
        <main className="flex-1 h-full relative">
          <Map
            start={start}
            dest={dest}
            onSelectPoint={handleSelectPoint}
            routeCoords={routeCoords}
          />

          {/* Floating Map Hint */}
          <div className="absolute top-4 left-4 z-[1000] bg-white/90 backdrop-blur-sm px-3 py-1.5 rounded-md shadow-md border border-slate-200 text-xs text-slate-700 font-medium pointer-events-none">
            {!start
              ? "📍 Click on map to set Start location (A)"
              : !dest
              ? "🎯 Click on map to set Destination (B)"
              : "🛣️ Route calculated • Click Predict to run PINN model"}
          </div>

          {/* Attribution badge */}
          <div className="absolute bottom-2 right-2 z-[1000] bg-white/80 px-2 py-0.5 rounded text-[10px] text-slate-500 pointer-events-none">
            Tiles & Routing: © OpenStreetMap & OSRM
          </div>
        </main>
      </div>
    </div>
  );
}
