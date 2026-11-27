"use client";

import React, { useState, useEffect } from "react";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Badge } from "@/components/ui/badge";
import { searchPlaces, GeocodeResult } from "@/lib/nominatim";
import { getAmbientTemperature } from "@/lib/weather";
import { snapToRoad } from "@/lib/osrm";
import { VehiclePreset } from "@/lib/api";
import { MapPin, Navigation, Thermometer, Wind, Zap, RotateCcw, Car } from "lucide-react";

interface SidebarProps {
  start: [number, number] | null;
  dest: [number, number] | null;
  onSetStart: (coords: [number, number], label?: string) => void;
  onSetDest: (coords: [number, number], label?: string) => void;
  onReset: () => void;
  initialSOC: number;
  setInitialSOC: (val: number) => void;
  temperature: number;
  setTemperature: (val: number) => void;
  acOn: boolean;
  setAcOn: (val: boolean) => void;
  vehicles: VehiclePreset[];
  selectedVehicleId: string;
  onSelectVehicle: (id: string) => void;
  onPredict: () => void;
  loading: boolean;
  canPredict: boolean;
  onLoadSumoPreset: () => void;
  onPointError?: (msg: string | null) => void;
}

export default function Sidebar({
  start,
  dest,
  onSetStart,
  onSetDest,
  onReset,
  initialSOC,
  setInitialSOC,
  temperature,
  setTemperature,
  acOn,
  setAcOn,
  vehicles,
  selectedVehicleId,
  onSelectVehicle,
  onPredict,
  loading,
  canPredict,
  onLoadSumoPreset,
  onPointError,
}: SidebarProps) {
  const [startQuery, setStartQuery] = useState("");
  const [destQuery, setDestQuery] = useState("");
  const [startSuggestions, setStartSuggestions] = useState<GeocodeResult[]>([]);
  const [destSuggestions, setDestSuggestions] = useState<GeocodeResult[]>([]);
  const [searchingStart, setSearchingStart] = useState(false);
  const [searchingDest, setSearchingDest] = useState(false);

  // Debounced search for start point
  useEffect(() => {
    if (!startQuery || startQuery.length < 3) {
      setStartSuggestions([]);
      return;
    }
    const timer = setTimeout(async () => {
      setSearchingStart(true);
      try {
        const results = await searchPlaces(startQuery);
        setStartSuggestions(results);
      } catch {
        setStartSuggestions([]);
      } finally {
        setSearchingStart(false);
      }
    }, 500);
    return () => clearTimeout(timer);
  }, [startQuery]);

  // Debounced search for dest point
  useEffect(() => {
    if (!destQuery || destQuery.length < 3) {
      setDestSuggestions([]);
      return;
    }
    const timer = setTimeout(async () => {
      setSearchingDest(true);
      try {
        const results = await searchPlaces(destQuery);
        setDestSuggestions(results);
      } catch {
        setDestSuggestions([]);
      } finally {
        setSearchingDest(false);
      }
    }, 500);
    return () => clearTimeout(timer);
  }, [destQuery]);

  // Auto-fetch weather when start point is picked
  useEffect(() => {
    if (start) {
      getAmbientTemperature(start[0], start[1]).then((temp) => {
        if (temp !== null) {
          setTemperature(temp);
        }
      });
    }
  }, [start, setTemperature]);

  const currentVehicle = vehicles.find((v) => v.id === selectedVehicleId) || vehicles[0];

  return (
    <div className="flex flex-col space-y-4">
      {/* Route Selection Card */}
      <Card className="border-slate-200 shadow-sm">
        <CardHeader className="pb-3 border-b border-slate-100">
          <div className="flex items-center justify-between">
            <CardTitle className="text-sm font-bold flex items-center gap-1.5 text-slate-800">
              <Navigation className="h-4 w-4 text-emerald-600" />
              Route Planner
            </CardTitle>
            <Button
              variant="ghost"
              size="sm"
              onClick={onReset}
              className="h-7 text-xs text-slate-500 hover:text-slate-800 gap-1 px-2"
            >
              <RotateCcw className="h-3 w-3" /> Reset
            </Button>
          </div>
        </CardHeader>
        <CardContent className="p-4 space-y-3">
          {/* Start Point */}
          <div className="relative">
            <label className="text-xs font-semibold text-slate-600 mb-1 flex items-center justify-between">
              <span className="flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-emerald-500 inline-block"></span>
                Start Location
              </span>
              {start && (
                <span className="text-[10px] text-emerald-600 font-mono">
                  {start[0].toFixed(4)}, {start[1].toFixed(4)}
                </span>
              )}
            </label>
            <Input
              placeholder={start ? "Pin set on map" : "Search address or click map..."}
              value={startQuery}
              onChange={(e) => setStartQuery(e.target.value)}
              className="text-xs"
            />
            {searchingStart && (
              <div className="absolute right-3 top-7 text-[10px] text-slate-400">
                Searching...
              </div>
            )}
            {startSuggestions.length > 0 && (
              <ul className="absolute z-20 left-0 right-0 mt-1 max-h-40 overflow-y-auto rounded-lg border border-slate-200 bg-white shadow-lg text-xs py-1">
                {startSuggestions.map((item) => (
                  <li
                    key={item.place_id}
                    onClick={async () => {
                      const snap = await snapToRoad(item.lat, item.lon, 120.0);
                      if (!snap.is_valid_road) {
                        if (onPointError) onPointError(snap.error || "Please select a point on or near a road (not water or open land).");
                        return;
                      }
                      if (onPointError) onPointError(null);
                      onSetStart(snap.snapped, item.display_name);
                      setStartQuery(item.display_name.split(",")[0]);
                      setStartSuggestions([]);
                    }}
                    className="px-3 py-1.5 hover:bg-slate-100 cursor-pointer truncate"
                  >
                    {item.display_name}
                  </li>
                ))}
              </ul>
            )}
          </div>

          {/* Destination Point */}
          <div className="relative">
            <label className="text-xs font-semibold text-slate-600 mb-1 flex items-center justify-between">
              <span className="flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-red-500 inline-block"></span>
                Destination Location
              </span>
              {dest && (
                <span className="text-[10px] text-red-600 font-mono">
                  {dest[0].toFixed(4)}, {dest[1].toFixed(4)}
                </span>
              )}
            </label>
            <Input
              placeholder={dest ? "Pin set on map" : "Search address or click map..."}
              value={destQuery}
              onChange={(e) => setDestQuery(e.target.value)}
              className="text-xs"
            />
            {searchingDest && (
              <div className="absolute right-3 top-7 text-[10px] text-slate-400">
                Searching...
              </div>
            )}
            {destSuggestions.length > 0 && (
              <ul className="absolute z-20 left-0 right-0 mt-1 max-h-40 overflow-y-auto rounded-lg border border-slate-200 bg-white shadow-lg text-xs py-1">
                {destSuggestions.map((item) => (
                  <li
                    key={item.place_id}
                    onClick={async () => {
                      const snap = await snapToRoad(item.lat, item.lon, 120.0);
                      if (!snap.is_valid_road) {
                        if (onPointError) onPointError(snap.error || "Please select a point on or near a road (not water or open land).");
                        return;
                      }
                      if (onPointError) onPointError(null);
                      onSetDest(snap.snapped, item.display_name);
                      setDestQuery(item.display_name.split(",")[0]);
                      setDestSuggestions([]);
                    }}
                    className="px-3 py-1.5 hover:bg-slate-100 cursor-pointer truncate"
                  >
                    {item.display_name}
                  </li>
                ))}
              </ul>
            )}
          </div>

          {/* Quick preset for SUMO network area */}
          <div className="pt-1">
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={onLoadSumoPreset}
              className="w-full text-xs h-7 text-slate-600 border-slate-200 gap-1 bg-slate-50 hover:bg-slate-100"
            >
              <MapPin className="h-3 w-3 text-emerald-600" />
              Load SUMO Area Demo Route (Madurai)
            </Button>
          </div>
        </CardContent>
      </Card>

      {/* Vehicle & Environmental Parameters */}
      <Card className="border-slate-200 shadow-sm">
        <CardHeader className="pb-3 border-b border-slate-100">
          <CardTitle className="text-sm font-bold flex items-center justify-between text-slate-800">
            <span>EV & Climate Parameters</span>
            <Badge variant="outline" className="text-[10px] font-normal">
              {currentVehicle ? `${currentVehicle.battery_kwh} kWh` : "42.2 kWh"}
            </Badge>
          </CardTitle>
        </CardHeader>

        <CardContent className="p-4 space-y-4">
          {/* Vehicle Model Selector */}
          <div>
            <div className="flex items-center justify-between text-xs font-semibold text-slate-700 mb-1.5">
              <span className="flex items-center gap-1.5">
                <Car className="h-3.5 w-3.5 text-indigo-600" />
                Vehicle Model
              </span>
              <span className="text-[10px] font-mono text-slate-500">
                {currentVehicle ? `${currentVehicle.mass_kg} kg • ${currentVehicle.battery_kwh} kWh` : ""}
              </span>
            </div>
            <select
              value={selectedVehicleId}
              onChange={(e) => onSelectVehicle(e.target.value)}
              className="w-full text-xs rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-medium text-slate-800 shadow-sm focus:outline-none focus:ring-1 focus:ring-emerald-500"
            >
              {vehicles.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.name}
                </option>
              ))}
            </select>
            {currentVehicle && !currentVehicle.is_trained_model && (
              <p className="text-[10px] text-amber-700 bg-amber-50 rounded p-1.5 mt-1.5 border border-amber-200">
                ⚠️ Physics-scaled estimate; the neural network was trained on BMW i3 data.
              </p>
            )}
          </div>

          {/* Initial SOC Slider */}
          <div>
            <div className="flex items-center justify-between text-xs font-semibold text-slate-700 mb-1.5">
              <span className="flex items-center gap-1.5">
                <Zap className="h-3.5 w-3.5 text-amber-500" />
                Initial Battery SOC
              </span>
              <span className="text-sm font-bold text-emerald-600 font-mono">
                {initialSOC}%
              </span>
            </div>
            <Slider
              value={initialSOC}
              min={5}
              max={100}
              step={1}
              onChange={setInitialSOC}
            />
            <div className="flex justify-between text-[10px] text-slate-400 mt-1">
              <span>5% (depleted)</span>
              <span>50%</span>
              <span>100% (full)</span>
            </div>
          </div>

          {/* Ambient Temperature */}
          <div>
            <div className="flex items-center justify-between text-xs font-semibold text-slate-700 mb-1.5">
              <span className="flex items-center gap-1.5">
                <Thermometer className="h-3.5 w-3.5 text-blue-500" />
                Ambient Temperature
              </span>
              <span className="text-xs font-bold text-slate-700 font-mono">
                {temperature} °C
              </span>
            </div>
            <div className="flex items-center gap-2">
              <Slider
                value={temperature}
                min={-10}
                max={45}
                step={1}
                onChange={setTemperature}
                className="flex-1"
              />
              <Input
                type="number"
                value={temperature}
                onChange={(e) => setTemperature(parseFloat(e.target.value) || 0)}
                className="w-16 h-8 text-xs font-mono text-center"
              />
            </div>
          </div>

          {/* AC / Heating Toggle */}
          <div className="flex items-center justify-between pt-1 border-t border-slate-100">
            <div className="flex flex-col">
              <span className="text-xs font-semibold text-slate-700 flex items-center gap-1.5">
                <Wind className="h-3.5 w-3.5 text-teal-600" />
                Climate Control (A/C)
              </span>
              <span className="text-[11px] text-slate-400">
                Adds ~1.5 kW auxiliary power load
              </span>
            </div>
            <Switch checked={acOn} onCheckedChange={setAcOn} id="ac-toggle" />
          </div>

          {/* Predict Action Button */}
          <div className="pt-2">
            <Button
              className="w-full h-10 text-sm font-semibold tracking-wide shadow-md"
              onClick={onPredict}
              disabled={!canPredict || loading}
            >
              {loading ? (
                <span className="flex items-center gap-2">
                  <div className="h-4 w-4 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
                  Calculating PINN Simulation...
                </span>
              ) : (
                "Predict EV Range & Energy"
              )}
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
