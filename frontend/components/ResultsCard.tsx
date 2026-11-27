"use client";

import React from "react";
import { Card, CardHeader, CardTitle, CardContent } from "@/lib/../components/ui/card";
import { Badge } from "@/components/ui/badge";
import { PredictResponse } from "@/lib/api";
import { CheckCircle2, AlertTriangle, Battery, Gauge, Zap, Compass, Info } from "lucide-react";
import SOCChart from "./SOCChart";

interface ResultsCardProps {
  result: PredictResponse | null;
  loading: boolean;
  error: string | null;
}

export default function ResultsCard({ result, loading, error }: ResultsCardProps) {
  if (loading) {
    return (
      <Card className="border-slate-200 shadow-sm animate-pulse">
        <CardHeader className="pb-3">
          <CardTitle className="text-base flex items-center gap-2">
            <div className="h-4 w-4 bg-slate-200 rounded-full animate-spin border-2 border-emerald-600 border-t-transparent"></div>
            Simulating Neural & Physics Models...
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="h-16 bg-slate-100 rounded-lg"></div>
          <div className="grid grid-cols-2 gap-2">
            <div className="h-12 bg-slate-100 rounded-lg"></div>
            <div className="h-12 bg-slate-100 rounded-lg"></div>
          </div>
          <div className="h-44 bg-slate-100 rounded-lg"></div>
        </CardContent>
      </Card>
    );
  }

  if (error) {
    return (
      <Card className="border-red-200 bg-red-50/50 shadow-sm">
        <CardHeader className="pb-2">
          <CardTitle className="text-sm font-semibold text-red-800 flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 text-red-600" />
            Prediction Error
          </CardTitle>
        </CardHeader>
        <CardContent>
          <p className="text-xs text-red-700">{error}</p>
        </CardContent>
      </Card>
    );
  }

  if (!result) {
    return (
      <Card className="border-dashed border-slate-300 bg-slate-50/50 shadow-none">
        <CardContent className="p-6 text-center text-slate-500">
          <Compass className="h-8 w-8 mx-auto mb-2 text-slate-400 stroke-1" />
          <p className="text-sm font-medium">Select Start and Destination</p>
          <p className="text-xs text-slate-400 mt-1">
            Click on the map or search locations to calculate route range and energy.
          </p>
        </CardContent>
      </Card>
    );
  }

  return (
    <Card className="border-slate-200 shadow-sm overflow-hidden">
      <CardHeader className="pb-2 bg-slate-50/70 border-b border-slate-100">
        <div className="flex items-center justify-between">
          <span className="text-xs font-semibold tracking-wider text-slate-500 uppercase">
            Prediction Results
          </span>
          <div className="flex items-center gap-1.5">
            <Badge variant="outline" className="text-[10px] text-slate-600 bg-white">
              {result.vehicle_name}
            </Badge>
            {result.reachable ? (
              <Badge variant="success" className="gap-1 font-medium text-xs">
                <CheckCircle2 className="h-3.5 w-3.5" /> Reachable
              </Badge>
            ) : (
              <Badge variant="destructive" className="gap-1 font-medium text-xs">
                <AlertTriangle className="h-3.5 w-3.5" /> Insufficient Charge
              </Badge>
            )}
          </div>
        </div>

        {/* Main Hero Number: Predicted Remaining Range */}
        <div className="pt-2">
          <div className="text-3xl font-extrabold text-slate-900 tracking-tight flex items-baseline gap-1.5">
            {result.predicted_range_km}
            <span className="text-base font-semibold text-emerald-600">km</span>
          </div>
          <p className="text-xs text-slate-500 flex items-center justify-between mt-0.5">
            <span>Estimated Remaining Range</span>
            <span className="text-[10px] text-emerald-700 bg-emerald-50 px-1.5 py-0.5 rounded font-medium">
              Source: Physics-Informed Dynamics
            </span>
          </p>
        </div>
      </CardHeader>

      <CardContent className="p-4 space-y-4">
        {/* Vehicle Note */}
        {result.vehicle_note && (
          <div className="text-[11px] text-slate-600 bg-slate-100/80 p-2 rounded-md border border-slate-200 leading-snug">
            <span className="font-semibold text-slate-700">Vehicle Calibration: </span>
            {result.vehicle_note}
          </div>
        )}

        {/* Metric Grid */}
        <div className="grid grid-cols-2 gap-2 text-left">
          <div className="p-2.5 rounded-lg border border-slate-100 bg-slate-50">
            <div className="flex items-center gap-1.5 text-xs text-slate-500 mb-0.5">
              <Battery className="h-3.5 w-3.5 text-emerald-600" />
              Final SOC
            </div>
            <div className="text-lg font-bold text-slate-800">
              {result.final_soc}%
            </div>
          </div>

          <div className="p-2.5 rounded-lg border border-slate-100 bg-slate-50">
            <div className="flex items-center gap-1.5 text-xs text-slate-500 mb-0.5">
              <Compass className="h-3.5 w-3.5 text-blue-600" />
              Trip Distance
            </div>
            <div className="text-lg font-bold text-slate-800">
              {result.total_distance_km} km
            </div>
          </div>

          <div className="p-2.5 rounded-lg border border-slate-100 bg-slate-50">
            <div className="flex items-center gap-1.5 text-xs text-slate-500 mb-0.5">
              <Zap className="h-3.5 w-3.5 text-amber-500" />
              Energy Consumed
            </div>
            <div className="text-lg font-bold text-slate-800">
              {result.cumulative_energy_kwh} kWh
            </div>
          </div>

          <div className="p-2.5 rounded-lg border border-slate-100 bg-slate-50">
            <div className="flex items-center gap-1.5 text-xs text-slate-500 mb-0.5">
              <Gauge className="h-3.5 w-3.5 text-purple-600" />
              Trip Efficiency
            </div>
            <div className="text-lg font-bold text-slate-800">
              {result.efficiency_wh_km} Wh/km
            </div>
          </div>
        </div>

        {/* SOC vs Distance Chart */}
        <div>
          <div className="text-xs font-semibold text-slate-700 mb-1 flex items-center justify-between">
            <span>SOC Depletion Profile</span>
            <span className="text-[11px] font-normal text-slate-400">vs Distance</span>
          </div>
          <SOCChart steps={result.steps} />
        </div>

        {/* Secondary Neural Head Reference */}
        {result.model_range_km !== undefined && result.model_range_km !== null && (
          <div className="flex justify-between items-center text-[11px] text-slate-500 pt-1.5 border-t border-slate-100">
            <span className="flex items-center gap-1">
              <Info className="h-3 w-3 text-slate-400" />
              PINN Neural Head Raw Output:
            </span>
            <span className="font-mono font-semibold text-slate-700">{result.model_range_km} km</span>
          </div>
        )}

        {/* Operational Warnings */}
        {result.warnings && result.warnings.length > 0 && (
          <div className="rounded-lg border border-amber-200 bg-amber-50 p-2.5 text-xs text-amber-800 space-y-1">
            <div className="font-semibold flex items-center gap-1 text-amber-900">
              <AlertTriangle className="h-3.5 w-3.5 text-amber-600" /> Model Notices
            </div>
            <ul className="list-disc pl-4 space-y-0.5 text-[11px]">
              {result.warnings.map((w, idx) => (
                <li key={idx}>{w}</li>
              ))}
            </ul>
          </div>
        )}

        {/* Model Limitations Notice */}
        <div className="rounded-lg bg-slate-50 p-2.5 border border-slate-200/80 text-[11px] text-slate-500 flex items-start gap-1.5">
          <Info className="h-3.5 w-3.5 text-slate-400 shrink-0 mt-0.5" />
          <span>
            <strong>Model limitations:</strong> Trained on SUMO simulation data (Madurai network, BMW i3 42.2 kWh). Results are estimates based on PINN physics and sequence attention.
          </span>
        </div>
      </CardContent>
    </Card>
  );
}
