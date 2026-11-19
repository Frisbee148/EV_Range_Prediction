"use client";

import React from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";
import { StepArrays } from "@/lib/api";

interface SOCChartProps {
  steps: StepArrays;
}

export default function SOCChart({ steps }: SOCChartProps) {
  // Downsample to at most 100 points for chart smoothness if route is long
  const totalPoints = steps.distance_km.length;
  const sampleRate = Math.max(1, Math.floor(totalPoints / 100));

  const data = [];
  for (let i = 0; i < totalPoints; i += sampleRate) {
    data.push({
      distance: steps.distance_km[i],
      soc: steps.soc[i],
      speed: steps.speed_kmh[i],
      power: steps.power_kw[i],
    });
  }

  // Always include final destination point
  if (totalPoints > 0 && (totalPoints - 1) % sampleRate !== 0) {
    const lastIdx = totalPoints - 1;
    data.push({
      distance: steps.distance_km[lastIdx],
      soc: steps.soc[lastIdx],
      speed: steps.speed_kmh[lastIdx],
      power: steps.power_kw[lastIdx],
    });
  }

  return (
    <div className="w-full h-56 pt-2">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 10, right: 15, left: -10, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis
            dataKey="distance"
            unit=" km"
            tick={{ fontSize: 11, fill: "#64748b" }}
            tickFormatter={(val) => Number(val).toFixed(1)}
          />
          <YAxis
            domain={[0, 100]}
            unit="%"
            tick={{ fontSize: 11, fill: "#64748b" }}
          />
          <Tooltip
            content={({ active, payload }) => {
              if (active && payload && payload.length) {
                const item = payload[0].payload;
                return (
                  <div className="rounded-lg border border-slate-200 bg-white p-2.5 shadow-md text-xs">
                    <p className="font-semibold text-slate-800">
                      Distance: {item.distance.toFixed(2)} km
                    </p>
                    <p className="text-emerald-600 font-medium">
                      SOC: {item.soc.toFixed(1)}%
                    </p>
                    <p className="text-slate-500">
                      Power: {item.power.toFixed(1)} kW | Speed: {item.speed.toFixed(0)} km/h
                    </p>
                  </div>
                );
              }
              return null;
            }}
          />
          <Line
            type="monotone"
            dataKey="soc"
            stroke="#10b981"
            strokeWidth={2.5}
            dot={false}
            name="Battery SOC"
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
